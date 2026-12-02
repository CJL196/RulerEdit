"""Loopback-only BF16 Qwen editor for one GPU or two GPUs with split blocks."""

from __future__ import annotations

import argparse
import base64
import gc
import hashlib
import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import os
from pathlib import Path
import queue
import re
import subprocess
import threading
import time
import traceback
from contextlib import contextmanager

from PIL import Image

from edit_common import (
    CHECKPOINT, CHECKPOINT_SHA256, GPU_UUID, PHYSICAL_GPU, MODEL_ROOT, MODEL_SIZE, PROFILE,
    atomic_json, sha256, validate_roles, condition_files, ROLE_IDS, ROLE_VERSION,
)

GPU_IDS = tuple(int(value) for value in os.getenv("RULER_EDIT_GPUS", str(PHYSICAL_GPU)).split(","))
GPU_UUIDS = tuple(os.getenv("RULER_EDIT_GPU_UUIDS", GPU_UUID or "").split(","))


def gpu_label():
    return ",".join(map(str, GPU_IDS))


def check_gpu():
    if len(GPU_IDS) not in (1, 2) or len(set(GPU_IDS)) != len(GPU_IDS) or min(GPU_IDS) < 0:
        raise RuntimeError("Assign one or two distinct physical GPUs")
    if GPU_UUIDS != ("",) and (len(GPU_UUIDS) != len(GPU_IDS) or not all(GPU_UUIDS)):
        raise RuntimeError("GPU UUIDs must match the assigned GPU list")
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible != gpu_label() and (GPU_UUIDS == ("",) or visible != ",".join(GPU_UUIDS)):
        raise RuntimeError("CUDA_VISIBLE_DEVICES must match the assigned GPU list in order")
    primary_free = None
    for index, gpu in enumerate(GPU_IDS):
        command = ["nvidia-smi", "-i", str(gpu)]
        uuid, free = subprocess.check_output(
            command + ["--query-gpu=uuid,memory.free", "--format=csv,noheader,nounits"],
            text=True, timeout=10).strip().split(",")
        if GPU_UUIDS != ("",) and uuid != GPU_UUIDS[index]:
            raise RuntimeError(f"Physical GPU UUID differs from assigned GPU {gpu}")
        apps = subprocess.check_output(
            command + ["--query-compute-apps=pid", "--format=csv,noheader,nounits"],
            text=True, timeout=10).splitlines()
        foreign = [int(pid) for pid in apps if pid.strip().isdigit() and int(pid) != os.getpid()]
        if foreign or int(free) < 23000:
            raise RuntimeError(f"GPU {gpu} is no longer free; refusing to compete with another job")
        if index == 0:
            primary_free = int(free)
    return primary_free


def validate_payload(payload):
    if not isinstance(payload, dict) or set(payload) != {
        "id", "profile", "images", "input_sha256", "prompt", "gt_used", "input_roles",
    }:
        raise ValueError("Invalid editing request fields")
    if not isinstance(payload["id"], str) or not re.fullmatch(r"[a-f0-9]{32}", payload["id"]):
        raise ValueError("Invalid job id")
    if payload["profile"] != PROFILE or payload["gt_used"] is not False:
        raise ValueError("Expected pinned, source-only editing profile")
    if not isinstance(payload["prompt"], str) or not 1 <= len(payload["prompt"].strip()) <= 12000:
        raise ValueError("Invalid prompt")
    roles = validate_roles(payload["input_roles"])
    if not isinstance(payload["images"], list) or len(payload["images"]) != len(roles):
        raise ValueError("Images must match the explicit ordered roles")
    if not isinstance(payload["input_sha256"], list) or len(payload["input_sha256"]) != len(roles):
        raise ValueError("Image digests must match the explicit ordered roles")
    decoded = []
    for value, expected in zip(payload["images"], payload["input_sha256"], strict=True):
        raw = base64.b64decode(value, validate=True)
        if hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError("Condition image hash mismatch")
        with Image.open(io.BytesIO(raw)) as image:
            if image.size != MODEL_SIZE or image.mode != "RGB" or image.format != "PNG":
                raise ValueError("Expected RGB PNG 768x512, without automatic VAE upsampling")
            image.load()
        decoded.append(raw)
    return decoded


@contextmanager
def dense_lora_dispatch():
    """A shared optional GPTQ install must not gate adapters on dense BF16 layers."""
    import torch
    from peft.tuners.lora import model as peft_lora

    original = peft_lora.dispatch_gptq

    def dispatch(target, *args, **kwargs):
        base = target.get_base_layer() if hasattr(target, "get_base_layer") else target
        if isinstance(base, torch.nn.Linear) and base.weight.dtype == torch.bfloat16 and not hasattr(base, "qweight"):
            return None
        return original(target, *args, **kwargs)

    peft_lora.dispatch_gptq = dispatch
    try:
        yield
    finally:
        peft_lora.dispatch_gptq = original


class Engine:
    def __init__(self):
        from huggingface_hub import hf_hub_download, snapshot_download

        name = "pytorch_lora_weights.safetensors"
        if Path(CHECKPOINT).is_dir():
            adapter = Path(CHECKPOINT) / name
            if not adapter.is_file() and (Path(CHECKPOINT) / "model" / name).is_file():
                adapter = Path(CHECKPOINT) / "model" / name
        else:
            subfolder = os.getenv("RULER_LORA_SUBFOLDER") or None
            adapter = Path(hf_hub_download(CHECKPOINT, name, subfolder=subfolder,
                                           revision=os.getenv("RULER_LORA_REVISION")))
        self.checkpoint = str(adapter.parent.resolve())
        self.adapter_sha = sha256(adapter)
        if CHECKPOINT_SHA256 and self.adapter_sha != CHECKPOINT_SHA256:
            raise RuntimeError("LoRA SHA256 mismatch")
        self.model_root = (str(Path(MODEL_ROOT).resolve()) if Path(MODEL_ROOT).is_dir()
                           else snapshot_download(MODEL_ROOT, revision=os.getenv("RULER_EDIT_MODEL_REVISION")))
        self.text = self.vae = self.model = None
        self.split_modules = []
        self.config = {"model": self.model_root, "lora_rank": 16,
                       "lora_alpha": 16}

    def place_transformer(self, primary_free):
        if len(GPU_IDS) == 1 and primary_free >= 43000:
            self.model.to("cuda:0")
            return "stagewise_cpu"
        from accelerate import cpu_offload
        from accelerate.hooks import AlignDevicesHook, add_hook_to_module
        import torch

        transformer = self.model.transformer
        blocks = transformer.transformer_blocks
        if len(GPU_IDS) == 1:
            # Leave room for the largest streamed block and attention activations.
            resident = (primary_free - 6500) * 2**20
            for name, module in transformer.named_children():
                if name != "transformer_blocks":
                    resident -= sum(p.nbytes for p in module.parameters())
                    module.to("cuda:0")
            for block in blocks:
                size = sum(p.nbytes for p in block.parameters())
                if size <= resident:
                    block.to("cuda:0")
                    resident -= size
                else:
                    cpu_offload(block, torch.device("cuda:0"), offload_buffers=True)
                    self.split_modules.append(block)
            return "stagewise_cpu_offload_transformer"
        # Keep adjacent blocks together. Route the final activation back to the
        # sampler device; the text encoder and VAE are not resident at this stage.
        for name, module in transformer.named_children():
            if name != "transformer_blocks":
                module.to("cuda:0")
        for index, block in enumerate(blocks):
            device = "cuda:0" if index < len(blocks) // 2 else "cuda:1"
            block.to(device)
            if device == "cuda:1":
                add_hook_to_module(block, AlignDevicesHook(execution_device=device))
                self.split_modules.append(block)
        add_hook_to_module(transformer.norm_out, AlignDevicesHook(execution_device="cuda:0"))
        self.split_modules.append(transformer.norm_out)
        return "stagewise_cpu_split_transformer"

    def offload(self):
        import torch
        from accelerate.hooks import remove_hook_from_module

        for module in self.split_modules:
            remove_hook_from_module(module, recurse=True)
        self.split_modules.clear()
        if self.text and self.text.text_pipe:
            self.text.text_pipe.to("cpu")
        for model in (self.vae, self.model):
            if model is not None:
                model.to("cpu")
        gc.collect()
        torch.cuda.empty_cache()

    def generate(self, directory, update, cancelled):
        import torch
        from diffusers import AutoencoderKLQwenImage
        from diffusers.image_processor import VaeImageProcessor
        from qwen_editing import (
            FrozenEncoder, image_rgb, load_flow_model, restore_lora, decode, qwen_cfg, schedule,
        )

        def stage(message, **values):
            if cancelled():
                raise InterruptedError("Editing cancelled")
            update(message=message, **values)

        primary_free = check_gpu()
        if torch.cuda.device_count() != len(GPU_IDS):
            raise RuntimeError("Unexpected CUDA device count")
        for index in range(len(GPU_IDS)):
            # Older CUDA allocators initialize their per-device statistics lazily.
            torch.empty(1, device=f"cuda:{index}")
            torch.cuda.reset_peak_memory_stats(index)
        started = time.monotonic()
        metadata = json.loads((directory / "request.json").read_text(encoding="utf-8"))
        with torch.inference_mode():
            try:
                roles = validate_roles(metadata["input_roles"])
                files = condition_files(roles)
                stage(f"正在编码 {len(roles)} 张条件图与英文提示词", stage="text")
                if self.text is None:
                    self.text = FrozenEncoder(self.model_root, "cuda:0")
                    self.text.load_text()
                else:
                    self.text.text_pipe.to("cuda:0")
                row = {"instruction": metadata["prompt"], "split": "interactive", "input_roles": roles,
                       **{"condition_" + role: name for role, name in zip(roles, files, strict=True)}}
                encodings = self.text.text(row, directory)
                self.text.text_pipe.to("cpu")
                torch.cuda.empty_cache()

                stage(f"正在编码 768×512 · {len(roles)} 图 VAE 条件", stage="vae_encode")
                if self.vae is None:
                    self.vae = AutoencoderKLQwenImage.from_pretrained(
                        self.model_root, subfolder="vae", torch_dtype=torch.bfloat16,
                        local_files_only=True).requires_grad_(False).eval()
                    self.vae.enable_slicing()
                self.vae.to("cuda:0")
                processor = VaeImageProcessor(vae_scale_factor=16)
                references = []
                mean = torch.tensor(self.vae.config.latents_mean, device="cuda:0",
                                    dtype=torch.bfloat16).reshape(1, -1, 1, 1, 1)
                std = torch.tensor(self.vae.config.latents_std, device="cuda:0",
                                   dtype=torch.bfloat16).reshape(1, -1, 1, 1, 1)
                for name in files:
                    values = processor.preprocess(image_rgb(directory / name), height=512, width=768)
                    values = values.unsqueeze(2).to("cuda:0", dtype=torch.bfloat16)
                    encoded = self.vae.encode(values).latent_dist.mode()
                    references.append(((encoded - mean) / std).cpu())
                    del values, encoded
                del mean, std
                self.vae.to("cpu")
                torch.cuda.empty_cache()

                stage("正在载入 BF16 扩散模型与 LoRA", stage="transformer")
                if self.model is None:
                    with dense_lora_dispatch():
                        self.model = load_flow_model(self.config)
                    restore_lora(self.model, self.checkpoint)
                    self.model.requires_grad_(False).eval()
                transformer_placement = self.place_transformer(primary_free)
                batch = {key: value.unsqueeze(0).to("cuda:0") for key, value in encodings.items()}
                batch["references"] = [value.to("cuda:0") for value in references]
                batch["input_roles"] = roles
                shape = references[0].shape
                latent = torch.randn(tuple(shape[1:]), generator=torch.Generator().manual_seed(260908),
                                     dtype=torch.float32).bfloat16().unsqueeze(0).to("cuda:0")
                sampler = schedule(self.config, "cuda:0", shape[-2] * shape[-1] // 4, 40)
                negative_batch = {**batch, "prompt_embeds": batch["negative_prompt_embeds"],
                                  "prompt_mask": batch["negative_prompt_mask"]}
                for step, timestep in enumerate(sampler.timesteps):
                    stage(f"采样 {step + 1}/40 · RulerEdit", stage="sampling", step=step, steps=40)
                    sigma = (timestep / 1000).expand(1).to("cuda:0")
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        conditional = self.model(batch, latent, sigma)
                        negative = self.model(negative_batch, latent, sigma)
                        prediction = qwen_cfg(conditional, negative, 4.0)
                    latent = sampler.step(prediction, timestep, latent, return_dict=False)[0].bfloat16()
                    del conditional, negative, prediction
                del batch, negative_batch, references, encodings, sigma
                self.offload()

                stage("正在解码编辑结果", stage="decode", step=40, steps=40)
                self.vae.to("cuda:0")
                image = decode(self.vae, latent)[0]
                image.save(directory / "output.png")
                torch.cuda.synchronize()
                manifest = {
                    "profile": PROFILE, "model": "Qwen-Image-Edit-2511", "lora": "RulerEdit",
                    "lora_sha256": self.adapter_sha,
                    "physical_gpu": GPU_IDS[0], "physical_gpus": GPU_IDS,
                    "gpu_uuid": GPU_UUIDS[0] or None, "gpu_uuids": GPU_UUIDS if GPU_UUIDS != ("",) else None,
                    "dtype": "bfloat16", "quantization": None,
                    "offload": transformer_placement,
                    "optional_gptq_probe": "skipped_for_dense_bf16_layers",
                    "inference_steps": 40, "true_cfg_scale": 4.0, "seed": 260908,
                    "preprocessing": "qwen2511-native-vision384-variable-roles-vae768x512-mode-meanstd-en-v1",
                    "input_roles": roles, "role_ids": ROLE_IDS, "position_encoding_version": ROLE_VERSION,
                    "negative_prompt": " ", "input_sha256": metadata["input_sha256"],
                    "prompt_sha256": hashlib.sha256(metadata["prompt"].encode()).hexdigest(),
                    "gt_used_as_condition": False,
                    "wall_seconds": round(time.monotonic() - started, 3),
                    "peak_allocated_mib": round(torch.cuda.max_memory_allocated() / 2**20, 1),
                    "peak_reserved_mib": round(torch.cuda.max_memory_reserved() / 2**20, 1),
                    "peak_reserved_mib_by_gpu": {gpu: round(torch.cuda.max_memory_reserved(index) / 2**20, 1)
                                                 for index, gpu in enumerate(GPU_IDS)},
                }
                atomic_json(directory / "inference.json", manifest)
                stage("编辑完成", stage="done")
                return manifest
            finally:
                self.offload()


class Service:
    def __init__(self, root, engine):
        self.root, self.engine = root, engine
        self.jobs = {}
        self.lock = threading.RLock()
        self.pending = queue.Queue(maxsize=4)
        self.worker = threading.Thread(target=self.work, daemon=True, name="gpu-edit-worker")
        self.worker.start()

    def snapshot(self, job_id):
        with self.lock:
            return {key: value for key, value in self.jobs[job_id].items()
                    if key not in {"cancel", "fingerprint"}}

    def update(self, job_id, **values):
        with self.lock:
            self.jobs[job_id].update(values)

    def submit(self, payload):
        decoded = validate_payload(payload)
        job_id = payload["id"]
        fingerprint = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
        with self.lock:
            if job_id in self.jobs:
                if self.jobs[job_id]["fingerprint"] != fingerprint:
                    raise ValueError("Job id already belongs to different inputs")
                return self.snapshot(job_id)
            if self.pending.full():
                raise RuntimeError("GPU editing queue is full")
            if len(self.jobs) >= 128:
                finished = next((key for key, job in self.jobs.items()
                                 if job["status"] in {"failed", "completed", "cancelled"}), None)
                if finished:
                    del self.jobs[finished]
            directory = self.root / job_id
            if directory.exists():
                raise ValueError("Job id belongs to a previous service run; submit a new job")
            directory.mkdir(parents=True, exist_ok=False)
            for name, raw in zip(condition_files(payload["input_roles"]), decoded, strict=True):
                (directory / name).write_bytes(raw)
            atomic_json(directory / "request.json", {key: value for key, value in payload.items() if key != "images"})
            self.jobs[job_id] = {"id": job_id, "status": "queued", "message": f"等待 GPU {gpu_label()}",
                                 "cancel": threading.Event(), "fingerprint": fingerprint}
            self.pending.put_nowait(job_id)
            return self.snapshot(job_id)

    def cancel(self, job_id):
        with self.lock:
            job = self.jobs[job_id]
            if job["status"] in {"queued", "running"}:
                job["cancel"].set()
                job["message"] = "正在停止，等待当前 GPU 操作结束"
            return self.snapshot(job_id)

    def work(self):
        while True:
            job_id = self.pending.get()
            cancel = self.jobs[job_id]["cancel"]
            try:
                if cancel.is_set():
                    raise InterruptedError("Editing cancelled")
                self.update(job_id, status="running")
                manifest = self.engine.generate(self.root / job_id,
                                                lambda **values: self.update(job_id, **values),
                                                cancel.is_set)
                if cancel.is_set():
                    raise InterruptedError("Editing cancelled")
                self.update(job_id, status="completed", message="编辑完成", manifest=manifest)
            except InterruptedError:
                self.update(job_id, status="cancelled", message="编辑已停止")
            except Exception as error:
                traceback.print_exc()
                self.update(job_id, status="failed", message=str(error)[:500])
            finally:
                try:
                    atomic_json(self.root / job_id / "job.json", self.snapshot(job_id))
                except Exception as error:
                    traceback.print_exc()
                    self.update(job_id, persistence_warning=str(error)[:300])
                finally:
                    self.pending.task_done()


def make_handler(service, token):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            print(format % args, flush=True)

        def respond(self, code, value):
            raw = json.dumps(value, ensure_ascii=False).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            self.dispatch()

        def do_POST(self):
            self.dispatch()

        def dispatch(self):
            if not hmac.compare_digest(self.headers.get("Authorization", ""), "Bearer " + token):
                self.respond(401, {"error": "Unauthorized"})
                return
            try:
                route = self.path
                if self.command == "GET" and route == "/health":
                    alive = service.worker.is_alive()
                    self.respond(200, {"status": "ready" if alive else "failed",
                                       "worker_alive": alive, "profile": PROFILE, "model": "RulerEdit",
                                       "lora_sha256": service.engine.adapter_sha,
                                       "physical_gpu": GPU_IDS[0], "physical_gpus": GPU_IDS,
                                       "queue_size": service.pending.qsize()})
                    return
                if self.command == "POST" and route == "/jobs":
                    length = int(self.headers.get("Content-Length", 0))
                    if not 0 < length <= 16 * 1024 * 1024:
                        raise ValueError("Request too large or missing Content-Length")
                    self.connection.settimeout(20)
                    self.respond(202, service.submit(json.loads(self.rfile.read(length))))
                    return
                match = re.fullmatch(r"/jobs/([a-f0-9]{32})(/cancel|/result)?", route)
                if not match:
                    self.respond(404, {"error": "Not found"})
                    return
                job_id, action = match.groups()
                if self.command == "POST" and action == "/cancel":
                    self.respond(200, service.cancel(job_id))
                elif self.command == "GET" and not action:
                    self.respond(200, service.snapshot(job_id))
                elif self.command == "GET" and action == "/result":
                    job = service.snapshot(job_id)
                    if job["status"] != "completed":
                        self.respond(409, {"error": "Result is not ready"})
                        return
                    raw = (service.root / job_id / "output.png").read_bytes()
                    self.respond(200, {"image": base64.b64encode(raw).decode("ascii"),
                                       "manifest": job["manifest"]})
                else:
                    self.respond(405, {"error": "Method not allowed"})
            except KeyError:
                self.respond(404, {"error": "Job not found"})
            except (ValueError, TypeError) as error:
                self.respond(422, {"error": str(error)[:300]})
            except RuntimeError as error:
                self.respond(503, {"error": str(error)[:300]})
    return Handler


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--runtime", type=Path, default=Path("runtime/edit"))
    parser.add_argument("--port", type=int, default=5542)
    args = parser.parse_args()
    token = os.getenv("RULER_EDIT_TOKEN")
    if not token or len(token) < 32:
        parser.error("Set a shared RULER_EDIT_TOKEN of at least 32 characters")
    os.environ.setdefault("CUDA_VISIBLE_DEVICES",
                          ",".join(GPU_UUIDS) if GPU_UUIDS != ("",) else gpu_label())
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    os.environ.setdefault("MKL_NUM_THREADS", "4")
    check_gpu()
    engine = Engine()
    service = Service(args.runtime, engine)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(service, token))
    print(f"Ready: GPU {gpu_label()}, BF16 RulerEdit", flush=True)
    server.serve_forever()
