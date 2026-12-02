"""Send verified model inputs to the local HTTP editing worker."""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import os
from pathlib import Path
import signal
import time
import urllib.error
import urllib.request

from PIL import Image

from edit_common import (
    CHECKPOINT_SHA256, EDIT_URL, MODEL_SIZE, PROFILE, atomic_json, from_canvas, sha256, validate_roles, condition_files,
)


def transport(base_url, token, route, payload=None, timeout=10):
    body = None if payload is None else json.dumps(payload).encode()
    request = urllib.request.Request(base_url.rstrip("/") + route, data=body, headers={
        "Authorization": "Bearer " + token, "Content-Type": "application/json",
    })
    # Local worker traffic bypasses workstation proxies.
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(request, timeout=timeout) as response:
            return json.load(response)
    except urllib.error.HTTPError as error:
        try:
            detail = json.load(error).get("error", str(error.code))
        except (ValueError, OSError):
            detail = str(error.code)
        raise RuntimeError(f"Editing service: {detail}") from error


def service_health(timeout=1.5):
    health = transport(EDIT_URL, os.environ["RULER_EDIT_TOKEN"], "/health", timeout=timeout)
    if (health.get("worker_alive") is not True or health.get("profile") != PROFILE
            or (CHECKPOINT_SHA256 and health.get("lora_sha256") != CHECKPOINT_SHA256)):
        return {**health, "status": "unavailable"}
    return health


def run(request_path, output, *, base_url, token, timeout=1700):
    request_path, output = Path(request_path), Path(output)
    metadata = json.loads(request_path.read_text(encoding="utf-8"))
    if metadata.get("gt_used") is not False or metadata.get("edit_profile") != PROFILE:
        raise ValueError("Expected source-only frozen Qwen editing conditions")
    if metadata.get("model_canvas", {}).get("model_size") != list(MODEL_SIZE):
        raise ValueError("Expected canonical model canvas")
    files = metadata.get("input_images")
    roles = validate_roles(metadata.get("input_roles"))
    if files != condition_files(roles):
        raise ValueError("Expected ordered source/MOVE/RESIZE reference files")
    images = []
    for name, expected in zip(files, metadata["input_sha256"], strict=True):
        path = request_path.parent / name
        if sha256(path) != expected:
            raise ValueError("Frozen condition hash changed")
        with Image.open(path) as image:
            if image.size != MODEL_SIZE or image.mode != "RGB":
                raise ValueError("Expected RGB 768x512 conditions")
        images.append(base64.b64encode(path.read_bytes()).decode("ascii"))
    payload = {"id": request_path.parent.name, "profile": PROFILE, "images": images, "input_roles": roles,
               "input_sha256": metadata["input_sha256"],
               "prompt": metadata["prompt_model_en"], "gt_used": False}
    stopped = False

    def stop(_signum, _frame):
        nonlocal stopped
        stopped = True

    previous = {sig: signal.signal(sig, stop) for sig in (signal.SIGTERM, signal.SIGINT)}
    remote_id = None
    finished = False
    deadline = time.monotonic() + timeout
    try:
        # Known id also permits cancellation if the response to submission is lost.
        remote_id = payload["id"]
        job = transport(base_url, token, "/jobs", payload)
        while True:
            atomic_json(output.parent / "adapter_progress.json", job)
            if stopped:
                raise InterruptedError("Editing cancelled")
            if job["status"] == "completed":
                result = transport(base_url, token, f"/jobs/{remote_id}/result", timeout=30)
                manifest = result["manifest"]
                if ((CHECKPOINT_SHA256 and manifest["lora_sha256"] != CHECKPOINT_SHA256)
                        or manifest["input_sha256"] != payload["input_sha256"]
                        or manifest["profile"] != PROFILE
                        or manifest["prompt_sha256"] != hashlib.sha256(payload["prompt"].encode()).hexdigest()
                        or manifest.get("input_roles") != roles):
                    raise ValueError("Inference provenance differs from frozen request")
                raw = base64.b64decode(result["image"], validate=True)
                with Image.open(io.BytesIO(raw)) as image:
                    image.load()
                    restored = from_canvas(image.convert("RGB"), metadata["model_canvas"])
                (output.parent / "model_output.png").write_bytes(raw)
                restored.save(output)
                atomic_json(output.parent / "inference.json", {
                    **manifest, "model_canvas": metadata["model_canvas"],
                    "output_coordinate_size": list(restored.size), "output_sha256": sha256(output),
                })
                finished = True
                return
            if job["status"] in ("failed", "cancelled"):
                finished = True
                raise RuntimeError(job.get("message", job["status"]))
            if time.monotonic() >= deadline:
                raise TimeoutError("Remote editing exceeded its time budget")
            time.sleep(.5)
            job = transport(base_url, token, f"/jobs/{remote_id}")
    finally:
        if remote_id and not finished:
            try:
                transport(base_url, token, f"/jobs/{remote_id}/cancel", {}, timeout=2)
            except Exception as error:
                print(f"Remote cancellation could not be confirmed: {error}", flush=True)
        for sig, handler in previous.items():
            signal.signal(sig, handler)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--request", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    try:
        run(args.request, args.output, base_url=EDIT_URL, token=os.environ["RULER_EDIT_TOKEN"])
    except Exception as error:
        atomic_json(args.output.parent / "adapter_progress.json",
                    {"status": "failed", "message": str(error)[:500]})
        raise
