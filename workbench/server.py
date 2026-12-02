"""RulerEdit workbench API for trusted local use."""

from __future__ import annotations

import asyncio
import contextlib
import copy
import functools
import io
import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import uuid
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps, UnidentifiedImageError
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from edit_common import PROFILE as QWEN_EDIT_PROFILE, canvas_transform, to_canvas
from edit_public import HEALTH_FIELDS, INFERENCE_FIELDS, REQUEST_FIELDS, project_fields, public_edit

SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS))
from point_agent.geometry import Geometry, GeometryError, LIFT_POLICY, digest
from point_agent.protocol import CONTROL_CONTRACT, PLAN_SCHEMA, WORKBENCH_DUAL_PROFILE as WORKBENCH_PROFILE
from point_agent.dual import paired_rulers
from prompt_contract import PREFIX_EN, PROTOCOL as PROMPT_PROTOCOL, english_instruction
from agent_settings import Settings
from agent_history import chat_history, text_content

RUNTIME = Path(os.environ.get("RULER_RUNTIME", ROOT / "runtime")).resolve()
WEBSITE = Path(os.environ.get("RULER_WEBSITE", ROOT / "website"))
DEPTH_BACKEND = "moge3"
PYTHON = os.environ.get("RULER_PYTHON", sys.executable)
ROLES = {"R0", "R1", "A", "B", "P", "M"}
POINT_ID = re.compile(r"^(R0|R1|A|B|P|M|X[1-9][0-9]{0,5}|G_[A-Za-z0-9_]{1,48})$")
SAFE_ID = re.compile(r"^[a-f0-9]{32}$")
EXECUTOR = ThreadPoolExecutor(max_workers=3, thread_name_prefix="ruler-jobs")
DEPTH_LOCK = threading.Lock()
STATE_LOCK = threading.RLock()
JOBS: dict[str, dict] = {}
PROCESSES: dict[str, subprocess.Popen] = {}
AGENT_SETTINGS = Settings()
AGENT_TIMEOUT = 300
AGENT_BUDGET = 1200
Image.MAX_IMAGE_PIXELS = 24_000_000
ALLOWED_ORIGIN = re.compile(
    os.environ.get("RULER_ALLOWED_ORIGIN_REGEX",
                   r"https?://(localhost|127\.0\.0\.1)(:\d+)?"))

app = FastAPI(title="RulerEdit", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origin_regex=ALLOWED_ORIGIN.pattern,
    allow_methods=["GET", "POST", "PATCH", "DELETE"],
    allow_headers=["Content-Type", "Last-Event-ID"],
)


@app.middleware("http")
async def reject_foreign_writes(request: Request, call_next):
    # Apply the same trust boundary to Host, including requests without Origin.
    if not ALLOWED_ORIGIN.fullmatch(f"{request.url.scheme}://{request.headers.get('host', '')}"):
        return JSONResponse({"detail": "Untrusted host"}, status_code=403)
    origin = request.headers.get("origin")
    if request.method in {"POST", "PATCH", "DELETE", "PUT"} and origin and not ALLOWED_ORIGIN.fullmatch(origin):
        return JSONResponse({"detail": "Untrusted browser origin"}, status_code=403)
    if request.url.path == "/api/agent/settings" and request.method in {"POST", "DELETE"}:
        if request.headers.get("sec-fetch-site") == "cross-site":
            return JSONResponse({"detail": "Untrusted browser origin"}, status_code=403)
        if request.method == "POST" and request.headers.get("content-type", "").split(";")[0] != "application/json":
            return JSONResponse({"detail": "JSON required"}, status_code=415)
    return await call_next(request)


@app.get("/api/agent/settings")
def agent_settings():
    return AGENT_SETTINGS.snapshot().public()


@app.post("/api/agent/settings")
async def save_agent_settings(request: Request):
    try:
        raw = await request.body()
        if len(raw) > 12000:
            raise ValueError()
        data = json.loads(raw)
        if not isinstance(data, dict) or set(data) - {"key", "base_url", "model"}:
            raise ValueError()
        if any(not isinstance(value, str) for value in data.values()):
            raise ValueError()
        return AGENT_SETTINGS.update(**data)
    except (ValueError, TypeError):
        raise HTTPException(422, "Provide a key, model and HTTP(S) base URL without credentials, queries or fragments") from None


@app.delete("/api/agent/settings")
def clear_agent_settings():
    return AGENT_SETTINGS.update(clear=True)


@app.get("/api/agent/system-prompt")
def agent_system_prompt():
    from point_agent.agent import SYSTEM
    suffix = (ROOT / "prompts/agent-system.md").read_text(encoding="utf-8")
    return {"model": AGENT_SETTINGS.snapshot().model, "profile": WORKBENCH_PROFILE,
            "core": SYSTEM, "workbench": suffix, "combined": SYSTEM + "\n\n" + suffix}


def atomic_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def project_path(project_id: str):
    if not SAFE_ID.fullmatch(project_id):
        raise HTTPException(404, "Project not found")
    path = RUNTIME / "projects" / project_id
    if not (path / "project.json").is_file():
        raise HTTPException(404, "Project not found")
    return path


def meta_update(path, **values):
    with STATE_LOCK:
        data = read_json(path / "project.json")
        data.update(values)
        atomic_json(path / "project.json", data)


def annotation_doc(project_id, changes=None):
    with STATE_LOCK:
        path = project_path(project_id) / "state.json"
        doc = read_json(path) if path.is_file() else {"data": {}, "revision": 0}
        if changes:
            for change in changes:
                target = doc["data"]
                for key in change["path"][:-1]:
                    if not isinstance(target.get(key), dict):
                        target[key] = {}
                    target = target[key]
                target[change["path"][-1]] = change.get("value")
            doc["revision"] += 1
            atomic_json(path, doc)
        return doc


def resolve_points(state):
    points = state.get("points", {})

    def resolve(key, seen=None):
        seen = set() if seen is None else seen
        if key in seen:
            raise ValueError("Control binding cycle")
        seen.add(key)
        point = points.get(key)
        if point is None:
            return None
        if point.get("bind"):
            pixel = resolve(point["bind"], seen)
            if pixel is None:
                raise ValueError("Binding refers to a missing point")
            return pixel
        return point["pixel"]
    return {key: resolve(key) for key, point in points.items() if point is not None}


def validate_state(state, width, height):
    if set(state) - {"points", "segments", "intent_segments", "kind", "ratio", "alpha", "prompt", "reference_locked", "snap",
                     "companion", "coupling", "agent_mode"}:
        raise ValueError("Unknown state fields")
    if state.get("kind", "resize") not in ("move", "resize"):
        raise ValueError("Unknown operation")
    ratio, alpha = state.get("ratio", 1), state.get("alpha", 0)
    if not isinstance(ratio, (int, float)) or not math.isfinite(ratio) or not 0 < ratio <= 10000:
        raise ValueError("Ratio must be positive and <=10000")
    if not isinstance(alpha, (int, float)) or not math.isfinite(alpha) or not 0 <= alpha <= 1:
        raise ValueError("Anchor fraction must be in [0,1]")
    if state.get("kind") == "move" and alpha != 0:
        raise ValueError("MOVE anchor fraction must be zero")
    if not isinstance(state.get("prompt", ""), str) or len(state.get("prompt", "")) > 8000:
        raise ValueError("Prompt exceeds 8000 characters")
    if state.get("agent_mode", "auto") not in ("auto", "move", "resize", "move_resize"):
        raise ValueError("Invalid agent mode")
    companion = state.get("companion")
    if companion is not None:
        if not isinstance(companion, dict) or set(companion) != {"kind", "pixels", "target_length_ratio_d", "anchor_fraction"}:
            raise ValueError("Invalid companion ruler")
        if set(companion["pixels"]) != {"R0", "R1", "A", "B", "P"}:
            raise ValueError("Companion requires five public controls")
        validate_state({"points": {k: {"pixel": v} for k, v in companion["pixels"].items()},
                        "kind": companion["kind"], "ratio": companion["target_length_ratio_d"],
                        "alpha": companion["anchor_fraction"]}, width, height)
        if companion["kind"] == state.get("kind", "resize"):
            raise ValueError("Companion must have the opposite operation")
        if not isinstance(state.get("coupling"), dict):
            raise ValueError("Dual rulers need their source correspondence")
    for name in ("reference_locked", "snap"):
        if name in state and not isinstance(state[name], bool):
            raise ValueError(f"{name} must be boolean")
    points = state.get("points", {})
    if not isinstance(points, dict) or len(points) > 512:
        raise ValueError("At most 512 points")
    for key, point in points.items():
        if not POINT_ID.fullmatch(key):
            raise ValueError("Invalid point ID")
        if point is None:
            continue
        if not isinstance(point, dict) or set(point) - {"pixel", "bind"}:
            raise ValueError("Invalid point")
        pixel = point.get("pixel")
        if not isinstance(pixel, list) or len(pixel) != 2:
            raise ValueError("Expected [x,y]")
        if not all(isinstance(x, (int, float)) and math.isfinite(x) for x in pixel):
            raise ValueError("Nonfinite point")
        if not (0 <= pixel[0] < width and 0 <= pixel[1] < height):
            raise ValueError("Pixel outside source")
        if point.get("bind") and not isinstance(point["bind"], str):
            raise ValueError("Invalid binding")
    resolved = resolve_points(state)
    segments = state.get("segments", {})
    if not isinstance(segments, dict) or len(segments) > 512:
        raise ValueError("At most 512 segments")
    for key, segment in segments.items():
        if not re.fullmatch(r"L[1-9][0-9]{0,5}", key):
            raise ValueError("Invalid segment ID")
        if segment is not None and (
            set(segment) != {"start", "end"} or segment["start"] not in resolved
            or segment["end"] not in resolved
        ):
            raise ValueError("Invalid segment endpoints")
    intents = state.get("intent_segments", {})
    if not isinstance(intents, dict) or len(intents) > 512:
        raise ValueError("At most 512 intent segment entries")
    if sum(value is not None for value in intents.values()) > 64:
        raise ValueError("At most 64 active intent segments")
    for key, sketch in intents.items():
        if not re.fullmatch(r"S[1-9][0-9]{0,5}", key):
            raise ValueError("Invalid intent segment ID")
        if sketch is None:
            continue
        if not isinstance(sketch, dict) or set(sketch) != {"pixels", "label", "kind"}:
            raise ValueError("Invalid intent segment")
        if sketch["kind"] not in ("move", "resize"):
            raise ValueError("Invalid intent operation")
        if not isinstance(sketch["label"], str) or len(sketch["label"]) > 160:
            raise ValueError("Intent label exceeds 160 characters")
        pair = sketch["pixels"]
        if not isinstance(pair, list) or len(pair) != 2:
            raise ValueError("Expected two intent endpoints")
        for pixel in pair:
            if (not isinstance(pixel, list) or len(pixel) != 2
                    or not all(type(x) in (int, float) and math.isfinite(x) for x in pixel)
                    or not (0 <= pixel[0] < width and 0 <= pixel[1] < height)):
                raise ValueError("Invalid intent pixel")
        if math.dist(*pair) < 1:
            raise ValueError("Intent segment must span at least one source pixel")
    return resolved


def geometry_for(path):
    return Geometry(path / "source.png", path / "prediction.npz")


def geometry_result(path, state):
    meta = read_json(path / "project.json")
    pixels = validate_state(state, meta["width"], meta["height"])
    geometry = geometry_for(path)
    diagnostics = {key: geometry.lift(pixel) for key, pixel in pixels.items() if key != "M"}
    result = {"points": diagnostics, "ruler": None, "error": None, "segments": {}}
    if all(pixels.get(key) is not None for key in ("R0", "R1", "A", "B", "P")):
        try:
            result["ruler"] = geometry.ruler(pixels, state.get("ratio", 1), state.get("alpha", 0),
                                              state.get("kind", "resize"))
        except (GeometryError, ValueError) as error:
            result["error"] = str(error)
            result["error_details"] = getattr(error, "details", {})
    if result["ruler"] and state.get("companion"):
        try:
            other = state["companion"]
            second = geometry.ruler(other["pixels"], other["target_length_ratio_d"],
                                    other["anchor_fraction"], other["kind"])
            result["rulers"] = paired_rulers(
                geometry, {"kind": state["kind"], "ruler": result["ruler"]},
                {"kind": other["kind"], "ruler": second}, state["coupling"])
        except (GeometryError, ValueError, KeyError, TypeError) as error:
            result["error"] = str(error)
            result["ruler"] = None
    for name, segment in state.get("segments", {}).items():
        if segment is None:
            continue
        first, second = (diagnostics.get(segment[key], {}).get("xyz") for key in ("start", "end"))
        length = float(np.linalg.norm(np.asarray(first) - second)) if first is not None and second is not None else None
        reference = result["ruler"]["reference_length"] if result["ruler"] else None
        result["segments"][name] = {"length": length, "ratio_d": length / reference if reference and length is not None else None}
    return result


def materialize_depth(path):
    geometry = geometry_for(path)
    depth = geometry.depth.astype("<f4")
    depth.tofile(path / "depth.f32")
    meta_update(path, depth_status="ready", depth_message="深度已就绪",
                intrinsics=geometry.k.tolist(), frame=geometry.frame,
                depth_url=f"/api/projects/{path.name}/depth.f32")


def choose_device():
    explicit = os.environ.get("RULER_DEPTH_DEVICE", "cpu")
    if explicit != "auto":
        return explicit
    try:
        rows = subprocess.check_output([
            "nvidia-smi", "--query-gpu=index,memory.free,utilization.gpu",
            "--format=csv,noheader,nounits"], text=True, timeout=10).splitlines()
        for row in rows:
            index, free, utilization = map(int, row.split(","))
            if free >= 12000 and utilization < 10:
                return f"cuda:{index}"
    except (OSError, subprocess.SubprocessError, ValueError):
        pass
    return "cpu"


def run_depth(path):
    with DEPTH_LOCK:
        try:
            device = choose_device()
            meta_update(path, depth_status="running", depth_message=f"正在估计深度 · {DEPTH_BACKEND} / {device}")
            command = [
                PYTHON, str(SCRIPTS / "predict_depth.py"),
                "--image", str(path / "source.png"), "--output", str(path / "prediction.npz"),
                "--backend", DEPTH_BACKEND,
                "--device", device, "--process-res", "1536",
            ]
            with (path / "depth.log").open("w") as log:
                subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=900,
                               env={**os.environ, "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4"})
            materialize_depth(path)
        except Exception as error:
            meta_update(path, depth_status="failed",
                        depth_message=f"深度估计失败：{type(error).__name__}。可重试，详细日志保存在服务端。")


def new_project(name, image, native_size):
    project_id = uuid.uuid4().hex
    path = RUNTIME / "projects" / project_id
    path.mkdir(parents=True)
    image.save(path / "source.png")
    width, height = image.size
    meta = {
        "id": project_id, "name": name[:120], "width": width, "height": height,
        "native_size": list(native_size), "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "depth_status": "queued", "depth_message": "等待深度估计",
        "source_url": f"/api/projects/{project_id}/source.png",
    }
    atomic_json(path / "project.json", meta)
    EXECUTOR.submit(run_depth, path)
    return read_json(path / "project.json")


@app.get("/api/health")
def health():
    config = AGENT_SETTINGS.snapshot().public()
    edit = None
    if os.environ.get("RULER_EDIT_TOKEN"):
        try:
            from edit_adapter import service_health
            edit = service_health()
        except Exception:
            edit = {"status": "unavailable", "model": "RulerEdit"}
    return {"status": "ok", "protocol": "axis_anchor_ruler_v2", "lift_policy": LIFT_POLICY,
            "agent_available": config["configured"],
            "agent_service": {**config, "max_turns": 24,
                              "request_timeout": AGENT_TIMEOUT, "total_budget": AGENT_BUDGET},
            "edit_configured": bool(os.environ.get("RULER_EDIT_TOKEN")),
            "edit_service": project_fields(edit, HEALTH_FIELDS) if edit else None,
            "depth_backend": DEPTH_BACKEND}


@app.get("/api/projects")
def projects():
    result = []
    for path in (RUNTIME / "projects").glob("*/project.json"):
        try:
            result.append(read_json(path))
        except (OSError, ValueError):
            continue
    return sorted(result, key=lambda row: row["created_at"], reverse=True)


@app.post("/api/projects", status_code=201)
async def upload(file: UploadFile = File(...)):
    raw = await file.read(25 * 1024 * 1024 + 1)
    if len(raw) > 25 * 1024 * 1024:
        raise HTTPException(413, "图片不能超过 25 MB")
    try:
        image = Image.open(io.BytesIO(raw))
        if image.width * image.height > 24_000_000:
            raise HTTPException(413, "图片不能超过 2400 万像素")
        image = ImageOps.exif_transpose(image).convert("RGB")
        native = image.size
        image.thumbnail((1536, 1536), Image.Resampling.LANCZOS)
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as error:
        raise HTTPException(422, "无法读取图片") from error
    result = new_project(Path(file.filename or "未命名图片").name, image, native)
    (project_path(result["id"]) / "original.upload").write_bytes(raw)
    return {**result, "state": {}, "revision": 0}


@app.get("/api/projects/{project_id}")
def get_project(project_id: str):
    path = project_path(project_id)
    latest_project_job(project_id, "edit")
    doc = annotation_doc(project_id)
    return {**read_json(path / "project.json"), "state": doc["data"], "revision": doc["revision"]}


class Patch(BaseModel):
    changes: list[dict] = Field(max_length=1024)


@app.patch("/api/projects/{project_id}/state")
def patch_state(project_id: str, patch: Patch):
    path = project_path(project_id)
    with STATE_LOCK:
        doc = annotation_doc(project_id)
        state = copy.deepcopy(doc["data"])
        for change in patch.changes:
            keys = change.get("path")
            if not isinstance(keys, list) or not keys or len(keys) > 3 or not all(isinstance(k, str) for k in keys):
                raise HTTPException(422, "Invalid patch path")
            target = state
            for key in keys[:-1]:
                if not isinstance(target.get(key), dict):
                    target[key] = {}
                target = target[key]
            target[keys[-1]] = change.get("value")
        meta = read_json(path / "project.json")
        try:
            validate_state(state, meta["width"], meta["height"])
        except (ValueError, TypeError, KeyError) as error:
            raise HTTPException(422, str(error)) from error
        return annotation_doc(project_id, patch.changes)


@app.get("/api/projects/{project_id}/{asset}")
def project_asset(project_id: str, asset: str):
    path = project_path(project_id)
    if asset not in {"source.png", "depth.f32"} or not (path / asset).is_file():
        raise HTTPException(404, "Asset not ready")
    return FileResponse(path / asset, headers={"Cache-Control": "no-cache"})


@app.post("/api/projects/{project_id}/depth/retry")
def retry_depth(project_id: str):
    path = project_path(project_id)
    with STATE_LOCK:
        if read_json(path / "project.json")["depth_status"] != "failed":
            raise HTTPException(409, "Only failed depth jobs may be retried")
        if (path / "prediction.npz").is_file():
            materialize_depth(path)
        else:
            meta_update(path, depth_status="queued", depth_message="等待重新估计深度")
            EXECUTOR.submit(run_depth, path)
    return {"ok": True}


class GeometryRequest(BaseModel):
    state: dict


@app.post("/api/projects/{project_id}/geometry")
def inspect_geometry(project_id: str, body: GeometryRequest):
    path = project_path(project_id)
    if read_json(path / "project.json")["depth_status"] != "ready":
        raise HTTPException(409, "Depth not ready")
    try:
        return geometry_result(path, body.state)
    except (ValueError, TypeError, KeyError) as error:
        raise HTTPException(422, str(error)) from error


def new_job(project_id, kind):
    job = {"id": uuid.uuid4().hex, "project_id": project_id, "kind": kind, "status": "queued",
           "created_at": time.time(), "events": []}
    if kind == "agent":
        job["agent_active_seconds"] = 0
    directory = RUNTIME / "jobs" / job["id"]
    directory.mkdir(parents=True)
    with STATE_LOCK:
        JOBS[job["id"]] = job
        save_job(job)
    return job


def save_job(job):
    atomic_json(RUNTIME / "jobs" / job["id"] / "job.json", {k: v for k, v in job.items() if k != "events"})


def job_update(job, **values):
    with STATE_LOCK:
        job.update(values)
        save_job(job)


def event(job, kind, **payload):
    with STATE_LOCK:
        row = {"id": len(job["events"]), "kind": kind, "time": time.time(), **payload}
        job["events"].append(row)
        with (RUNTIME / "jobs" / job["id"] / "events.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


@functools.lru_cache(maxsize=1)
def guide_modules():
    # Reuse the swept-surface and shifted-scene renderers without dataset adapters.
    os.environ.setdefault("NUMBA_CACHE_DIR", str(RUNTIME / "numba-cache"))
    import sweep
    import transport
    return sweep, transport


def build_conditions(path, state, folder, on_inputs_ready=None):
    result = geometry_result(path, state)
    if result["ruler"] is None:
        raise ValueError(result["error"] or "请先放置完整的五点控制")
    pixels = resolve_points(state)
    if pixels.get("M") is None:
        raise ValueError("请放置对象定位点 M；M 只参与第一张图，不取深")
    if not state.get("prompt", "").strip():
        raise ValueError("请输入图像编辑提示词")
    geometry = geometry_for(path)
    target = result["ruler"]
    targets = result.get("rulers", {state["kind"]: target})
    source = cv2.imread(str(path / "source.png"))
    marked = source.copy()
    point = tuple(np.floor(np.asarray(pixels["M"]) + .5).astype(int))
    cv2.circle(marked, point, 5, (20, 23, 23), -1, cv2.LINE_AA)
    cv2.circle(marked, point, 3, (255, 128, 32), -1, cv2.LINE_AA)
    folder.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(folder / "editor_source.png"), marked)
    sweep, transport = guide_modules()
    points, valid = sweep.depth_points(geometry.depth, geometry.k)
    references = {}
    if "move" in targets:
        target = targets["move"]
        delta = np.asarray(target["direction"]) * target["length"]
        reference, coverage = transport.forward_splat(source, points, valid, delta, geometry.k)
        np.savez_compressed(folder / "geometry_layers.npz", coverage=coverage, delta_camera=delta)
        references["move"] = reference
        if "resize" in targets:
            shutil.copyfile(folder / "geometry_layers.npz", folder / "move_geometry_layers.npz")
    if "resize" in targets:
        target = targets["resize"]
        ruler = {"d": target["reference_length"], "q": np.asarray(target["direction"]),
                 "length": target["length"], "midpoint": np.asarray(target["midpoint"])}
        support = sweep.source_support(points, valid, ruler)
        z, opacity, hits = sweep.render_selection(
            points, support, ruler, geometry.k, geometry.depth.shape)
        occupied = np.isfinite(z)
        limits = (min(float(geometry.depth[valid].min()), float(z[occupied].min()) if occupied.any() else float("inf")),
                  max(float(geometry.depth[valid].max()), float(z[occupied].max()) if occupied.any() else -float("inf")))
        overlay = sweep.color_overlay(z, opacity, limits)
        # Match the published dataset: body alpha is exactly 0.5, not 128/255.
        body, ends = sweep.opacity_layers(overlay, opacity)
        body_pixels = body[..., 3] > 0
        weight = np.where(body_pixels, .5, ends[..., 3] / 255.)[..., None]
        colors = np.where(body_pixels[..., None], body[..., :3], ends[..., :3])
        reference = np.rint(source * (1 - weight) + colors * weight).astype(np.uint8)
        cv2.imwrite(str(folder / "sweep.png"), overlay)
        np.savez_compressed(folder / "geometry_layers.npz", depth=z, opacity=opacity, hits=hits, support=support)
        a, b = [tuple(np.rint(pixel).astype(int)) for pixel in target["target_pixels"]]
        if max(abs(x) for xy in (a, b) for x in xy) > 2**30:
            raise ValueError("目标尺投影超出栅格器数值范围")
        for first, second in ((a, b), (b, a)):
            cv2.arrowedLine(reference, first, second, (20, 23, 23), 5, cv2.LINE_AA, tipLength=.035)
            cv2.arrowedLine(reference, first, second, (92, 244, 255), 2, cv2.LINE_AA, tipLength=.035)
        references["resize"] = reference
    roles = ["source"] + [kind for kind in ("move", "resize") if kind in references]
    reference_files = {kind: ("editor_reference.png" if len(references) == 1 or kind == "move"
                               else "editor_resize.png") for kind in references}
    for kind, reference in references.items():
        cv2.imwrite(str(folder / reference_files[kind]), reference)
    model_canvas = canvas_transform((geometry.width, geometry.height))
    # Resize the unmarked source, then draw the locator at the trained 3px size.
    canonical = np.asarray(to_canvas(Image.fromarray(cv2.cvtColor(source, cv2.COLOR_BGR2RGB)),
                                     model_canvas)).copy()
    affine = np.asarray(model_canvas["pixel_center_affine"])
    point = tuple(np.floor(affine @ [*pixels["M"], 1] + .5).astype(int))
    cv2.circle(canonical, point, 5, (23, 23, 20), -1, cv2.LINE_AA)
    cv2.circle(canonical, point, 3, (32, 128, 255), -1, cv2.LINE_AA)
    Image.fromarray(canonical).save(folder / "editor_source.png")
    for kind, reference in references.items():
        to_canvas(Image.fromarray(cv2.cvtColor(reference, cv2.COLOR_BGR2RGB)),
                  model_canvas).save(folder / reference_files[kind])
    instruction_en = english_instruction({"prompt": state["prompt"]})
    components = {"reference_contract_en": PREFIX_EN, "user_request_en": instruction_en}
    input_files = ["editor_source.png"] + [reference_files[k] for k in roles[1:]]
    metadata = {
        "schema": "ruler_workbench_conditions_v1", "control_contract": "five_point_ruler_v1",
        "frame": geometry.frame, "kind": state["kind"], "sampling_policy": LIFT_POLICY,
        "editable_controls": {"pixels": {key: pixels[key] for key in ("R0", "R1", "A", "B", "P")},
                              "M": pixels["M"], "target_length_ratio_d": state["ratio"],
                              "anchor_fraction": state["alpha"], "reference_locked": state.get("reference_locked", False)},
        "prompt_components": components, "prompt_model_en": PREFIX_EN + instruction_en,
        "prompt_template": PROMPT_PROTOCOL, "prompt_language": "user", "instruction": instruction_en,
        "edit_profile": QWEN_EDIT_PROFILE, "model_canvas": model_canvas,
        "rendering": {"source_z_range_open": [.05, 40], "generated_near_z": .05,
                      "depth_color": "turbo", "gt_occlusion_used": False,
                      "compositor": "training_exact_body_half_endpoint_uint8_v1"},
        "input_images": input_files, "input_roles": roles,
        "input_sha256": [digest(folder / name) for name in input_files],
        "gt_used": False, "ruler": result["ruler"], "source_coordinate_size": [geometry.width, geometry.height],
    }
    if state.get("companion"):
        metadata.update(kind="move_resize", rulers=targets, coupling=state["coupling"],
                        companion=state["companion"])
    if on_inputs_ready:
        on_inputs_ready(metadata)
    atomic_json(folder / "request.json", metadata)
    return metadata


def terminate_process(process):
    if process.poll() is not None:
        return
    with contextlib.suppress(ProcessLookupError):
        os.killpg(process.pid, signal.SIGTERM)
    try:
        process.wait(timeout=3)
    except subprocess.TimeoutExpired:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGKILL)
        process.wait(timeout=10)


def wait_job_process(process, job, timeout):
    deadline = time.monotonic() + timeout
    last_progress = None
    try:
        while process.poll() is None:
            if job["status"] == "cancelled":
                terminate_process(process)
                return process.returncode
            if time.monotonic() >= deadline:
                raise TimeoutError("编辑适配器达到 30 分钟预算")
            progress_file = RUNTIME / "jobs" / job.get("id", "") / "adapter_progress.json"
            if progress_file.is_file():
                with contextlib.suppress(OSError, ValueError):
                    progress = read_json(progress_file)
                    visible = {key: progress[key] for key in ("stage", "step", "steps", "message")
                               if key in progress}
                    if visible != last_progress:
                        last_progress = visible
                        job_update(job, edit_progress=visible, message=visible.get("message", "编辑推理中"))
            time.sleep(.1)
        return process.returncode
    finally:
        terminate_process(process)


def adapter_command(directory):
    return [PYTHON, str(ROOT / "edit_adapter.py"), "--request", str(directory / "request.json"),
            "--output", str(directory / "output.png")]


def condition_worker(job, state, invoke_edit):
    try:
        with STATE_LOCK:
            if job["status"] == "cancelled":
                return
            job_update(job, status="running", message="Rendering visual cues")
        event(job, "status", text="Building model inputs and editing instruction")
        directory = RUNTIME / "jobs" / job["id"]
        def inputs_ready(metadata):
            urls = {key: f"/api/jobs/{job['id']}/assets/{name}" for key, name in (
                ("source_url", "editor_source.png"), ("reference_url", "editor_reference.png"))}
            if "editor_resize.png" in metadata["input_images"]:
                urls["resize_reference_url"] = f"/api/jobs/{job['id']}/assets/editor_resize.png"
            job_update(job, **urls, input_roles=metadata["input_roles"],
                       model_canvas=metadata.get("model_canvas"),
                       message="Model inputs ready; preparing the editing instruction")

        metadata = build_conditions(project_path(job["project_id"]), state, directory, inputs_ready)
        write_condition_bundle(directory)
        if job["status"] == "cancelled":
            return
        job_update(job, bundle_url=f"/api/jobs/{job['id']}/assets/conditions.zip",
                   prompt_model_en=metadata["prompt_model_en"],
                   instruction_en=metadata["prompt_components"].get("user_request_en"),
                   model_canvas=metadata.get("model_canvas"))
        if invoke_edit:
            command = adapter_command(directory)
            event(job, "status", text="调用已配置的图像编辑适配器")
            with (directory / "adapter.log").open("w") as log:
                process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                           cwd=directory, start_new_session=True)
                with STATE_LOCK:
                    PROCESSES[job["id"]] = process
                    if job["status"] == "cancelled":
                        with contextlib.suppress(ProcessLookupError):
                            os.killpg(process.pid, signal.SIGTERM)
                try:
                    code = wait_job_process(process, job, timeout=1800)
                finally:
                    PROCESSES.pop(job["id"], None)
            if job["status"] == "cancelled":
                return
            if code:
                progress_path = directory / "adapter_progress.json"
                detail = read_json(progress_path).get("message") if progress_path.is_file() else None
                raise RuntimeError(detail or "编辑适配器退出失败")
            with Image.open(directory / "output.png") as output:
                output.verify()
            job_update(job, result_url=f"/api/jobs/{job['id']}/assets/output.png")
            if (directory / "inference.json").is_file():
                manifest = read_json(directory / "inference.json")
                if list(output.size) != metadata["source_coordinate_size"]:
                    raise RuntimeError("编辑输出尺寸与工作源图不一致")
                job_update(job, inference=manifest)
                write_condition_bundle(directory)
        with STATE_LOCK:
            if job["status"] != "cancelled":
                job_update(job, status="completed", message="编辑完成" if invoke_edit else f"{len(metadata['input_images'])} 图条件已生成")
                event(job, "done", text=job["message"])
    except Exception as error:
        with STATE_LOCK:
            if job["status"] != "cancelled":
                job_update(job, status="failed", message=str(error)[:300])
                event(job, "error", text=job["message"])


def write_condition_bundle(directory):
    temporary = directory / "conditions.zip.tmp"
    with zipfile.ZipFile(temporary, "w", zipfile.ZIP_DEFLATED) as archive:
        for file in directory.iterdir():
            if file.name in {"request.json", "inference.json"}:
                fields = REQUEST_FIELDS if file.name == "request.json" else INFERENCE_FIELDS
                archive.writestr(file.name, json.dumps(project_fields(read_json(file), fields),
                                                       ensure_ascii=False, allow_nan=False))
            elif file.name in {"editor_source.png", "editor_reference.png", "editor_resize.png", "sweep.png",
                             "move_geometry_layers.npz",
                             "geometry_layers.npz", "model_output.png", "output.png"}:
                archive.write(file, file.name)
    temporary.replace(directory / "conditions.zip")


class ConditionsRequest(BaseModel):
    state: dict
    invoke_edit: bool = False


@app.post("/api/projects/{project_id}/conditions")
def conditions(project_id: str, body: ConditionsRequest):
    path = project_path(project_id)
    # Repeated clicks/tabs reattach before checking mutable inputs or worker health.
    with STATE_LOCK:
        previous = latest_project_job(project_id, "edit")
        if previous and previous["status"] in {"running", "queued"}:
            return public_job(previous)
    if read_json(path / "project.json")["depth_status"] != "ready":
        raise HTTPException(409, "Depth not ready")
    try:
        meta = read_json(path / "project.json")
        validate_state(body.state, meta["width"], meta["height"])
    except (ValueError, TypeError, KeyError) as error:
        raise HTTPException(422, str(error)) from error
    if body.invoke_edit and not os.environ.get("RULER_EDIT_TOKEN"):
        raise HTTPException(503, "No editing model is configured. You can still preview or export inputs.")
    if body.invoke_edit:
        if (health()["edit_service"] or {}).get("status") != "ready":
            raise HTTPException(503, "GPU 编辑服务暂不可用；请检查本地编辑进程。")
    with STATE_LOCK:
        previous = latest_project_job(project_id, "edit")
        if previous and previous["status"] in {"running", "queued"}:
            return public_job(previous)
        job = new_job(project_id, "edit" if body.invoke_edit else "conditions")
        job_update(job, input_roles=["source"] + (
            ["move", "resize"] if body.state.get("companion") else [body.state["kind"]]))
        if body.invoke_edit:
            meta_update(path, latest_edit_job_id=job["id"])
        EXECUTOR.submit(condition_worker, job, copy.deepcopy(body.state), body.invoke_edit)
        return public_job(job)


def public_job(job):
    result = {key: value for key, value in job.items() if key not in {"events", "project_id"}}
    if job["kind"] == "agent":
        result["agent_replies"], result["agent_messages"] = chat_history(
            job, RUNTIME / "jobs" / job["id"])
    if job["kind"] == "agent" and job["status"] == "needs_input":
        question = job.get("agent_question")
        import hashlib
        result["agent_question"] = question or "Please provide the missing information."
        result["agent_options"] = job.get("agent_options") or []
        result["question_id"] = hashlib.sha256(
            f"{job['id']}:{job.get('resume_count', 0)}:{result['agent_question']}".encode()).hexdigest()
    return public_edit(result) if job["kind"] in {"edit", "conditions"} else result


def get_job(job_id):
    if not SAFE_ID.fullmatch(job_id):
        raise HTTPException(404, "Job not found")
    with STATE_LOCK:
        if job_id not in JOBS:
            path = RUNTIME / "jobs" / job_id
            if not (path / "job.json").is_file():
                raise HTTPException(404, "Job not found")
            job = read_json(path / "job.json")
            job["events"] = [json.loads(line) for line in (path / "events.jsonl").read_text(encoding="utf-8").splitlines()] if (path / "events.jsonl").is_file() else []
            JOBS[job_id] = job
        return JOBS[job_id]


def latest_project_job(project_id, kind):
    path = project_path(project_id)
    field = f"latest_{kind}_job_id"
    with STATE_LOCK:
        job_id = read_json(path / "project.json").get(field)
        if job_id:
            with contextlib.suppress(HTTPException):
                job = get_job(job_id)
                if job["project_id"] == project_id and job["kind"] == kind:
                    return job
        return None


@app.get("/api/projects/{project_id}/jobs/latest")
def latest_job_info(project_id: str, kind: Literal["edit"] = "edit"):
    job = latest_project_job(project_id, kind)
    return public_job(job) if job else None


@app.get("/api/jobs/{job_id}")
def job_info(job_id: str):
    return public_job(get_job(job_id))


@app.get("/api/jobs/{job_id}/events")
async def job_events(job_id: str, request: Request):
    job = get_job(job_id)
    cursor = int(request.headers.get("Last-Event-ID", "-1"))

    async def generate():
        nonlocal cursor
        last_snapshot = None
        while True:
            if await request.is_disconnected():
                return
            with STATE_LOCK:
                rows = [row for row in job["events"] if row["id"] > cursor]
                status = job["status"]
                snapshot = public_job(job) if job["kind"] in {"edit", "conditions"} else None
            for row in rows:
                cursor = row["id"]
                if snapshot is not None:
                    row = public_edit(row)
                yield f"id: {cursor}\ndata: {json.dumps(row, ensure_ascii=False)}\n\n"
            if snapshot is not None and snapshot != last_snapshot:
                yield f"event: snapshot\ndata: {json.dumps(snapshot, ensure_ascii=False)}\n\n"
                last_snapshot = snapshot
            if status in {"completed", "failed", "cancelled", "needs_input", "budget_exhausted"}:
                yield f"event: closed\ndata: {json.dumps(public_job(job), ensure_ascii=False)}\n\n"
                return
            yield ": heartbeat\n\n"
            await asyncio.sleep(.5)
    return StreamingResponse(generate(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.post("/api/jobs/{job_id}/cancel")
def cancel_job(job_id: str):
    job = get_job(job_id)
    with STATE_LOCK:
        if job["status"] not in {"queued", "running", "needs_input"}:
            return public_job(job)
        job_update(job, status="cancelled", message="用户已停止")
        process = PROCESSES.get(job_id)
        if process and process.poll() is None:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGTERM)
    event(job, "status", text="用户已停止本次任务")
    return public_job(job)


@app.get("/api/jobs/{job_id}/assets/{asset_path:path}")
def job_asset(job_id: str, asset_path: str):
    get_job(job_id)
    directory = RUNTIME / "jobs" / job_id
    # Never expose task paths, provider credentials, conversations or workspace files.
    allowed = asset_path in {"editor_source.png", "editor_reference.png", "editor_resize.png", "conditions.zip", "output.png", "sweep.png"}
    allowed |= bool(re.fullmatch(r"agent/frames/[A-Za-z0-9_.-]+\.png", asset_path))
    path = directory / asset_path
    if not allowed or not path.is_file() or not path.resolve().is_relative_to(directory):
        raise HTTPException(404, "Asset not found")
    return FileResponse(path)


def relay_agent_event(job, row):
    kind, payload = row["event"], row["payload"]
    if kind == "agent_config":
        event(job, "status", text=f"Ruler-construction agent · {payload.get('model', '')}")
    elif kind == "request":
        event(job, "request", text=f"第 {payload['turn']} 轮 · 请求模型", turn=payload["turn"])
    elif kind == "response":
        choices = payload.get("response", {}).get("choices") or []
        message = choices[0].get("message", {}) if choices else {}
        text = text_content(message.get("content"))
        if text:
            event(job, "message", text=text, role="assistant", turn=payload.get("turn"))
        for call in message.get("tool_calls") or []:
            fn = call.get("function", {})
            if fn.get("name") == "report_progress":
                continue
            event(job, "tool_call", name=fn.get("name", ""), arguments=fn.get("arguments", "")[:18000])
    elif kind == "tool":
        if payload.get("name") == "report_progress" and payload.get("ok"):
            event(job, "message", text=payload["result"]["text"])
            return
        frame = payload.get("frame")
        url = f"/api/jobs/{job['id']}/assets/agent/{frame}" if frame and re.fullmatch(r"frames/[A-Za-z0-9_.-]+\.png", frame) else None
        frames = [
            {"url": f"/api/jobs/{job['id']}/assets/agent/{item['path']}",
             "kind": item.get("kind", "overview")}
            for item in payload.get("observations", [])
            if isinstance(item.get("path"), str)
            and re.fullmatch(r"frames/[A-Za-z0-9_.-]+\.png", item["path"])
        ]
        event(job, "tool_result", name=payload.get("name"), ok=payload.get("ok"), arguments=payload.get("arguments"),
              result=payload.get("result"), error=payload.get("error"),
              error_details=payload.get("error_details"), frame_url=url,
              frames=frames, visual_change=payload.get("visual_change"), revision=payload.get("revision"))
    elif kind == "finished":
        event(job, "status", text=payload.get("detail", ""), status=payload.get("status"))


def validate_agent_plan(path, plan, reference=None):
    if plan.get("control_contract") != CONTROL_CONTRACT or plan.get("sampling_policy") != LIFT_POLICY:
        raise ValueError("Agent control/depth contract differs from the workbench")
    pixels = plan["pixels"]
    if set(pixels) != {"R0", "R1", "A", "B", "P"}:
        raise ValueError("Agent must return exactly five public ruler controls")
    if reference and any(pixels[key] != reference[key] for key in ("R0", "R1")):
        raise ValueError("Agent changed the locked reference")
    if not isinstance(plan.get("reference_locked"), bool) or (reference and not plan["reference_locked"]):
        raise ValueError("Agent reference lock is missing or inconsistent")
    state = {"points": {key: {"pixel": pixel} for key, pixel in pixels.items()},
             "kind": plan["kind"], "ratio": plan["target_length_ratio_d"],
             "alpha": plan["anchor_fraction"]}
    if plan.get("M") is not None:
        state["points"]["M"] = {"pixel": plan["M"]}
    meta = read_json(path / "project.json")
    validate_state(state, meta["width"], meta["height"])
    result = geometry_result(path, state)
    if result["ruler"] is None:
        raise ValueError("Agent ruler cannot be rebuilt from source depth")
    if plan.get("companion"):
        other = plan["companion"]
        if set(other.get("pixels", {})) != set(pixels):
            raise ValueError("Companion must contain five public controls")
        other_state = {"points": {key: {"pixel": pixel} for key, pixel in other["pixels"].items()},
                       "kind": other["kind"], "ratio": other["target_length_ratio_d"],
                       "alpha": other["anchor_fraction"]}
        validate_state(other_state, meta["width"], meta["height"])
        second = geometry_result(path, other_state)["ruler"]
        if second is None:
            raise ValueError("Companion cannot be rebuilt from source depth")
        paired_rulers(geometry_for(path), {"kind": plan["kind"], "ruler": result["ruler"]},
                      {"kind": other["kind"], "ruler": second}, plan["coupling"])
    return result["ruler"]


def accept_agent_submission(job, data):
    path = project_path(job["project_id"])
    if (data.get("schema") != PLAN_SCHEMA or data.get("control_contract") != CONTROL_CONTRACT
            or data.get("frame") != geometry_for(path).frame
            or data.get("state", {}).get("status") != "submitted"):
        raise ValueError("Agent submission does not match the submitted source-frame contract")
    plans = data.get("editable_controls")
    if not isinstance(plans, dict) or not 1 <= len(plans) <= 32:
        raise ValueError("Agent submitted no plans or too many plans")
    for plan in plans.values():
        validate_agent_plan(path, plan, job.get("agent_reference"))
        prompt = plan.get("edit_prompt")
        if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 2000:
            raise ValueError("Agent editor instruction is missing or invalid")
        english = plan.get("edit_prompt_en")
        if not isinstance(english, str) or not english.strip() or len(english) > 4000:
            raise ValueError("Agent English editor instruction is missing")
        mode = job.get("agent_mode", "auto")
        actual = "move_resize" if plan.get("companion") else plan["kind"]
        if mode != "auto" and mode != actual:
            raise ValueError("Agent ignored the requested operation mode")
        preserved = job.get("agent_preserved_ruler")
        if preserved:
            candidates = [plan] + ([plan["companion"]] if plan.get("companion") else [])
            retained = next((item for item in candidates if item["kind"] == preserved["kind"]), None)
            if retained is None or any(retained[key] != preserved[key] for key in
                                       ("pixels", "target_length_ratio_d", "anchor_fraction")):
                raise ValueError("Agent changed the preserved user ruler")
    return plans


def agent_worker(job, task, config, resume=False):
    directory = RUNTIME / "jobs" / job["id"]
    started = None
    previous_seconds = job.get("agent_active_seconds", 0)
    try:
        if job["status"] == "cancelled":
            return
        if not resume:
            atomic_json(directory / "task.json", task)
        command = [PYTHON, str(SCRIPTS / "run_point_agent.py"),
                   "--output", str(directory / "agent"), "--max-turns", "24",
                   "--timeout", str(AGENT_TIMEOUT)]
        if resume:
            command.extend(["--resume", "--reply-file", str(directory / "reply.txt")])
        else:
            command.extend(["--task", str(directory / "task.json")])
        command.extend(["--system-prompt-file", str(ROOT / "prompts/agent-system.md")])
        with STATE_LOCK:
            if job["status"] == "cancelled":
                return
            job_update(job, status="running", message="Agent 正在工作")
        event(job, "status", text="Starting ruler-construction agent")
        trajectory = directory / "agent/trajectory.jsonl"
        offset = trajectory.stat().st_size if resume and trajectory.is_file() else 0
        with (directory / "agent.log").open("a", encoding="utf-8") as log:
            process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                                       env=config.environment())
            with STATE_LOCK:
                PROCESSES[job["id"]] = process
                if job["status"] == "cancelled":
                    with contextlib.suppress(ProcessLookupError):
                        os.killpg(process.pid, signal.SIGTERM)
            started = time.monotonic()
            pending = ""
            timed_out = False

            def relay():
                nonlocal offset, pending
                if trajectory.is_file():
                    with trajectory.open(encoding="utf-8") as stream:
                        stream.seek(offset)
                        pending += stream.read()
                        offset = stream.tell()
                    lines = pending.split("\n")
                    pending = lines.pop()
                    for line in lines:
                        if line:
                            relay_agent_event(job, json.loads(line))
            try:
                while process.poll() is None:
                    relay()
                    if job["status"] == "cancelled":
                        terminate_process(process)
                        break
                    if previous_seconds + time.monotonic()-started > AGENT_BUDGET:
                        terminate_process(process)
                        timed_out = True
                        break
                    time.sleep(.3)
                process.wait(timeout=20)
                relay()
            finally:
                terminate_process(process)
                PROCESSES.pop(job["id"], None)
        if job["status"] == "cancelled":
            return
        job_update(job, agent_active_seconds=previous_seconds + time.monotonic() - started)
        started = None
        if timed_out:
            job_update(job, status="budget_exhausted", message="Agent 达到 20 分钟总预算，未自动应用方案")
            event(job, "error", text=job["message"])
            return
        submission = directory / "agent/submission.json"
        if submission.is_file():
            data = read_json(submission)
            plans = accept_agent_submission(job, data)
            job_update(job, status="completed", editable_controls=plans,
                       message=data.get("summary", "Agent 已提交可微调计划"))
            event(job, "done", text=job["message"])
        else:
            state_file = directory / "agent/state.json"
            status = read_json(state_file).get("status") if state_file.is_file() else "api_or_runtime_error"
            status = status if status in {"needs_input", "budget_exhausted"} else "failed"
            if status == "needs_input":
                asked = read_json(state_file).get("question") or {}
                job_update(job, status=status, agent_question=asked.get("question"),
                           agent_options=asked.get("options", []),
                           message="Agent needs additional information")
                event(job, "status", text=job["message"], status=status)
            else:
                job_update(job, status=status, message=(
                    "Agent reasoning budget exhausted; no plan submitted" if status == "budget_exhausted"
                    else "Agent 未提交计划；请查看轨迹或补充需求"))
                event(job, "error", text=job["message"])
    except Exception as error:
        if job["status"] != "cancelled":
            job_update(job, status="failed", message=f"Agent 启动失败：{type(error).__name__}")
            event(job, "error", text=job["message"])
    finally:
        if started is not None:
            job_update(job, agent_active_seconds=previous_seconds + time.monotonic() - started)


# Localized task notes accompany the frozen agent instructions.
TASK_NOTES = {
    "zh": {
        "construct": ("为后续图像编辑自动构造可微调的五点目标尺。可选择 MOVE、RESIZE 或 MOVE+RESIZE，"
                      "用户选择的模式为 {mode}。auto 由你依据对象的编辑机制决定。"
                      "请同时为每条编辑提供源图中所选物体内部的定位点 M；M 只作二维定位，不取深。"),
        "preserve": ("\n保留 preserved_ruler 的全部五点、比例及分位，不可修改。"
                     "从这把尺推导缺少的另一把尺，提供共享参考尺、对应源图端点与一致性关系。"),
        "intent": "目标尺意图", "move_meaning": "移动方向与位移", "resize_meaning": "期望最终尺寸",
        "sketch": ("\n用户画的目标尺意图线仅表达二维语义、方向、投影长度，不含深度。"
                   "MOVE 意图线从起点指向终点，表达期望移动的方向与位移；RESIZE 表达期望最终尺寸。"
                   "必须在真实源图表面重新选 R0/R1/A/B/P，用五点工具构造并预览匹配意图的目标尺。"
                   "不要直接取意图线端点的背景深度作为目标尺，也不要将像素长度当作三维长度。"
                   "结合文字和对象说明辨别目标，预览后检查投影与意图线的方向和长度是否一致；"
                   "若受场景深度、方向约束或歧义影响而不能匹配，应说明或请求补充，不能假称精确实现。"),
    },
    "en": {
        "construct": ("Construct editable five-point target rulers for the image edit. "
                      "The selected mode is {mode}; in auto, choose MOVE, RESIZE, or both from the edit mechanism. "
                      "For each edit, place the 2D locator M inside the target in the source image. M does not sample depth."),
        "preserve": ("\nKeep all five points, the ratio, and the anchor fraction of preserved_ruler unchanged. "
                     "Derive the missing ruler from it, providing shared reference controls, source endpoints, and correspondence."),
        "intent": "Target ruler intent", "move_meaning": "direction and displacement", "resize_meaning": "desired final size",
        "sketch": ("\nIntent sketches encode only 2D semantics, direction and projected length, not depth. "
                   "MOVE points from start to end, describing the desired displacement; RESIZE describes final size. "
                   "Choose R0/R1/A/B/P on real source surfaces and preview a five-point ruler that fits the intent. "
                   "Do not sample background depth at sketch endpoints or treat a pixel length as a 3D length. "
                   "Identify targets using the text and object labels. Compare the preview direction and length to the sketch. "
                   "Explain or request clarification if depth, direction constraints, or ambiguity prevent a match."),
    },
}


class AgentRequest(BaseModel):
    instruction: str = Field(min_length=1, max_length=8000)
    lock_reference: bool = False
    state: dict
    mode: str = Field(default="auto", pattern="^(auto|move|resize|move_resize)$")
    preserve_current: bool = False
    locale: str = Field(default="en", pattern="^(en|zh)$")


@app.post("/api/projects/{project_id}/agent")
def agent_start(project_id: str, body: AgentRequest):
    config = AGENT_SETTINGS.snapshot()
    if not config.public()["configured"]:
        raise HTTPException(503, "Configure an API key and base URL in API settings")
    path = project_path(project_id)
    meta = read_json(path / "project.json")
    if meta["depth_status"] != "ready":
        raise HTTPException(409, "Depth not ready")
    if not body.instruction.strip():
        raise HTTPException(422, "请输入自动构尺要求")
    try:
        pixels = validate_state(body.state, meta["width"], meta["height"])
    except (ValueError, TypeError, KeyError) as error:
        raise HTTPException(422, str(error)) from error
    notes = TASK_NOTES["zh" if body.locale == "zh" else "en"]
    task = {"schema": "point_agent_task_v1", "task_id": "interactive_" + uuid.uuid4().hex,
            "interaction_profile": WORKBENCH_PROFILE,
            "image": str(path / "source.png"), "prediction": str(path / "prediction.npz"),
            "editing_mode": body.mode,
            "instruction": body.instruction.strip() + "\n\n" + notes["construct"].format(mode=body.mode)}
    if body.preserve_current:
        try:
            if body.state.get("companion"):
                raise ValueError("请先切为需要保留的单尺，再补全")
            if geometry_result(path, body.state)["ruler"] is None:
                raise ValueError("保留当前尺前需完成有效的五点控制")
            if body.mode in ("move", "resize") and body.mode != body.state["kind"]:
                raise ValueError("所选模式与需要保留的单尺冲突")
            task["preserved_ruler"] = {
                "kind": body.state["kind"], "pixels": {k: pixels[k] for k in ("R0", "R1", "A", "B", "P")},
                "target_length_ratio_d": body.state["ratio"], "anchor_fraction": body.state["alpha"],
            }
            task["reference"] = {key: pixels[key] for key in ("R0", "R1")}
            task["instruction"] += notes["preserve"]
        except (ValueError, KeyError) as error:
            raise HTTPException(422, str(error)) from error
    if body.lock_reference or body.state.get("reference_locked"):
        if not all(pixels.get(key) for key in ("R0", "R1")):
            raise HTTPException(422, "锁定参考尺前需放置 R0 和 R1")
        task["reference"] = {key: pixels[key] for key in ("R0", "R1")}
    sketches = []
    for key, segment in body.state.get("segments", {}).items():
        if segment:
            sketches.append({"label": key, "pixels": [pixels[segment["start"]], pixels[segment["end"]]]})
    for key, sketch in body.state.get("intent_segments", {}).items():
        if sketch:
            meaning = notes["move_meaning"] if sketch["kind"] == "move" else notes["resize_meaning"]
            sketches.append({"label": f"{notes['intent']} {key} / {sketch['kind'].upper()} / {meaning}"
                             + (f" / {sketch['label'].strip()}" if sketch["label"].strip() else ""),
                             "pixels": sketch["pixels"], "role": "target_ruler_intent", "id": key})
    if any(body.state.get("intent_segments", {}).values()):
        task["instruction"] += notes["sketch"]
    if sketches:
        task["sketches"] = sketches
    with STATE_LOCK:
        previous = latest_project_job(project_id, "agent")
        if previous and previous["status"] in {"running", "queued", "needs_input"}:
            return public_job(previous)
        if sum(job["kind"] == "agent" and job["status"] in {"running", "queued"}
               for job in JOBS.values()) >= 2:
            raise HTTPException(429, "Agent 任务已满，请等待当前任务完成")
        job = new_job(project_id, "agent")
        job_update(job, agent_instruction=body.instruction.strip(), agent_model=config.model,
                   agent_reference=task.get("reference"), agent_profile=WORKBENCH_PROFILE,
                   agent_mode=body.mode, agent_locale=body.locale,
                   agent_preserved_ruler=task.get("preserved_ruler"))
        meta_update(path, latest_agent_job_id=job["id"])
        EXECUTOR.submit(agent_worker, job, task, config)
    return public_job(job)


class AgentResumeRequest(BaseModel):
    reply: str = Field(min_length=1, max_length=8000)
    question_id: str = Field(min_length=1, max_length=64)


@app.post("/api/projects/{project_id}/agent/{job_id}/resume")
def agent_resume(project_id: str, job_id: str, body: AgentResumeRequest):
    path = project_path(project_id)
    config = AGENT_SETTINGS.snapshot()
    if not config.public()["configured"]:
        raise HTTPException(503, "Configure an API key and base URL in API settings")
    if not body.reply.strip():
        raise HTTPException(422, "Reply cannot be blank")
    with STATE_LOCK:
        job = get_job(job_id)
        if job["kind"] != "agent" or job["project_id"] != project_id:
            raise HTTPException(409, "Task belongs to another project")
        if (job["status"] != "needs_input"
                or read_json(path / "project.json").get("latest_agent_job_id") != job_id
                or public_job(job)["question_id"] != body.question_id
                or job_id in PROCESSES):
            raise HTTPException(409, "Task or question is no longer awaiting this reply")
        if sum(item["kind"] == "agent" and item["status"] in {"running", "queued"}
               for item in JOBS.values()) >= 2:
            raise HTTPException(429, "Agent capacity reached")
        directory = RUNTIME / "jobs" / job_id
        output = directory / "agent"
        try:
            from point_agent.agent import restored_messages
            restored_messages(output)
            state = read_json(output / "state.json")
            if state["status"] != "needs_input" or (output / "submission.json").exists():
                raise ValueError("Run is not awaiting input")
            rows = [json.loads(line) for line in (output / "trajectory.jsonl").read_text().splitlines()]
            used = sum(row["event"] == "request" for row in rows)
            active = job["agent_active_seconds"]
        except (ValueError, KeyError, OSError):
            raise HTTPException(409, "Saved conversation or observations cannot be restored") from None
        if used >= 24 or active >= AGENT_BUDGET:
            job_update(job, status="budget_exhausted", message="Agent reasoning budget exhausted")
            raise HTTPException(409, "Agent reasoning budget exhausted")
        replies, _ = chat_history(job, directory)
        replies.append({"text": body.reply.strip(), "event_id": len(job["events"])})
        (directory / "reply.txt").write_text(body.reply.strip(), encoding="utf-8")
        job_update(job, status="queued", resume_count=job.get("resume_count", 0) + 1,
                   agent_active_seconds=active, agent_model=config.model,
                   agent_replies=replies,
                   agent_question=None, agent_options=None, message="Continuing with your reply")
        event(job, "message", text=body.reply.strip(), role="user")
        try:
            EXECUTOR.submit(agent_worker, job, None, config, True)
        except RuntimeError:
            job_update(job, status="failed", message="Agent executor unavailable")
            raise HTTPException(503, "Agent executor unavailable") from None
        return public_job(job)


class AgentApplyRequest(BaseModel):
    edit_id: str = Field(min_length=1, max_length=80)
    expected_revision: int = Field(ge=0)
    edit_prompt: str | None = Field(default=None, min_length=1, max_length=2000)


@app.post("/api/projects/{project_id}/agent/{job_id}/apply")
def agent_apply(project_id: str, job_id: str, body: AgentApplyRequest):
    path = project_path(project_id)
    job = get_job(job_id)
    if job["kind"] != "agent" or job["project_id"] != project_id:
        raise HTTPException(409, "Agent 方案与当前项目不匹配")
    if job["status"] != "completed":
        raise HTTPException(409, "只有已审核提交的 Agent 方案可以应用")
    plan = job.get("editable_controls", {}).get(body.edit_id)
    if plan is None:
        raise HTTPException(404, "Agent 方案不存在")
    try:
        submission = read_json(RUNTIME / "jobs" / job_id / "agent/submission.json")
        plans = accept_agent_submission(job, submission)
        plan = plans[body.edit_id]
        with STATE_LOCK:
            doc = annotation_doc(project_id)
            if doc["revision"] != body.expected_revision:
                raise HTTPException(409, "控制已被其他窗口修改，请同步后再应用")
            before = doc["data"]
            reference = resolve_points(before)
            if before.get("reference_locked") and any(
                reference.get(key) != plan["pixels"][key] for key in ("R0", "R1")
            ):
                raise HTTPException(409, "当前参考尺已锁定且与方案不同，请解锁或重新构尺")
            state = copy.deepcopy(before)
            # Preserve auxiliary bindings at their old source positions before replacing roles.
            for key, point in state.setdefault("points", {}).items():
                if key not in ROLES and point and point.get("bind"):
                    state["points"][key] = {"pixel": reference[key]}
            for key in ("R0", "R1", "A", "B", "P"):
                state["points"][key] = {"pixel": plan["pixels"][key]}
            if plan["pixels"]["P"] == plan["pixels"]["A"]:
                state["points"]["P"]["bind"] = "A"
            state["points"]["M"] = {"pixel": plan["M"]} if plan.get("M") is not None else None
            edit_prompt = body.edit_prompt if body.edit_prompt is not None else (
                plan.get("edit_prompt_en") or plan.get("edit_prompt", job["agent_instruction"]))
            if not edit_prompt.strip():
                raise ValueError("Editor prompt cannot be blank")
            state.update(kind=plan["kind"], ratio=plan["target_length_ratio_d"], alpha=plan["anchor_fraction"],
                         prompt=edit_prompt.strip(),
                         reference_locked=bool(plan["reference_locked"] or before.get("reference_locked")))
            state.update(companion=plan.get("companion"), coupling=plan.get("coupling"))
            meta = read_json(path / "project.json")
            validate_state(state, meta["width"], meta["height"])
            changes = [{"path": [key], "value": state[key]}
                       for key in ("kind", "ratio", "alpha", "prompt", "reference_locked",
                                   "companion", "coupling")
                       if before.get(key) != state[key]]
            changes.extend({"path": ["points", key], "value": value}
                           for key, value in state["points"].items()
                           if before.get("points", {}).get(key) != value)
            doc = annotation_doc(project_id, changes)
        return {"data": doc["data"], "revision": doc["revision"]}
    except (ValueError, TypeError, KeyError) as error:
        raise HTTPException(422, "Agent 方案无法通过源图五点复核") from error


@app.on_event("startup")
def recover():
    (RUNTIME / "projects").mkdir(parents=True, exist_ok=True)
    (RUNTIME / "jobs").mkdir(parents=True, exist_ok=True)
    for path in (RUNTIME / "projects").glob("*/project.json"):
        meta = read_json(path)
        if meta["depth_status"] in {"running", "queued"}:
            meta_update(path.parent, depth_status="failed", depth_message="服务曾重启，请重新估计深度")
    for path in (RUNTIME / "jobs").glob("*/job.json"):
        job = read_json(path)
        if job["status"] in {"running", "queued"}:
            job.update(status="failed", message="服务曾重启，任务已中断")
            atomic_json(path, job)


if WEBSITE.is_dir():
    app.mount("/", StaticFiles(directory=WEBSITE, html=True), name="workbench")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=os.environ.get("RULER_BIND", "127.0.0.1"), port=int(os.environ.get("RULER_PORT", "5541")))
