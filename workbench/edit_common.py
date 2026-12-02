"""Pinned editing contract and reversible model-canvas transforms."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

from PIL import Image

PROFILE = "qwen2511_ruleredit"
MODEL_SIZE = (768, 512)
CHECKPOINT_SHA256 = os.getenv("RULER_LORA_SHA256") or (
    None if os.getenv("RULER_LORA_MODEL") else
    "739c85f52a73b857734b02290476732acf88f3616027e9138bb3176c15a7cd05")
MODEL_ROOT = os.getenv("RULER_EDIT_MODEL", "Qwen/Qwen-Image-Edit-2511")
CHECKPOINT = os.getenv("RULER_LORA_MODEL", "HF_USER/RulerEdit")
PHYSICAL_GPU = int(os.getenv("RULER_EDIT_GPU", "0"))
GPU_UUID = os.getenv("RULER_EDIT_GPU_UUID")
EDIT_URL = os.getenv("RULER_EDIT_URL", "http://127.0.0.1:5542")
ROLE_IDS = {"target": 0, "source": 1, "move": 2, "resize": 3}
ROLE_VERSION = "qwen-fixed-role-rope-v1"


def validate_roles(roles):
    if roles not in (["source", "move"], ["source", "resize"], ["source", "move", "resize"]):
        raise ValueError("Expected source+MOVE, source+RESIZE, or source+MOVE+RESIZE roles")
    return roles


def condition_files(roles):
    validate_roles(roles)
    return ["editor_source.png", "editor_reference.png"] + (
        ["editor_resize.png"] if len(roles) == 3 else [])


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canvas_transform(size):
    width, height = size
    if width < 1 or height < 1:
        raise ValueError("Invalid source dimensions")
    scale = min(MODEL_SIZE[0] / width, MODEL_SIZE[1] / height)
    resized = (max(1, round(width * scale)), max(1, round(height * scale)))
    left, top = (MODEL_SIZE[0] - resized[0]) // 2, (MODEL_SIZE[1] - resized[1]) // 2
    sx, sy = resized[0] / width, resized[1] / height
    return {
        "policy": "shared_letterbox_black_pixel_centers_v1",
        "source_size": list(size), "model_size": list(MODEL_SIZE),
        "content_box": [left, top, left + resized[0], top + resized[1]],
        "pixel_center_affine": [[sx, 0, left + (sx - 1) / 2],
                                [0, sy, top + (sy - 1) / 2]],
    }


def to_canvas(image, transform):
    if list(image.size) != transform["source_size"]:
        raise ValueError("Condition images must share source dimensions")
    left, top, right, bottom = transform["content_box"]
    result = Image.new("RGB", MODEL_SIZE, (0, 0, 0))
    rgb = image.convert("RGB")
    if rgb.size != (right-left, bottom-top):
        rgb = rgb.resize((right-left, bottom-top), Image.Resampling.LANCZOS)
    result.paste(rgb, (left, top))
    return result


def from_canvas(image, transform):
    if image.size != MODEL_SIZE:
        raise ValueError("Model returned unexpected dimensions")
    result = image.crop(tuple(transform["content_box"]))
    size = tuple(transform["source_size"])
    return result if result.size == size else result.resize(size, Image.Resampling.LANCZOS)


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    temporary.replace(path)
