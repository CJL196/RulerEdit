"""Predict source-frame depth and pixel-space intrinsics without target inputs."""
import argparse
import os
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from point_agent.geometry import digest


def predict(image, device, max_edge):
    import torch
    from moge.model.v3 import MoGeModel

    width, height = image.size
    factor = min(1., max_edge / max(width, height))
    rgb = cv2.resize(np.array(image), (round(width * factor), round(height * factor)),
                     interpolation=cv2.INTER_AREA)
    torch.manual_seed(0)
    with torch.inference_mode():
        model = MoGeModel.from_pretrained(os.getenv(
            "RULER_MOGE_MODEL", "Ruicheng/moge-3-vitg")).to(device).eval()
        tensor = torch.from_numpy(rgb.astype(np.float32) / 255).permute(2, 0, 1).to(device)
        result = model.infer(tensor, resolution_level=9, refine_steps=3,
                             force_projection=True, apply_mask=False, use_fp16=False)
        depth = result["depth"].float().cpu().numpy()
        mask = result["mask"].cpu().numpy().astype(bool)
        ph, pw = depth.shape
        depth = cv2.resize(depth, (width, height), interpolation=cv2.INTER_LINEAR)
        mask = cv2.resize(mask.astype(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST)
        depth = np.where(mask, depth, np.nan)
        k = result["intrinsics"].float().cpu().numpy().astype(float)
        k[0] *= width
        k[1] *= height
        k[0, 2] -= .5
        k[1, 2] -= .5
    return depth, k, (pw, ph)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--backend", choices=("moge3",), default="moge3")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--process-res", default=1536, type=int)
    args = parser.parse_args()
    checksum = digest(args.image)
    with Image.open(args.image) as image:
        depth, k, input_size = predict(image.convert("RGB"), args.device, args.process_res)
    if digest(args.image) != checksum:
        raise ValueError("Source image changed during depth prediction")
    temporary = args.output.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, depth=depth, intrinsics=k, rgb_sha256=np.asarray(checksum),
                        depth_input_size=input_size, process_res=args.process_res)
    temporary.replace(args.output)


if __name__ == "__main__":
    main()
