"""Predicted-camera geometry; no renderer truth or target-image dependencies."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
from PIL import Image


LIFT_POLICY = "center_sample_r2_advisory_v2"


class GeometryError(ValueError):
    def __init__(self, code, message, **details):
        super().__init__(message)
        self.details = {"code": code, **details}


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def finite(value, shape=None):
    result = np.asarray(value, dtype=np.float64)
    if (shape is not None and result.shape != shape) or not np.isfinite(result).all():
        raise ValueError(f"Expected finite array of shape {shape}")
    return result


def unit(value):
    value = finite(value, (3,))
    length = float(np.linalg.norm(value))
    if length < 1e-8:
        raise ValueError("Degenerate direction")
    return value / length


def warning(code, message, **details):
    return {"code": code, "message": message, "severity": "warning", **details}


def depth_diagnostics(depth, pixel, radius=2):
    """Describe a local patch without rejecting or snapping an edge selection."""
    u, v = finite(pixel, (2,))
    height, width = depth.shape
    if not (0 <= u < width and 0 <= v < height):
        raise ValueError("Pixel outside source image")
    # Choose the closest actual pixel; report the index, preserving the requested ray.
    ui, vi = min(width-1, int(np.floor(u+.5))), min(height-1, int(np.floor(v+.5)))
    x0, x1 = max(0, ui-radius), min(width, ui+radius+1)
    y0, y1 = max(0, vi-radius), min(height, vi+radius+1)
    patch = depth[y0:y1, x0:x1].astype(float)
    valid = np.isfinite(patch) & (patch > 1e-8)
    values = patch[valid]
    center = float(depth[vi, ui])
    center_valid = bool(np.isfinite(center) and center > 1e-8)
    warnings = []
    clipped = patch.shape != (2*radius+1, 2*radius+1)
    if clipped:
        warnings.append(warning("neighborhood_clipped", "Neighborhood intersects image boundary; available samples are reported."))
    invalid_count = int(patch.size-valid.sum())
    if invalid_count:
        warnings.append(warning("invalid_neighbors", "Some neighborhood samples have no positive finite depth.",
                                invalid_count=invalid_count))
    if not center_valid:
        warnings.append(warning("center_depth_missing", "Pixel selection is retained, but its center has no depth. No neighbor is substituted."))
    median = float(np.median(values)) if len(values) else None
    mad = float(np.median(np.abs(values-median))) if len(values) else None
    relative_mad = mad/median if median else None
    inlier_count = int((np.abs(values-median) <= max(3.5*mad, median*.015, 1e-5)).sum()) if len(values) else 0
    quantiles = dict(zip(("min", "p10", "median", "p90", "max"),
                        map(float, np.quantile(values, [0, .1, .5, .9, 1])))) if len(values) else {}
    center_delta = abs(center-median)/median if center_valid and median else None
    if center_delta is not None and center_delta > .04:
        warnings.append(warning("center_differs_from_median",
                                "Chosen center differs from neighborhood median; this may be an intended edge.",
                                relative_difference=center_delta))
    if relative_mad is not None and relative_mad > .04:
        warnings.append(warning("depth_dispersion", "Neighborhood has substantial depth dispersion.", relative_mad=relative_mad))
    # A planar surface has affine inverse depth; residuals are diagnostic only.
    yy, xx = np.indices(patch.shape)
    design = np.column_stack((xx[valid], yy[valid], np.ones(len(values))))
    residual = None
    if len(values) >= 3 and np.linalg.matrix_rank(design) == 3:
        inv = 1/values
        fit = design @ np.linalg.lstsq(design, inv, rcond=None)[0]
        residual = float(np.max(np.abs(inv-fit))/np.median(inv))
        if residual > .04:
            warnings.append(warning("inverse_depth_nonplanarity",
                                    "Inverse-depth patch is nonplanar; possible edge, curvature or prediction error.",
                                    relative_residual=residual))
    elif len(values):
        warnings.append(warning("insufficient_plane_support", "Not enough independent valid samples for local plane statistics."))

    jumps = []
    for axis in (0, 1):
        if patch.shape[axis] < 2:
            continue
        first, second = (patch[:-1], patch[1:]) if axis == 0 else (patch[:, :-1], patch[:, 1:])
        pair_valid = (valid[:-1] & valid[1:]) if axis == 0 else (valid[:, :-1] & valid[:, 1:])
        for row, col in zip(*np.nonzero(pair_valid)):
            a, b = float(first[row, col]), float(second[row, col])
            jumps.append({"from": [int(x0+col), int(y0+row)],
                          "to": [int(x0+col+(axis == 1)), int(y0+row+(axis == 0))],
                          "depth_from": a, "depth_to": b,
                          "absolute_jump": abs(b-a), "relative_jump": abs(b-a)/max(min(a, b), 1e-8)})
    jumps.sort(key=lambda item: item["relative_jump"], reverse=True)
    if jumps and jumps[0]["relative_jump"] > .04:
        warnings.append(warning("adjacent_depth_jump", "Adjacent source pixels have a depth discontinuity.",
                                maximum_relative_jump=jumps[0]["relative_jump"]))
    groups = []
    if len(values):
        sorted_values = np.sort(values)
        cuts = np.flatnonzero(np.diff(sorted_values) > .04*median)+1
        for group in np.split(sorted_values, cuts):
            groups.append({"count": len(group), "min": float(group[0]), "max": float(group[-1]),
                           "median": float(np.median(group)),
                           "contains_center": bool(center_valid and group[0] <= center <= group[-1])})
        if len(groups) > 1:
            warnings.append(warning("possible_depth_layers",
                                    "Sorted depths contain separated groups; these are not instance labels.",
                                    group_count=len(groups)))
    patch_json = [[float(z) if ok else None for z, ok in zip(row, row_valid)]
                  for row, row_valid in zip(patch, valid)]
    return {
        "policy": LIFT_POLICY, "depth": center if center_valid else None, "depth_source": "center_sample",
        "sample_pixel": [ui, vi], "requested_pixel": [float(u), float(v)],
        "depth_available": center_valid, "quality_is_advisory": True, "warnings": warnings,
        "sample_count": int(valid.sum()), "patch_sample_count": int(patch.size),
        "invalid_count": invalid_count, "valid_fraction": float(valid.mean()), "neighborhood_clipped": clipped,
        "inlier_count": inlier_count, "relative_mad": relative_mad,
        "inverse_plane_residual": residual, "center_to_median_relative": center_delta,
        "quantiles": quantiles, "mad": mad, "std": float(np.std(values)) if len(values) else None,
        "patch_origin": [x0, y0], "patch_bounds": [x0, y0, x1, y1], "radius": radius,
        "patch_depth": patch_json, "horizontal_profile": patch_json[vi-y0],
        "vertical_profile": [row[ui-x0] for row in patch_json],
        "largest_neighbor_jumps": jumps[:8], "depth_groups": groups,
    }


class Geometry:
    def __init__(self, image: Path, prediction: Path, depth_input_size=None):
        self.image_path = image
        self.image = Image.open(image).convert("RGB")
        self.width, self.height = self.image.size
        self.image_hash = digest(image)
        self.prediction_hash = digest(prediction)
        with np.load(prediction, allow_pickle=False) as data:
            if "rgb_sha256" not in data or str(data["rgb_sha256"].item()) != self.image_hash:
                raise ValueError("Depth cache must contain matching source rgb_sha256")
            self.depth = np.asarray(data["depth"], dtype=float)
            self.k = finite(data["intrinsics"], (3, 3))
            stored_size = data["depth_input_size"].tolist() if "depth_input_size" in data else None
        if self.depth.shape != (self.height, self.width):
            raise ValueError("Depth and intrinsics must be in the original RGB pixel frame; no implicit resize")
        if (self.k[0, 0] <= 0 or self.k[1, 1] <= 0 or
                not np.allclose(self.k[2], [0, 0, 1]) or
                abs(self.k[0, 1]) > 1e-8 or abs(self.k[1, 0]) > 1e-8):
            raise ValueError("Expected positive-focal, zero-skew OpenCV intrinsics")
        if depth_input_size is not None and stored_size is not None:
            if not np.allclose(depth_input_size, stored_size):
                raise ValueError("Task and cache depth_input_size disagree")
        if depth_input_size is None and stored_size is None:
            raise ValueError("Declare depth_input_size [width,height] of actual depth model input")
        self.input_size = finite(
            depth_input_size if depth_input_size is not None else stored_size, (2,))
        if (self.input_size <= 0).any():
            raise ValueError("Invalid depth_input_size")
        self.frame = {
            "schema": "predicted_camera_v1", "source_sha256": self.image_hash,
            "prediction_sha256": self.prediction_hash,
            "image_size": list(self.image.size), "depth_input_size": self.input_size.tolist(),
            "intrinsics": self.k.tolist(), "lift_policy": LIFT_POLICY,
            "units": "prediction_units_not_assumed_meters",
        }

    def pixel(self, xy):
        xy = finite(xy, (2,))
        if not (0 <= xy[0] < self.width and 0 <= xy[1] < self.height):
            raise ValueError("Pixel outside source image")
        return xy

    def lift(self, xy):
        xy = self.pixel(xy)
        quality = depth_diagnostics(self.depth, xy)
        xyz = None
        if quality["depth_available"]:
            z = quality["depth"]
            xyz = [float((xy[0]-self.k[0, 2])*z/self.k[0, 0]),
                   float((xy[1]-self.k[1, 2])*z/self.k[1, 1]), z]
        return {"pixel": xy.tolist(), "xyz": xyz, "quality": quality}

    def span(self, a, b):
        return float(np.linalg.norm(
            (self.pixel(b) - self.pixel(a)) * self.input_size / [self.width, self.height]))

    def segment_quality(self, a, b):
        length = float(np.linalg.norm(self.pixel(b)-self.pixel(a)))
        count = min(257, max(2, int(length/4)+1))
        samples = [self.lift(p) for p in np.linspace(a, b, count)]
        available = [p for p in samples if p["xyz"] is not None]
        relative, warnings = None, []
        if len(available) >= 2:
            xyz = np.asarray([p["xyz"] for p in available])
            baseline = float(np.linalg.norm(xyz[-1]-xyz[0]))
            if baseline > 1e-8:
                direction = (xyz[-1]-xyz[0])/baseline
                offsets = xyz-xyz[0]
                relative = float(np.linalg.norm(offsets-(offsets @ direction)[:, None]*direction, axis=1).max()/baseline)
                if relative > .04:
                    warnings.append(warning("segment_noncollinearity",
                        "Depth samples are not a straight 3-D support line; may cross an edge or curved surface.",
                        relative_line_residual=relative))
        if len(available) != len(samples):
            warnings.append(warning("segment_missing_depth", "Some intermediate samples have no center depth. Endpoints may still construct a ruler."))
        return {"sample_count": len(samples), "valid_sample_count": len(available),
                "relative_line_residual": relative, "quality_is_advisory": True, "warnings": warnings,
                "profile": [{"pixel": p["pixel"], "depth": p["quality"]["depth"],
                             "warnings": [w["code"] for w in p["quality"]["warnings"]]} for p in samples],
                "semantic_surface_check": "agent_and_human_review_required"}

    def project(self, xyz):
        xyz = finite(xyz)
        if xyz.shape[-1] != 3 or (xyz[..., 2] <= 1e-8).any():
            raise ValueError("Target points must have positive camera depth")
        return (xyz @ self.k.T)[..., :2] / xyz[..., 2, None]

    def ruler(self, controls, ratio, alpha, kind):
        if kind not in ("move", "resize"):
            raise ValueError("kind must be move or resize")
        ratio, alpha = float(ratio), float(alpha)
        if not np.isfinite([ratio, alpha]).all() or ratio <= 0 or not 0 <= alpha <= 1:
            raise ValueError("Require positive ratio and anchor_fraction in [0,1]")
        if kind == "move" and alpha != 0:
            raise ValueError("MOVE P must be the start (anchor_fraction=0)")
        lifted = {key: self.lift(controls[key]) for key in ("R0", "R1", "A", "B", "P")}
        missing = [key for key, value in lifted.items() if value["xyz"] is None]
        if missing:
            raise GeometryError("control_depth_unavailable", "Cannot compute 3-D ruler from missing center depth.",
                                missing_controls=missing, point_diagnostics=lifted)
        warnings = [dict(item, control=key) for key, value in lifted.items() for item in value["quality"]["warnings"]]
        if self.span(controls["R0"], controls["R1"]) < 64:
            warnings.append(warning("short_reference", "Reference span is below the 64px preference; accepted.",
                                    span_px=self.span(controls["R0"], controls["R1"])))
        if self.span(controls["A"], controls["B"]) < 8:
            warnings.append(warning("very_short_axis", "Direction baseline is below 8px; noise may dominate direction."))
        qualities = {label: self.segment_quality(controls[a], controls[b])
                     for label, a, b in (("reference", "R0", "R1"), ("direction", "A", "B"))}
        xyz = {key: np.asarray(value["xyz"]) for key, value in lifted.items()}
        d = float(np.linalg.norm(xyz["R1"] - xyz["R0"]))
        if d < 1e-8:
            raise GeometryError("degenerate_reference", "Reference depth points have zero usable baseline.",
                                point_diagnostics=lifted)
        if float(np.linalg.norm(xyz["B"]-xyz["A"])) < 1e-8:
            raise GeometryError("degenerate_axis", "A/B cannot define a nonzero 3-D direction.",
                                point_diagnostics=lifted)
        q = unit(xyz["B"] - xyz["A"])
        length = ratio * d
        endpoints = np.asarray([xyz["P"] - alpha*length*q, xyz["P"] + (1-alpha)*length*q])
        try:
            pixels = self.project(endpoints)
        except ValueError as error:
            raise GeometryError("target_projection_undefined", str(error),
                                point_diagnostics=lifted, target_endpoints=endpoints.tolist()) from error
        warnings.extend(dict(w, segment=label) for label, quality in qualities.items() for w in quality["warnings"])
        if ((pixels < 0) | (pixels >= [self.width, self.height])).any():
            warnings.append(warning("target_outside_image", "Target ruler extends outside image"))
        if self.span(controls["A"], controls["B"]) < (58 if kind == "move" else 32):
            warnings.append(warning("short_axis", "Direction baseline is below the preferred span for this operation"))
        return {
            "controls": controls, "anchor_fraction": alpha, "target_length_ratio_d": ratio,
            "reference_length": d, "length": length, "direction": q.tolist(),
            "endpoints": endpoints.tolist(), "midpoint": endpoints.mean(axis=0).tolist(),
            "target_pixels": pixels.tolist(), "lifted": lifted,
            "segment_quality": qualities, "warnings": warnings,
            "sampling_policy": LIFT_POLICY, "quality_is_advisory": True,
        }
