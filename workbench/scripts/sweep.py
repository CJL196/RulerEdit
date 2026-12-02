"""Source-only swept-surface rasterization."""
import cv2
import numpy as np
from numba import njit

NEAR = 0.05
PALETTE = cv2.applyColorMap(np.arange(256, dtype=np.uint8)[:, None], cv2.COLORMAP_TURBO)[:, 0]

def depth_points(depth: np.ndarray, k: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    yy, xx = np.indices(depth.shape, dtype=np.float64)
    z = depth.astype(np.float64)
    x = (xx - k[0, 2]) * z / k[0, 0]
    y = (yy - k[1, 2]) * z / k[1, 1]
    points = np.stack([x, y, z], axis=-1)
    valid = np.isfinite(points).all(axis=2) & (z > 0.05) & (z < 40.0)
    return points, valid


def project(points: np.ndarray, k: np.ndarray) -> np.ndarray:
    shape = points.shape[:-1]
    flat = points.reshape(-1, 3)
    result = np.full((len(flat), 2), np.nan, dtype=np.float64)
    valid = np.isfinite(flat).all(axis=1) & (flat[:, 2] >= NEAR)
    result[valid, 0] = k[0, 0] * flat[valid, 0] / flat[valid, 2] + k[0, 2]
    result[valid, 1] = k[1, 1] * flat[valid, 1] / flat[valid, 2] + k[1, 2]
    return result.reshape(*shape, 2)


def depth_colors(values: np.ndarray, limits: tuple[float, float]) -> np.ndarray:
    low, high = limits
    indices = np.rint(np.clip((values - low) / max(high - low, 1e-8), 0, 1) * 255).astype(np.uint8)
    return PALETTE[indices]


def source_support(points, valid, ruler):
    distance = np.abs((points - ruler["midpoint"]) @ ruler["q"])
    return valid & (distance < ruler["length"] / 2)


def ruler_segments(points, ruler):
    distance = (points - ruler["midpoint"]) @ ruler["q"]
    centers = points - distance[:, None] * ruler["q"]
    return np.stack((centers - ruler["length"] / 2 * ruler["q"],
                     centers + ruler["length"] / 2 * ruler["q"]), axis=1)


def clip_near(endpoints):
    clipped = endpoints.copy()
    parameters = np.broadcast_to([0.0, 1.0], endpoints.shape[:2]).copy()
    visible = np.max(endpoints[..., 2], axis=1) >= NEAR
    for side in (0, 1):
        other = 1 - side
        crossing = visible & (endpoints[:, side, 2] < NEAR)
        fraction = ((NEAR - endpoints[crossing, side, 2])
                    / (endpoints[crossing, other, 2] - endpoints[crossing, side, 2]))
        clipped[crossing, side] = (
            endpoints[crossing, side]
            + fraction[:, None] * (endpoints[crossing, other] - endpoints[crossing, side])
        )
        clipped[crossing, side, 2] = NEAR
        parameters[crossing, side] = fraction if side == 0 else 1 - fraction
    return clipped[visible], parameters[visible], visible


@njit(cache=True)
def screen_interval(ax, ay, dx, dy, height, width):
    start, end = 0.0, 1.0
    for coordinate, delta, maximum in ((ax, dx, width - 0.5), (ay, dy, height - 0.5)):
        if abs(delta) < 1e-12:
            if coordinate < -0.5 or coordinate > maximum:
                return 1.0, 0.0
        else:
            low = (-0.5 - coordinate) / delta
            high = (maximum - coordinate) / delta
            start = max(start, min(low, high))
            end = min(end, max(low, high))
    return start, end


@njit(cache=True)
def raster_rulers(uv, endpoint_z, parameters, height, width):
    """Single-pixel DDA strokes; reciprocal Z and discrete endpoint opacity."""
    depth = np.full((height, width), np.inf, dtype=np.float64)
    opacity = np.zeros((height, width), dtype=np.float64)
    hits = np.zeros((height, width), dtype=np.int32)
    for index in range(len(uv)):
        ax, ay = uv[index, 0]
        bx, by = uv[index, 1]
        za, zb = endpoint_z[index]
        if not np.isfinite(ax + ay + bx + by) or min(za, zb) <= 0:
            continue
        dx, dy = bx - ax, by - ay
        start, end = screen_interval(ax, ay, dx, dy, height, width)
        if end < start:
            continue
        steps = max(1, int(np.ceil(max(abs(dx), abs(dy)) * (end - start))))
        last_x, last_y = -1, -1
        norm = dx * dx + dy * dy
        endpoint_ax, endpoint_ay = int(np.floor(ax + 0.5)), int(np.floor(ay + 0.5))
        endpoint_bx, endpoint_by = int(np.floor(bx + 0.5)), int(np.floor(by + 0.5))
        for step in range(steps + 1):
            sample = start + (end - start) * step / steps
            x = int(np.floor(ax + sample * dx + 0.5))
            y = int(np.floor(ay + sample * dy + 0.5))
            if x < 0 or x >= width or y < 0 or y >= height:
                continue
            if x == last_x and y == last_y:
                continue
            last_x, last_y = x, y
            fraction = (min(1.0, max(0.0, ((x - ax) * dx + (y - ay) * dy) / norm))
                        if norm > 1e-12 else 0.5)
            inverse_z = (1 - fraction) / za + fraction / zb
            z = 1.0 / inverse_z
            endpoint = (
                (parameters[index, 0] == 0.0 and x == endpoint_ax and y == endpoint_ay)
                or (parameters[index, 1] == 1.0 and x == endpoint_bx and y == endpoint_by)
            )
            alpha = 0.95 if endpoint else 0.5
            hits[y, x] += 1
            if z < depth[y, x] or (z == depth[y, x] and alpha > opacity[y, x]):
                depth[y, x], opacity[y, x] = z, alpha
    return depth, opacity, hits


def color_overlay(depth, opacity, limits):
    occupied = np.isfinite(depth)
    overlay = np.zeros((*depth.shape, 4), dtype=np.uint8)
    overlay[occupied, :3] = depth_colors(depth[occupied], limits)
    overlay[occupied, 3] = np.rint(opacity[occupied] * 255).astype(np.uint8)
    return overlay


def opacity_layers(overlay, opacity):
    endpoint = opacity == 0.95
    body = (opacity > 0) & ~endpoint
    body_layer, endpoint_layer = np.zeros_like(overlay), np.zeros_like(overlay)
    body_layer[body, :3] = overlay[body, :3]
    body_layer[body, 3] = 255
    endpoint_layer[endpoint] = overlay[endpoint]
    return body_layer, endpoint_layer


def render_selection(points, support, ruler, k, shape):
    endpoints = ruler_segments(points[support], ruler)
    clipped, parameters, _ = clip_near(endpoints)
    depth, opacity, hits = raster_rulers(
        project(clipped, k), clipped[..., 2], parameters, *shape)
    if not np.isfinite(depth).any():
        raise RuntimeError("No rendered rulers")
    return depth, opacity, hits
