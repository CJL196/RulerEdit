"""Source-only shifted-scene splatting."""
import numpy as np

def project_camera(points: np.ndarray, intrinsics: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    flat = points.reshape(-1, 3)
    z = flat[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        u = intrinsics[0, 0] * flat[:, 0] / z + intrinsics[0, 2]
        v = intrinsics[1, 1] * flat[:, 1] / z + intrinsics[1, 2]
    return u, v, z


def forward_splat(
    source: np.ndarray,
    points_camera: np.ndarray,
    valid_points: np.ndarray,
    delta_camera: np.ndarray,
    intrinsics: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Translate every visible RGB point and z-buffer it into the same camera."""
    height, width = source.shape[:2]
    u, v, z = project_camera(points_camera + delta_camera.reshape(1, 1, 3), intrinsics)
    valid = (
        valid_points.reshape(-1)
        & np.isfinite(u)
        & np.isfinite(v)
        & np.isfinite(z)
        & (z > 0.05)
        & (z < 40.0)
    )
    source_indices = np.flatnonzero(valid)
    u, v, z = u[valid], v[valid], z[valid]

    x0 = np.floor(u).astype(np.int32)
    y0 = np.floor(v).astype(np.int32)
    xs = np.concatenate((x0, x0 + 1, x0, x0 + 1))
    ys = np.concatenate((y0, y0, y0 + 1, y0 + 1))
    zs = np.tile(z, 4)
    source_indices = np.tile(source_indices, 4)
    inside = (xs >= 0) & (xs < width) & (ys >= 0) & (ys < height)
    xs, ys, zs, source_indices = xs[inside], ys[inside], zs[inside], source_indices[inside]

    destination = ys.astype(np.int64) * width + xs
    if not destination.size:
        return np.zeros_like(source), np.zeros((height, width), dtype=bool)
    order = np.lexsort((zs, destination))
    destination = destination[order]
    source_indices = source_indices[order]
    first = np.r_[True, destination[1:] != destination[:-1]]
    destination = destination[first]
    source_indices = source_indices[first]

    output = np.zeros_like(source)
    coverage = np.zeros(height * width, dtype=bool)
    output.reshape(-1, 3)[destination] = source.reshape(-1, 3)[source_indices]
    coverage[destination] = True
    return output, coverage.reshape(height, width)
