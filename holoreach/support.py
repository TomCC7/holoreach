"""Nominal three-wheel support geometry (not an instantaneous contact hull)."""
import numpy as np


def support_triangle(model, data):
    """CCW wheel-center XY in base axes, inward unit normals, incenter, radius."""
    base = model.body('base_link').id
    wheels = [model.geom(f'tire_{i}').id for i in (1, 3, 2)]
    vertices = ((data.geom_xpos[wheels] - data.xpos[base]) @ data.xmat[base].reshape(3, 3))[:, :2]
    edges = np.roll(vertices, -1, axis=0) - vertices
    lengths = np.linalg.norm(edges, axis=-1)
    twice_area = np.linalg.det(edges[:2])
    if twice_area <= 0 or np.any(lengths <= 0):
        raise ValueError('Expected a nondegenerate CCW wheel triangle')
    normals = np.stack((-edges[:, 1], edges[:, 0]), -1) / lengths[:, None]
    center = np.average(vertices, axis=0, weights=np.roll(lengths, 2))
    return vertices, normals, center, twice_area / lengths.sum()


def signed_margin(xy, vertices, normals):
    """Minimum inward perpendicular distance to the three edge lines, in metres."""
    return ((np.asarray(xy)[..., None, :] - vertices) * normals).sum(-1).min(-1)


def centering_rate(xy, center, weight, scale):
    """Smooth nonpositive quadratic; works with Torch, NumPy and JAX arrays."""
    dx = (xy[..., 0] - center[0]) / scale
    dy = (xy[..., 1] - center[1]) / scale
    return -weight * (dx * dx + dy * dy)


def mjx_com_in_base(data, base):
    """Base-frame subtree CoM from MJX position-stage data; JAX-traceable."""
    return (data.subtree_com[base] - data.xpos[base]) @ data.xmat[base].reshape(3, 3)
