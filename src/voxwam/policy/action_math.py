"""Unified 20D dual-arm/single-arm command geometry & OSC decoding (NumPy-only)."""
from __future__ import annotations

import numpy as np

IDENTITY6 = np.array([1.0, 0.0, 0.0, 0.0, 1.0, 0.0], dtype=np.float64)


def rotation_to_6d(rotation: np.ndarray) -> np.ndarray:
    r = np.asarray(rotation)
    return np.concatenate((r[..., :, 0], r[..., :, 1]), axis=-1)


def rotation_from_6d(value: np.ndarray) -> np.ndarray:
    v = np.asarray(value, dtype=np.float64)
    x, y = v[..., :3], v[..., 3:]
    nx = np.linalg.norm(x, axis=-1, keepdims=True)
    x = np.where(nx > 1e-6, x / np.maximum(nx, 1e-6), np.array([1.0, 0.0, 0.0]))
    y = y - (x * y).sum(-1, keepdims=True) * x
    ny = np.linalg.norm(y, axis=-1, keepdims=True)
    fallback = np.where(np.abs(x[..., :1]) < 0.9, np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]))
    fallback = fallback - (fallback * x).sum(-1, keepdims=True) * x
    fallback = fallback / np.maximum(np.linalg.norm(fallback, axis=-1, keepdims=True), 1e-6)
    y = np.where(ny > 1e-6, y / np.maximum(ny, 1e-6), fallback)
    return np.stack((x, y, np.cross(x, y)), axis=-1)


def matrix_to_axis_angle(rotation: np.ndarray) -> np.ndarray:
    rots = np.asarray(rotation, dtype=np.float64)
    values = []
    for r in rots.reshape(-1, 3, 3):
        angle = np.arccos(np.clip((np.trace(r) - 1.0) / 2.0, -1.0, 1.0))
        skew = np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]])
        if angle < 1e-7:
            val = skew / 2.0
        elif np.pi - angle < 1e-5:
            _, vecs = np.linalg.eigh((r + r.T) / 2.0)
            axis = vecs[:, -1]
            if np.dot(axis, skew) < 0:
                axis = -axis
            val = axis * angle
        else:
            val = skew * (angle / (2.0 * np.sin(angle)))
        values.append(val)
    return np.asarray(values, dtype=np.float64).reshape(*rots.shape[:-2], 3)


def relative_command(position, rotation, openness, anchor_position, anchor_rotation) -> np.ndarray:
    p, r, a = np.asarray(position), np.asarray(rotation), np.asarray(anchor_rotation)
    rel = np.swapaxes(a, -1, -2) @ r
    return np.concatenate((10.0 * (p - np.asarray(anchor_position)), rotation_to_6d(rel) - IDENTITY6, np.asarray(openness)[..., None]), -1).astype(np.float32)


def decode_command(command10: np.ndarray, anchor_position: np.ndarray, anchor_rotation: np.ndarray):
    val = np.asarray(command10)
    pos = np.asarray(anchor_position) + val[..., :3] / 10.0
    rot = np.asarray(anchor_rotation) @ rotation_from_6d(val[..., 3:9] + IDENTITY6)
    openness = np.clip(val[..., 9], 0.0, 1.0)
    return pos, rot, openness


def absolute_osc_commands(
    actions20: np.ndarray,
    anchor_position: np.ndarray,
    anchor_rotation: np.ndarray,
    T_world_from_robot: np.ndarray,
) -> np.ndarray:
    """Decode right-arm 10D slice of unified 20D chunk into 7D LIBERO absolute OSC commands."""
    actions = np.asarray(actions20)
    pos, rot, openness = decode_command(actions[..., 10:20], anchor_position, anchor_rotation)
    T = np.asarray(T_world_from_robot)
    world_pos = np.einsum("ij,...j->...i", T[:3, :3], pos) + T[:3, 3]
    world_rot = T[:3, :3] @ rot
    grip = np.where(openness >= 0.5, -1.0, 1.0)
    return np.concatenate((world_pos, matrix_to_axis_angle(world_rot), grip[..., None]), axis=-1).astype(np.float64)
