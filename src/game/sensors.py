"""Sensores de distancia: rayos desde el coche hasta los bordes de la pista."""
import numpy as np


def ray_angles(n_rays=7, fov=np.pi):
    """Ángulos relativos al coche, repartidos uniformemente en [-fov/2, fov/2]."""
    return np.linspace(-fov / 2, fov / 2, n_rays)


def cast_rays(pos, angle, rel_angles, wall_a, wall_b, max_range, wall_e=None):
    """Distancia al primer borde en cada dirección (máx. `max_range`).

    Intersección rayo-segmento vectorizada: para cada rayo d y segmento A→B se
    resuelve pos + t·d = A + u·(B−A) con t ≥ 0 y 0 ≤ u ≤ 1.
    `wall_e` = B − A se puede pasar precalculado.
    """
    ang = angle + rel_angles
    dx, dy = np.cos(ang)[:, None], np.sin(ang)[:, None]        # (R, 1)
    e = wall_b - wall_a if wall_e is None else wall_e          # (S, 2)
    ex, ey = e[:, 0], e[:, 1]
    wx, wy = wall_a[:, 0] - pos[0], wall_a[:, 1] - pos[1]      # (S,)

    denom = dx * ey - dy * ex                                  # (R, S)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (wx * ey - wy * ex) / denom
        u = (wx * dy - wy * dx) / denom
    hit = (np.abs(denom) > 1e-12) & (t >= 0) & (u >= 0) & (u <= 1)
    t = np.where(hit, t, np.inf)
    return np.minimum(t.min(axis=1), max_range)
