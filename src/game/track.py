"""Pista 2D: línea central cerrada + ancho.

La línea central se define con unos pocos puntos de control (JSON) que se
suavizan con un spline de Catmull-Rom cerrado y se remuestrean a distancia
constante. Los bordes son la línea central desplazada ±ancho/2 por la normal.
"""
import json
from pathlib import Path

import numpy as np

TRACKS_DIR = Path(__file__).resolve().parents[2] / "configs" / "tracks"


def catmull_rom_closed(ctrl, samples_per_seg=30):
    """Spline de Catmull-Rom cerrado que pasa por todos los puntos de control."""
    ctrl = np.asarray(ctrl, dtype=float)
    n = len(ctrl)
    t = np.linspace(0, 1, samples_per_seg, endpoint=False)[:, None]
    pts = []
    for i in range(n):
        p0, p1, p2, p3 = ctrl[i - 1], ctrl[i], ctrl[(i + 1) % n], ctrl[(i + 2) % n]
        pts.append(0.5 * ((2 * p1) + (-p0 + p2) * t
                          + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t ** 2
                          + (-p0 + 3 * p1 - 3 * p2 + p3) * t ** 3))
    return np.vstack(pts)


def resample_closed(pts, spacing):
    """Remuestrea una polilínea cerrada a puntos equiespaciados."""
    closed = np.vstack([pts, pts[:1]])
    seg = np.linalg.norm(np.diff(closed, axis=0), axis=1)
    s = np.concatenate([[0], np.cumsum(seg)])
    n = max(int(s[-1] / spacing), 3)
    s_new = np.linspace(0, s[-1], n, endpoint=False)
    return np.column_stack([np.interp(s_new, s, closed[:, 0]),
                            np.interp(s_new, s, closed[:, 1])])


class Track:
    def __init__(self, name, control_points, width, spacing=1.0):
        self.name = name
        self.width = float(width)
        c = resample_closed(catmull_rom_closed(control_points), spacing)
        # Se respeta el sentido de la vuelta en el que se definió la pista (horario o
        # antihorario): así hay circuitos que giran más a derechas y otros a izquierdas.
        area = 0.5 * np.sum(c[:, 0] * np.roll(c[:, 1], -1) - np.roll(c[:, 0], -1) * c[:, 1])
        self.clockwise = bool(area < 0)
        self.center = c
        self.n = len(c)

        nxt = np.roll(c, -1, axis=0)
        seg = nxt - c
        self.seg_len = np.linalg.norm(seg, axis=1)
        self.length = float(self.seg_len.sum())
        self.s = np.concatenate([[0], np.cumsum(self.seg_len)[:-1]])  # longitud de arco de cada punto

        tang = np.roll(c, -1, axis=0) - np.roll(c, 1, axis=0)
        self.tangent = tang / np.linalg.norm(tang, axis=1, keepdims=True)
        normal = np.column_stack([-self.tangent[:, 1], self.tangent[:, 0]])
        self.left = c + normal * self.width / 2
        self.right = c - normal * self.width / 2
        # Borde interior y exterior del circuito (solo para dibujar).
        self.inner, self.outer = (self.right, self.left) if self.clockwise else (self.left, self.right)

        # Segmentos de borde (A -> B) para el raycasting.
        self.wall_a = np.vstack([self.left, self.right])
        self.wall_b = np.vstack([np.roll(self.left, -1, axis=0), np.roll(self.right, -1, axis=0)])
        self.wall_e = self.wall_b - self.wall_a

        self.start_pos = c[0].copy()
        self.start_angle = float(np.arctan2(self.tangent[0, 1], self.tangent[0, 0]))

    def locate(self, pos, hint=None, window=10):
        """Proyecta `pos` sobre la línea central.

        Devuelve (índice del segmento, longitud de arco, distancia lateral).
        Con `hint` solo busca en una ventana alrededor del índice anterior, que
        es más rápido y evita saltar a otro tramo cercano de la pista.
        """
        if hint is None:
            idx = np.arange(self.n)
        else:
            idx = np.arange(hint - window, hint + window + 1) % self.n
        a = self.center[idx]
        b = self.center[(idx + 1) % self.n]
        ab = b - a
        t = np.clip(np.einsum("ij,ij->i", pos - a, ab) / self.seg_len[idx] ** 2, 0, 1)
        proj = a + ab * t[:, None]
        d = np.linalg.norm(pos - proj, axis=1)
        k = int(np.argmin(d))
        i = int(idx[k])
        return i, float(self.s[i] + t[k] * self.seg_len[i]), float(d[k])


def load_track(name):
    """Carga una pista desde configs/tracks/<name>.json."""
    with open(TRACKS_DIR / f"{name}.json", encoding="utf-8") as f:
        cfg = json.load(f)
    return Track(cfg["name"], cfg["control_points"], cfg["width"])
