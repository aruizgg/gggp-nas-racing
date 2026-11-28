"""Dibuja las pistas y la trayectoria del controlador hecho a mano.

Guarda las figuras en experiments/plots/ (PNG y PDF).
Uso: python scripts/plot_track.py
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.game import TEST_TRACK, TRAIN_TRACKS, load_track, simulate  # noqa: E402
from src.game.controllers import make_rule_controller  # noqa: E402

OUT = ROOT / "experiments" / "plots"
SURFACE, ASPHALT, BORDER, INK = "#fcfcfb", "#d9d8d4", "#52514e", "#0b0b0b"
TRAJ = "#2a78d6"


def draw_track(ax, track, traj=None, title=None):
    ax.set_facecolor(SURFACE)
    ax.fill(*track.right.T, color=ASPHALT, lw=0)   # exterior
    ax.fill(*track.left.T, color=SURFACE, lw=0)    # interior
    for b in (track.left, track.right):
        ax.plot(*np.vstack([b, b[:1]]).T, color=BORDER, lw=1)
    # Salida y sentido de la marcha.
    p, t = track.start_pos, track.tangent[0]
    n = np.array([-t[1], t[0]]) * track.width / 2
    ax.plot(*np.array([p - n, p + n]).T, color=INK, lw=2)
    ax.annotate("", xy=p + 12 * t, xytext=p, arrowprops=dict(arrowstyle="->", color=INK, lw=1.5))
    if traj is not None:
        ax.plot(*traj.T, color=TRAJ, lw=2)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title or track.name, color=INK, fontsize=11)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    names = TRAIN_TRACKS + [TEST_TRACK]
    tracks = [load_track(n) for n in names]
    ctrl = make_rule_controller()

    fig, axes = plt.subplots(2, 2, figsize=(12, 10), facecolor=SURFACE)
    for ax, tr in zip(axes.flat, tracks):
        fit, info = simulate(ctrl, tr, record=True)
        estado = "termina" if info["finished"] else ("choca" if info["crashed"] else "se para")
        title = (f"{tr.name}  (L = {tr.length:.0f} m, ancho = {tr.width:.0f} m)\n"
                 f"control a mano: fitness = {fit:.3f}, progreso = {info['progress']:.0%}, "
                 f"{estado} en {info['steps']} pasos")
        draw_track(ax, tr, info["trajectory"], title)
        print(title.replace("\n", " | "))
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"pistas_controlador_mano.{ext}", dpi=150, facecolor=SURFACE)
    print(f"Guardado en {OUT}")


if __name__ == "__main__":
    main()
