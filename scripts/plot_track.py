"""Dibuja las pistas: tipo de elemento de cada tramo y trayectoria del controlador hecho a mano.

Guarda en experiments/plots/ (PNG y PDF):
  - pistas_elementos: cada tramo coloreado según su elemento del catálogo.
  - pistas_controlador_mano: trayectoria y resultado del controlador hecho a mano.
Uso: python scripts/plot_track.py
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.game import ALL_TRACKS, TEST_TRACKS, TRAIN_TRACKS, VAL_TRACKS, load_track, simulate  # noqa: E402
from src.game.controllers import make_rule_controller  # noqa: E402
from src.game.track_design import TRACKS, close, primitives  # noqa: E402

OUT = ROOT / "experiments" / "plots"
SURFACE, ASPHALT, BORDER, INK, MUTED = "#fcfcfb", "#ecebe8", "#52514e", "#0b0b0b", "#52514e"
TRAJ = "#2a78d6"
ELEMENT_COLORS = {  # orden fijo; las rectas en gris
    "amplia": "#2a78d6", "media": "#1baf7a", "doble": "#7a5af8", "chicane": "#eda100",
    "cerrada90": "#e87ba4", "horquilla": "#eb6834", "decreciente": "#008300", "creciente": "#8f4a00",
    "recta": "#b9b8b3",
}
SET_NAME = {**{n: "entrenamiento" for n in TRAIN_TRACKS}, **{n: "validación" for n in VAL_TRACKS},
            **{n: "test" for n in TEST_TRACKS}}


def element_spans(name):
    """(tipo, s_inicio, s_fin) de cada elemento, en fracción de vuelta."""
    lengths = []
    for kind, p in close(TRACKS[name]):
        L = 0.0
        for prim in primitives((kind, p)):
            L += prim[1] if prim[0] == "S" else prim[1] * np.radians(abs(prim[2]))
        lengths.append((kind, L))
    total = sum(L for _, L in lengths)
    spans, s = [], 0.0
    for kind, L in lengths:
        spans.append((kind, s / total, (s + L) / total))
        s += L
    return spans


def draw_base(ax, track):
    ax.set_facecolor(SURFACE)
    ax.fill(*track.outer.T, color=ASPHALT, lw=0)
    ax.fill(*track.inner.T, color=SURFACE, lw=0)
    for b in (track.left, track.right):
        ax.plot(*np.vstack([b, b[:1]]).T, color=BORDER, lw=0.8)
    p, t = track.start_pos, track.tangent[0]
    n = np.array([-t[1], t[0]]) * track.width / 2
    ax.plot(*np.array([p - n, p + n]).T, color=INK, lw=2)
    ax.annotate("", xy=p + 25 * t, xytext=p, arrowprops=dict(arrowstyle="->", color=INK, lw=1.5))
    ax.set_aspect("equal")
    ax.axis("off")


def draw_track(ax, track, trajectory=None, label=None):
    """Pista con una trayectoria encima (la usan train_fixed.py y train_nas.py)."""
    draw_base(ax, track)
    if trajectory is not None:
        ax.plot(*trajectory.T, color=TRAJ, lw=1.6)
    if label:
        ax.set_title(label, color=INK, fontsize=10)


def title(track):
    sentido = "horario" if track.clockwise else "antihorario"
    return f"{track.name} ({SET_NAME[track.name]})\nL = {track.length:.0f} m, sentido {sentido}"


def plot_elements(tracks):
    fig, axes = plt.subplots(2, 4, figsize=(18, 10), facecolor=SURFACE)
    for ax, tr in zip(axes.flat, tracks):
        draw_base(ax, tr)
        frac = tr.s / tr.length
        pts = np.vstack([tr.center, tr.center[:1]])
        segs = np.stack([pts[:-1], pts[1:]], axis=1)
        colors = np.empty(len(segs), dtype=object)
        for kind, a, b in element_spans(tr.name):
            colors[(frac >= a) & (frac < b + 1e-9)] = ELEMENT_COLORS[kind]
        colors[colors == None] = ELEMENT_COLORS["recta"]  # noqa: E711
        ax.add_collection(LineCollection(segs, colors=list(colors), linewidths=3.5, capstyle="butt"))
        ax.set_title(title(tr), color=INK, fontsize=10)
    handles = [Line2D([], [], color=c, lw=4, label=k) for k, c in ELEMENT_COLORS.items()]
    fig.legend(handles=handles, loc="lower center", ncol=9, frameon=False, fontsize=10)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"pistas_elementos.{ext}", dpi=150, facecolor=SURFACE)
    plt.close(fig)


def plot_controller(tracks):
    ctrl = make_rule_controller()
    fig, axes = plt.subplots(2, 4, figsize=(18, 10), facecolor=SURFACE)
    for ax, tr in zip(axes.flat, tracks):
        fit, info = simulate(ctrl, tr, record=True)
        estado = "termina" if info["finished"] else ("choca" if info["crashed"] else "se para")
        draw_base(ax, tr)
        ax.plot(*info["trajectory"].T, color=TRAJ, lw=1.6)
        if not info["finished"]:
            ax.plot(*info["trajectory"][-1], "X", color="#eb6834", ms=12, mec="white")
        ax.set_title(f"{title(tr)}\ncontrol a mano: {fit:.3f}, {estado} ({info['progress']:.0%})",
                     color=INK, fontsize=10)
        print(f"{tr.name:17s} {SET_NAME[tr.name]:14s} L {tr.length:4.0f} m  "
              f"{'horario' if tr.clockwise else 'antihorario':11s}  mano: {fit:.3f} ({estado}, {info['progress']:.0%})")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"pistas_controlador_mano.{ext}", dpi=150, facecolor=SURFACE)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    tracks = [load_track(n) for n in ALL_TRACKS]
    plot_elements(tracks)
    plot_controller(tracks)
    print(f"Guardado en {OUT}")


if __name__ == "__main__":
    main()
