"""Genera las pistas (configs/tracks/*.json) a partir del catálogo de elementos.

Las pistas se definen en src/game/track_design.py como listas de elementos con
nombre (recta, curva amplia, horquilla, chicane...). Se guardan puntos de
control cada ~8 m, que track.py suaviza con Catmull-Rom.

Uso: python scripts/make_tracks.py
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.game.track_design import TRACKS, WIDTH, centerline  # noqa: E402

OUT = ROOT / "configs" / "tracks"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for old in OUT.glob("*.json"):
        if old.stem not in TRACKS:
            old.unlink()
    for name, elements in TRACKS.items():
        pts = centerline(elements)
        data = {"name": name, "width": WIDTH, "control_points": np.round(pts, 3).tolist()}
        with open(OUT / f"{name}.json", "w", encoding="utf-8") as f:
            json.dump(data, f, indent=1)
        print(f"{name}: {len(pts)} puntos de control")


if __name__ == "__main__":
    main()
