"""Genera las pistas (configs/tracks/*.json) a partir de rectas y arcos.

Cada pista se describe como una "tortuga": rectas (longitud) y arcos (radio,
ángulo; positivo = izquierda, negativo = derecha). Las dos últimas rectas se
calculan automáticamente para cerrar el circuito. Se guardan puntos de control
cada ~8 m, que track.py suaviza con Catmull-Rom.

Uso: python scripts/make_tracks.py
"""
import json
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parents[1] / "configs" / "tracks"
STEP = 8.0  # separación aproximada entre puntos de control (m)


def turtle(pieces):
    """Recorre la lista de piezas desde (0,0) mirando a +x. Devuelve puntos, posición y rumbo finales."""
    pos, h = np.zeros(2), 0.0
    pts = [pos.copy()]
    for kind, *args in pieces:
        if kind == "S":
            (length,) = args
            n = max(int(round(length / STEP)), 1)
            for _ in range(n):
                pos = pos + length / n * np.array([np.cos(h), np.sin(h)])
                pts.append(pos.copy())
        else:  # "A": arco
            r, deg = args
            ang = np.radians(deg)
            n = max(int(round(abs(ang) * r / STEP)), int(abs(deg) // 20), 2)
            side = np.sign(ang)
            center = pos + side * r * np.array([-np.sin(h), np.cos(h)])
            for k in range(1, n + 1):
                hk = h + ang * k / n
                pts.append(center - side * r * np.array([-np.sin(hk), np.cos(hk)]))
            pos, h = pts[-1].copy(), h + ang
    return np.array(pts), pos, h


def close_loop(pieces, closing):
    """Añade dos rectas de cierre (a y b) con la longitud necesaria para cerrar.

    `closing` = (mid, tail): piezas entre la recta a y la b, y piezas tras la b.
    Pista completa = pieces + [recta a] + mid + [recta b] + tail.
    """
    if closing is None:  # la pista ya cierra por sí sola
        pts, pos, h = turtle(pieces)
        assert np.linalg.norm(pos) < 1e-6
        return pts[:-1]
    mid, tail = closing
    # La posición final es lineal en a y b: p_end(0,0) + a·da + b·db = 0.
    _, _, ha = turtle(pieces)
    _, _, hb = turtle(pieces + mid)
    _, p_end, _ = turtle(pieces + mid + tail)
    da = np.array([np.cos(ha), np.sin(ha)])
    db = np.array([np.cos(hb), np.sin(hb)])
    a, b = np.linalg.solve(np.column_stack([da, db]), -p_end)
    assert a > 0 and b > 0, f"no cierra con rectas positivas: a={a:.1f}, b={b:.1f}"
    full = pieces + [("S", a)] + mid + [("S", b)] + tail
    pts, pos, h = turtle(full)
    h_err = np.degrees(h) % 360
    assert np.linalg.norm(pos) < 1e-6 and min(h_err, 360 - h_err) < 1e-6
    # Quita puntos repetidos (rectas de cierre de longitud ~0).
    keep = np.r_[True, np.linalg.norm(np.diff(pts, axis=0), axis=1) > 0.5]
    return pts[keep][:-1]  # el último punto coincide con el primero


TRACKS = {
    # Rectas largas + curvas amplias (solo a izquierdas): control de velocidad básico.
    "train_ovalo": dict(width=14, pieces=[
        ("S", 120), ("A", 40, 180), ("S", 120), ("A", 40, 180),
    ], closing=None),

    # Curvas suaves a ambos lados: dos chicanes en S y curvas de 90°.
    "train_chicanes": dict(width=12, pieces=[
        ("S", 30), ("A", 25, 40), ("A", 25, -80), ("A", 25, 40), ("S", 30),
        ("A", 30, 90), ("S", 40),
        ("A", 25, -40), ("A", 25, 80), ("A", 25, -40), ("S", 20),
        ("A", 30, 90),
    ], closing=([("A", 30, 90)], [("A", 30, 90)])),

    # Horquillas cerradas a ambos lados que obligan a frenar.
    "train_horquillas": dict(width=12, pieces=[
        ("S", 140), ("A", 14, 180), ("S", 90), ("A", 14, -180), ("S", 90),
        ("A", 14, 180),
    ], closing=([("A", 42, 90)], [("A", 42, 90)])),

    # Test: todo junto, más estrecha y con una casuística nueva (curva de radio
    # decreciente). Recta, curva amplia, chicane, horquillas a ambos lados,
    # chicane rápida, 90° cerrada tras zona rápida, "ese" lenta y curva final
    # de radio decreciente.
    "test_circuito": dict(width=10, pieces=[
        ("S", 110), ("A", 35, 90), ("S", 30),
        ("A", 18, -45), ("A", 18, 90), ("A", 18, -45), ("S", 30),
        ("A", 11, 180), ("S", 40), ("A", 11, -180), ("S", 50),
        ("A", 30, 60), ("S", 20), ("A", 15, 30),
        ("S", 20), ("A", 16, -40), ("A", 16, 80), ("A", 16, -40),  # chicane rápida
    ], closing=(
        [("A", 12, 90), ("S", 25), ("A", 15, -50), ("A", 15, 50)],  # 90° cerrada + "ese"
        [("A", 25, 35), ("A", 25, -35), ("S", 10),                   # doble curva rápida
         ("A", 40, 45), ("A", 18, 45)],                              # radio decreciente
    )),

}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for name, spec in TRACKS.items():
        pts = close_loop(spec["pieces"], spec["closing"])
        data = {"name": name, "width": spec["width"],
                "control_points": np.round(pts, 3).tolist()}
        with open(OUT / f"{name}.json", "w", encoding="utf-8") as f:
            json.dump(data, f, indent=1)
        print(f"{name}: {len(pts)} puntos de control")


if __name__ == "__main__":
    main()
