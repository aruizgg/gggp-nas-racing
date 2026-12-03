"""Diseño de las pistas a partir de un catálogo de elementos con nombre.

Cada pista es una lista de elementos (recta, curva amplia, horquilla, chicane...)
que se traducen a rectas y arcos y se recorren como una "tortuga" desde (0, 0)
mirando a +x. Dos rectas tienen longitud None: se calculan para cerrar el
circuito. Lado: +1 = izquierda, −1 = derecha; ángulos en grados.

El catálogo fija los rangos de cada elemento. La regla de coherencia (ver
docs/DECISIONES.md y tests/test_tracks.py) exige que todo lo que aparece en
validación y test aparezca antes en entrenamiento.
"""
import numpy as np

WIDTH = 11.0  # mismo ancho para todas las pistas (m)
STEP = 8.0    # separación aproximada entre puntos de control (m)
IZQ, DCHA = 1, -1

# Rangos del catálogo: (mín, máx) de cada parámetro.
CATALOG = {
    "recta": {"longitud": (20, 130)},
    "amplia": {"radio": (35, 45), "angulo": (45, 120)},
    "media": {"radio": (18, 25), "angulo": (60, 90)},
    "cerrada90": {"radio": (12, 12), "angulo": (90, 90)},
    "horquilla": {"radio": (10, 14), "angulo": (180, 180)},
    "chicane": {"radio": (15, 20)},
    "decreciente": {},
    "creciente": {},
    "doble": {"radio": (25, 35)},
}


def recta(longitud=None):
    return ("recta", {"longitud": longitud})


def amplia(radio, angulo, lado):
    return ("amplia", {"radio": radio, "angulo": angulo, "lado": lado})


def media(radio, angulo, lado):
    return ("media", {"radio": radio, "angulo": angulo, "lado": lado})


def cerrada90(lado):
    return ("cerrada90", {"radio": 12, "angulo": 90, "lado": lado})


def horquilla(radio, lado):
    return ("horquilla", {"radio": radio, "angulo": 180, "lado": lado})


def chicane(radio, lado):
    """Tres arcos: ±40°, ∓80°, ±40° (lado = sentido del primero). No cambia el rumbo."""
    return ("chicane", {"radio": radio, "lado": lado})


def decreciente(lado):
    """Tres arcos de 45° con radio 40 → 25 → 15."""
    return ("decreciente", {"lado": lado})


def creciente(lado):
    """Tres arcos de 45° con radio 15 → 25 → 40."""
    return ("creciente", {"lado": lado})


def doble(radio, lado):
    """Dos arcos: ±35°, ∓35° (lado = sentido del primero). No cambia el rumbo."""
    return ("doble", {"radio": radio, "lado": lado})


def primitives(element):
    """Rectas ("S", longitud) y arcos ("A", radio, ángulo con signo) de un elemento."""
    kind, p = element
    s = p.get("lado", 1)
    if kind == "recta":
        return [("S", p["longitud"])]
    if kind in ("amplia", "media", "cerrada90", "horquilla"):
        return [("A", p["radio"], s * p["angulo"])]
    if kind == "chicane":
        return [("A", p["radio"], s * 40), ("A", p["radio"], -s * 80), ("A", p["radio"], s * 40)]
    if kind == "decreciente":
        return [("A", r, s * 45) for r in (40, 25, 15)]
    if kind == "creciente":
        return [("A", r, s * 45) for r in (15, 25, 40)]
    if kind == "doble":
        return [("A", p["radio"], s * 35), ("A", p["radio"], -s * 35)]
    raise ValueError(kind)


def turtle(pieces):
    """Puntos, posición y rumbo finales al recorrer las primitivas."""
    pos, h = np.zeros(2), 0.0
    pts = [pos.copy()]
    for kind, *args in pieces:
        if kind == "S":
            (length,) = args
            n = max(int(round(length / STEP)), 1)
            for _ in range(n):
                pos = pos + length / n * np.array([np.cos(h), np.sin(h)])
                pts.append(pos.copy())
        else:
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


def close(elements):
    """Calcula las dos rectas de longitud None para que el circuito cierre.

    La posición final es lineal en sus longitudes a y b: p(0,0) + a·da + b·db = 0.
    Devuelve los elementos con las longitudes resueltas.
    """
    open_idx = [i for i, (k, p) in enumerate(elements) if k == "recta" and p["longitud"] is None]
    assert len(open_idx) == 2, "hacen falta exactamente dos rectas de cierre"
    total = sum(a for e in elements for (kind, *x) in primitives(_filled(e)) if kind == "A" for a in x[1:])
    assert abs(abs(total) - 360) < 1e-9, f"el giro total debe ser ±360°, es {total}"

    def end(a, b):
        filled = [recta(a) if i == open_idx[0] else recta(b) if i == open_idx[1] else e
                  for i, e in enumerate(elements)]
        return turtle([p for e in filled for p in primitives(e)])[1]

    p0 = end(0.0, 0.0)
    da, db = end(1.0, 0.0) - p0, end(0.0, 1.0) - p0
    a, b = np.linalg.solve(np.column_stack([da, db]), -p0)
    return [recta(float(a)) if i == open_idx[0] else recta(float(b)) if i == open_idx[1] else e
            for i, e in enumerate(elements)]


def _filled(e):
    return recta(0.0) if e[0] == "recta" and e[1]["longitud"] is None else e


def centerline(elements):
    """Puntos de control de la línea central (el último coincide con el primero y se quita)."""
    pts, pos, h = turtle([p for e in close(elements) for p in primitives(e)])
    assert np.linalg.norm(pos) < 1e-6
    keep = np.r_[True, np.linalg.norm(np.diff(pts, axis=0), axis=1) > 0.5]
    return pts[keep][:-1]


# Pistas: elementos en orden desde la salida. recta() = recta de cierre (se calcula).
TRACKS = {
    # Rectas largas, curvas amplias a ambos lados y dobles curvas rápidas en los dos órdenes.
    "train_rapida": [
        recta(120), amplia(45, 90, IZQ), recta(39), amplia(40, 105, IZQ), recta(), doble(25, IZQ), recta(75),
        doble(35, DCHA), recta(21), amplia(45, 120, IZQ), recta(), amplia(35, 90, IZQ), recta(30),
        amplia(35, 45, DCHA), recta(35),
    ],
    # Horquillas de radio 10, 12 y 14 a ambos lados tras rectas de frenada; curvas medias.
    "train_horquillas": [
        recta(110), media(18, 90, DCHA), recta(), media(25, 90, DCHA), recta(91), horquilla(14, DCHA),
        recta(40), horquilla(14, IZQ), recta(71), horquilla(10, DCHA), recta(), horquilla(10, IZQ),
        recta(50), horquilla(12, DCHA), recta(27),
    ],
    # Chicanes (r 15 y 20, en los dos órdenes), 90° cerradas a ambos lados y radio variable a izquierdas.
    "train_tecnica": [
        recta(100), creciente(IZQ), recta(74), chicane(20, DCHA), recta(97), decreciente(IZQ), recta(),
        cerrada90(DCHA), recta(46), cerrada90(IZQ), recta(44), cerrada90(IZQ), recta(24), chicane(15, IZQ),
        recta(),
    ],
    # Curvas medias a ambos lados, chicane, y radio decreciente y creciente a derechas.
    "train_mixta": [
        recta(90), media(18, 90, DCHA), recta(), media(22, 60, DCHA), recta(), chicane(18, DCHA), recta(62),
        decreciente(DCHA), recta(86), media(25, 60, IZQ), recta(71), creciente(DCHA), recta(108),
    ],
    # Validación, técnica: horquilla, chicane, 90° cerrada, radio decreciente, curva media y curva amplia.
    "val_tecnica": [
        recta(110), decreciente(IZQ), recta(), media(20, 75, IZQ), recta(30), chicane(17, DCHA), recta(63),
        cerrada90(DCHA), recta(85), horquilla(12, IZQ), recta(103), amplia(40, 60, IZQ), recta(),
    ],
    # Validación, rápida: tres curvas amplias, curva media, doble curva rápida y una horquilla.
    "val_rapida": [
        recta(115), horquilla(11, DCHA), recta(), media(23, 70, IZQ), recta(), amplia(44, 45, DCHA),
        recta(102), amplia(36, 95, DCHA), recta(75), amplia(42, 110, DCHA), recta(86), doble(30, DCHA),
        recta(69),
    ],
    # Test, técnica (pareja de val_tecnica): horquilla, chicane, 90° cerrada, radio creciente, curva media y amplia.
    "test_tecnica": [
        recta(105), horquilla(13, DCHA), recta(105), chicane(16, IZQ), recta(), media(22, 75, DCHA), recta(),
        amplia(38, 60, DCHA), recta(38), creciente(DCHA), recta(66), cerrada90(IZQ), recta(22),
    ],
    # Test, rápida (pareja de val_rapida): tres curvas amplias, curva media, doble curva rápida y una horquilla.
    "test_rapida": [
        recta(120), amplia(36, 45, IZQ), recta(), amplia(37, 100, IZQ), recta(), amplia(40, 105, IZQ),
        recta(78), doble(28, IZQ), recta(39), media(21, 70, DCHA), recta(32), horquilla(12, IZQ), recta(31),
    ],
}
TRAIN = [n for n in TRACKS if n.startswith("train_")]
VAL = [n for n in TRACKS if n.startswith("val_")]
TEST = [n for n in TRACKS if n.startswith("test_")]
