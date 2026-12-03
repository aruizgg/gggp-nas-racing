"""Regla de coherencia entre pistas de entrenamiento, validación y test.

Todo lo que aparece en validación y test tiene que haber aparecido en
entrenamiento (tipo de elemento, sentido y valores dentro del rango visto), y
las geometrías tienen que ser distintas.
"""
from collections import defaultdict

import pytest

from src.game import ALL_TRACKS, load_track
from src.game.track_design import CATALOG, TEST, TRACKS, TRAIN, VAL, WIDTH, close

HELD_OUT = VAL + TEST


def elements(name):
    return close(TRACKS[name])


def seen_in_training():
    """Por tipo de elemento: sentidos vistos y rango [mín, máx] de cada parámetro."""
    sides, ranges = defaultdict(set), defaultdict(dict)
    for name in TRAIN:
        for kind, p in elements(name):
            ranges[kind]  # el tipo queda registrado aunque no tenga parámetros numéricos
            if "lado" in p:
                sides[kind].add(p["lado"])
            for k, v in p.items():
                if k != "lado":
                    lo, hi = ranges[kind].get(k, (v, v))
                    ranges[kind][k] = (min(lo, v), max(hi, v))
    return sides, ranges


@pytest.mark.parametrize("name", list(TRACKS))
def test_elementos_dentro_del_catalogo(name):
    for kind, p in elements(name):
        for k, (lo, hi) in CATALOG[kind].items():
            assert lo - 1e-6 <= p[k] <= hi + 1e-6, f"{name}: {kind} {k} = {p[k]:.1f} fuera de [{lo}, {hi}]"


def test_entrenamiento_tiene_cada_elemento_en_los_dos_sentidos():
    sides, _ = seen_in_training()
    for kind in CATALOG:
        if kind != "recta":
            assert sides[kind] == {1, -1}, f"{kind} solo aparece en entrenamiento con lado {sides[kind]}"


@pytest.mark.parametrize("name", HELD_OUT)
def test_validacion_y_test_solo_usan_lo_visto_en_entrenamiento(name):
    sides, ranges = seen_in_training()
    for kind, p in elements(name):
        assert kind in ranges, f"{name}: {kind} no aparece en entrenamiento"
        if "lado" in p:
            assert p["lado"] in sides[kind], f"{name}: {kind} con lado {p['lado']} no visto en entrenamiento"
        for k, v in p.items():
            if k != "lado":
                lo, hi = ranges[kind][k]
                assert lo - 1e-6 <= v <= hi + 1e-6, \
                    f"{name}: {kind} {k} = {v:.1f} fuera del rango de entrenamiento [{lo:.1f}, {hi:.1f}]"


def test_geometrias_distintas():
    seqs = {n: tuple((k, tuple(sorted(p.items()))) for k, p in TRACKS[n] if k != "recta") for n in TRACKS}
    assert len(set(seqs.values())) == len(seqs)


def test_mismo_ancho_y_ambos_sentidos_de_giro():
    for n in ALL_TRACKS:
        assert load_track(n).width == WIDTH
    for group in (TRAIN, VAL, TEST):
        cw = [load_track(n).clockwise for n in group]
        assert 0 < sum(cw) < len(cw), f"{group}: todas las pistas giran en el mismo sentido"


def test_reparto_4_2_2():
    assert (len(TRAIN), len(VAL), len(TEST)) == (4, 2, 2)
    assert set(TRAIN).isdisjoint(VAL) and set(TRAIN).isdisjoint(TEST) and set(VAL).isdisjoint(TEST)


@pytest.mark.parametrize("name", list(TRACKS))
def test_longitud(name):
    assert 600 <= load_track(name).length <= 950
