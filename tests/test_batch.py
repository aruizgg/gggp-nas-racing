"""La simulación por lotes (numba) debe dar lo mismo que la simulación coche a coche.

Cada cálculo (rayos, localización, red) se compara con tolerancia de redondeo.
La simulación completa se compara con tolerancia 1e-3: un coche que va rozando
el borde (rayos de milímetros) amplifica diferencias de redondeo de 1e-16 paso
a paso (caos numérico) y su fitness puede diferir en ~1e-4; un error de lógica
daría diferencias mucho mayores.
"""
import numpy as np
import pytest

from src.game import (ALL_TRACKS, TRAIN_TRACKS, Track, evaluate, evaluate_batch,
                      load_track, simulate, simulate_batch)
from src.game.batch import BatchEnv
from src.game.controllers import make_rule_controller
from src.game.sensors import cast_rays
from src.nn import BatchNetwork, Network, str_to_word

WORD = str_to_word("n8 tanh n4 tanh n2")


def population(n=12, seed=0):
    """Pesos aleatorios a distintas escalas: unos chocan enseguida, otros avanzan."""
    rng = np.random.default_rng(seed)
    n_params = Network(WORD).n_params
    return rng.uniform(-1, 1, (n, n_params)) * np.linspace(0.1, 2, n)[:, None]


def test_red_por_lotes_igual_que_red():
    W = population()
    obs = np.random.default_rng(1).uniform(0, 1, (len(W), 8))
    ids = np.arange(len(W))
    out = BatchNetwork(WORD, W)(obs, ids)
    for k, w in enumerate(W):
        np.testing.assert_allclose(out[k], Network(WORD).set_weights(w)(obs[k]), atol=1e-12)


def small_track():
    return Track("cuadrado", [[0, 0], [40, 0], [40, 40], [0, 40]], 10)


def random_states(track, n, seed):
    """Coches en posiciones y orientaciones al azar cerca de la línea central."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, track.n, n)
    pos = track.center[idx] + rng.uniform(-track.width / 2, track.width / 2, (n, 2))
    return idx, pos, rng.uniform(-np.pi, np.pi, n)


@pytest.mark.parametrize("name", ALL_TRACKS + ["cuadrado"])
def test_rayos_y_localizacion_iguales(name):
    track = small_track() if name == "cuadrado" else load_track(name)
    env = BatchEnv(track, 200)
    env.reset()
    env.idx[:], env.pos[:], env.angle[:] = random_states(track, 200, 0)
    ids = np.arange(200)
    obs = env._obs(ids)
    i_b, s_b, d_b = env._locate(ids)
    for m in ids:
        if env.local.size:
            seg = (env.idx[m] + env.local) % track.n
            seg = np.concatenate([seg, seg + track.n])
        else:
            seg = np.arange(2 * track.n)
        rays = cast_rays(env.pos[m], env.angle[m], env.rel_angles, track.wall_a[seg],
                         track.wall_b[seg], env.cfg.max_range, track.wall_e[seg])
        np.testing.assert_allclose(obs[m, :-1] * env.cfg.max_range, rays, atol=1e-9)
        i, s, d = track.locate(env.pos[m], hint=env.idx[m])
        assert i_b[m] == i
        assert s_b[m] == pytest.approx(s, abs=1e-9) and d_b[m] == pytest.approx(d, abs=1e-9)


@pytest.mark.parametrize("name", ALL_TRACKS)
def test_lotes_igual_que_uno_a_uno(name):
    track, W = load_track(name), population()
    fb = simulate_batch(BatchNetwork(WORD, W), track, len(W))
    fs = [simulate(Network(WORD).set_weights(w), track)[0] for w in W]
    np.testing.assert_allclose(fb, fs, atol=1e-3)


@pytest.mark.parametrize("name", ALL_TRACKS)
def test_lotes_con_coche_que_termina(name):
    """El controlador a mano completa la vuelta: cubre la bonificación por terminar."""
    rule = make_rule_controller()
    track = load_track(name)
    fb = simulate_batch(lambda obs, ids: np.array([rule(o) for o in obs]), track, 2)
    np.testing.assert_allclose(fb, simulate(rule, track)[0], atol=1e-9)


def test_pista_pequena_usa_todos_los_segmentos():
    track = small_track()
    assert BatchEnv(track, 1).local.size == 0  # pista más corta que la ventana de rayos
    W = population()
    fb = simulate_batch(BatchNetwork(WORD, W), track, len(W))
    fs = [simulate(Network(WORD).set_weights(w), track)[0] for w in W]
    np.testing.assert_allclose(fb, fs, atol=1e-3)


def test_media_en_varias_pistas_igual_que_evaluate():
    tracks, W = [load_track(n) for n in TRAIN_TRACKS], population(6)
    fb = evaluate_batch(BatchNetwork(WORD, W), tracks, len(W))
    np.testing.assert_allclose(fb, [evaluate(Network(WORD).set_weights(w), tracks) for w in W], atol=1e-3)
