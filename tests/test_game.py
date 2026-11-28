import numpy as np
import pytest

from src.game import TEST_TRACK, TRAIN_TRACKS, RacingEnv, Track, load_track, simulate
from src.game.controllers import make_rule_controller
from src.game.sensors import cast_rays

ALL_TRACKS = TRAIN_TRACKS + [TEST_TRACK]


def square_track(width=10):
    return Track("cuadrado", [[0, 0], [100, 0], [100, 100], [0, 100]], width)


@pytest.mark.parametrize("name", ALL_TRACKS)
def test_pista_valida(name):
    """Los bordes no se cruzan: radio de curvatura > ancho/2 y tramos lejanos separados."""
    t = load_track(name)
    c = t.center
    # Radio de curvatura a partir del cambio de tangente entre puntos consecutivos.
    dtheta = np.abs(np.angle(np.exp(1j * np.diff(np.unwrap(np.arctan2(t.tangent[:, 1], t.tangent[:, 0]))))))
    radius = t.seg_len[:-1] / np.maximum(dtheta, 1e-9)
    assert radius.min() > t.width / 2
    # Puntos lejanos en la pista (> 3·ancho de longitud de arco) deben estar a > ancho.
    d = np.linalg.norm(c[:, None] - c[None], axis=2)
    ds = np.abs(t.s[:, None] - t.s[None])
    ds = np.minimum(ds, t.length - ds)
    assert d[ds > 3 * t.width].min() > t.width


def test_rayo_distancia_conocida():
    # Pared vertical en x = 10; rayo hacia +x desde el origen.
    a, b = np.array([[10.0, -5]]), np.array([[10.0, 5]])
    d = cast_rays(np.zeros(2), 0.0, np.array([0.0, np.pi]), a, b, max_range=50)
    assert d[0] == pytest.approx(10.0)
    assert d[1] == 50  # hacia atrás no hay pared


@pytest.mark.parametrize("name", ALL_TRACKS)
def test_rayos_locales_igual_que_globales(name):
    """La optimización de mirar solo segmentos cercanos no cambia los sensores."""
    t = load_track(name)
    env = RacingEnv(t)
    obs = env.reset()
    ctrl = make_rule_controller()
    rng = np.random.default_rng(0)
    for _ in range(300):
        obs, _, term, trunc, _ = env.step(ctrl(obs) + rng.normal(0, 0.3, 2))
        full = cast_rays(env.car.pos, env.car.angle, env.rel_angles,
                         t.wall_a, t.wall_b, env.cfg.max_range)
        np.testing.assert_allclose(env.rays, full)
        if term or trunc:
            break


def test_progreso_y_vuelta():
    t = square_track()
    env = RacingEnv(t)
    env.reset()
    # Teletransportamos el coche por la línea central: el progreso debe ser monótono.
    prev = 0.0
    for p in t.center[1::5]:
        env.car.pos = p.copy()
        env.car.v = 0.0
        _, _, term, _, info = env.step([0, 0])
        assert info["progress"] >= prev - 1e-9
        prev = info["progress"]
    assert prev > 0.9


def test_choque():
    t = square_track()
    env = RacingEnv(t)
    env.reset()
    env.car.angle += np.pi / 2  # mirando al borde
    for _ in range(100):
        _, r, term, trunc, info = env.step([0, 1])
        if term:
            break
    assert info["crashed"] and r < 0


def test_parado_termina_pronto():
    env = RacingEnv(square_track())
    env.reset()
    for _ in range(env.max_steps):
        _, _, term, trunc, info = env.step([0, 0])
        if term or trunc:
            break
    assert info["stuck"] and info["steps"] <= env.cfg.stuck_steps + 2


@pytest.mark.parametrize("name", ALL_TRACKS)
def test_controlador_mano_completa(name):
    fit, info = simulate(make_rule_controller(), load_track(name))
    assert info["finished"] and fit > 1.0
