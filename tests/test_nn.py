import numpy as np
import pytest

from src.game import RacingEnv, load_track, simulate
from src.nn import Network, decode, str_to_word, word_to_str


def make_word(n_in, layers):
    """[(act, tamaño), ...] -> lista de tokens."""
    word = ["n"] * n_in
    for act, size in layers:
        word += [act] + ["n"] * size
    return word


def test_decodifica_ejemplos_tema_4_2():
    # Palabras del ejemplo de cruce de Whigham con G_1,1,F (F = {ReLU, Lineal}).
    assert decode(["n", "relu", "n", "n", "linear", "n"]) == (1, [("relu", 2), ("linear", 1)])
    assert decode(["n", "linear", "n", "linear", "n", "n", "relu", "n"]) == (
        1, [("linear", 1), ("linear", 2), ("relu", 1)])


def test_red_del_problema():
    """I = 8, O = 2: 8 -> 3 (tanh) -> 2 (relu) -> 2 (tanh)."""
    word = make_word(8, [("tanh", 3), ("relu", 2), ("tanh", 2)])
    net = Network(word)
    assert word_to_str(word) == "n8 tanh n3 relu n2 tanh n2"
    assert str_to_word("n8 tanh n3 relu n2 tanh n2") == word
    assert net.shapes == [(8, 3), (3, 2), (2, 2)]
    assert net.n_connections == 8 * 3 + 3 * 2 + 2 * 2
    assert net.n_params == net.n_connections + 3 + 2 + 2
    net.set_weights(np.random.default_rng(0).normal(size=net.n_params))
    y = net(np.ones(8))
    assert y.shape == (2,)
    assert np.all(np.abs(y) <= 1)  # salida tanh


def test_forward_con_pesos_a_mano():
    # 2 -> 1 (linear) -> 1 (relu); y = relu(v·(w1·x1 + w2·x2 + b1) + b2)
    net = Network(make_word(2, [("linear", 1), ("relu", 1)]))
    net.set_weights([2.0, -1.0, 0.5, 3.0, -1.0])  # W1 = [2, -1], b1 = 0.5, W2 = 3, b2 = -1
    assert net(np.array([1.0, 1.0]))[0] == pytest.approx(3 * (2 - 1 + 0.5) - 1)
    assert net(np.array([0.0, 1.0]))[0] == 0  # relu(3·(-0.5) - 1) = 0


def test_orden_del_vector_de_pesos():
    """Para cada capa: W fila a fila (fila = neurona de entrada) y después b."""
    net = Network(make_word(2, [("linear", 2), ("linear", 1)]))
    net.set_weights(np.arange(net.n_params, dtype=float))
    (W1, b1), (W2, b2) = net.weights
    assert W1.tolist() == [[0, 1], [2, 3]] and b1.tolist() == [4, 5]
    assert W2.tolist() == [[6], [7]] and b2.tolist() == [8]


@pytest.mark.parametrize("word", [
    [],
    ["tanh", "n", "linear", "n"],             # sin entradas
    ["n", "n", "tanh", "n"],                  # sin capa oculta
    ["n", "tanh", "linear", "n"],             # capa sin neuronas
    ["n", "softmax", "n", "linear", "n"],     # activación desconocida
])
def test_palabras_mal_formadas(word):
    with pytest.raises(ValueError):
        decode(word)


def test_numero_de_pesos_incorrecto():
    net = Network(make_word(2, [("tanh", 2), ("tanh", 1)]))
    with pytest.raises(ValueError):
        net.set_weights(np.zeros(net.n_params + 1))


def test_red_conduce_en_el_entorno():
    """La red encaja con el entorno: I = tamaño de la observación, O = tamaño de la acción."""
    track = load_track("train_rapida")
    env = RacingEnv(track)
    net = Network(make_word(len(env.reset()), [("tanh", 4), ("tanh", env.action_size)]))
    net.set_weights(np.random.default_rng(1).normal(size=net.n_params))
    fitness, info = simulate(net, track)
    assert np.isfinite(fitness)


def test_simulacion_simultanea_igual_que_una_a_una():
    """simulate_population da exactamente los mismos fitness que simulate."""
    from src.game import TRAIN_TRACKS, simulate_population
    from src.game.controllers import make_rule_controller

    tracks = [load_track(n) for n in TRAIN_TRACKS]
    word = make_word(8, [("tanh", 4), ("tanh", 2)])
    rng = np.random.default_rng(2)
    ctrls = [Network(word).set_weights(rng.normal(size=46)) for _ in range(5)]
    ctrls.append(make_rule_controller())  # uno que termina las vueltas
    steps = []
    together = simulate_population(ctrls, tracks, on_step=lambda envs, alive: steps.append(alive.sum()))
    one_by_one = np.array([[simulate(c, t)[0] for t in tracks] for c in ctrls])
    assert np.array_equal(together, one_by_one)
    assert steps[-1] == 0 and steps[0] <= len(ctrls) * len(tracks)
