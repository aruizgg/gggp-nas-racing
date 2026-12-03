import numpy as np
import pytest

from src.game import TRAIN_TRACKS, VAL_TRACKS
from src.gggp import PGGG, Grammar, gbim
from src.nas import ArchitectureFitness, CachedEvaluator, max_connections, word_seed
from src.nn import Network, str_to_word

TINY_GA = {"pop_size": 6}


@pytest.mark.parametrize("ambiguous", [True, False])
def test_max_conexiones_casos_pequenos(ambiguous):
    # D = 3: solo cabe 1 capa de 1 neurona. D = 4: como mucho 1 capa de 2.
    assert max_connections(8, 2, 3, ambiguous) == 8 + 2
    assert max_connections(8, 2, 4, ambiguous) == 2 * (8 + 2)


@pytest.mark.parametrize("ambiguous", [True, False])
def test_max_conexiones_es_cota_de_gbim(ambiguous):
    g, rng = Grammar(8, 2, ambiguous=ambiguous), np.random.default_rng(0)
    ct = max_connections(8, 2, 8, ambiguous)
    ca = [Network(gbim(g, rng, 8).word()).n_connections for _ in range(2000)]
    assert max(ca) <= ct and max(ca) > ct / 3


def test_semilla_por_palabra_estable_y_distinta():
    a, b = str_to_word("n8 tanh n4 tanh n2"), str_to_word("n8 tanh n5 tanh n2")
    assert word_seed(a, 0) == word_seed(list(a), 0)
    assert word_seed(a, 0) != word_seed(b, 0) and word_seed(a, 0) != word_seed(a, 1)


def make_fitness(alpha=0.9):
    return ArchitectureFitness(TRAIN_TRACKS, VAL_TRACKS[0], TINY_GA, generations=2,
                               alpha=alpha, ct=311, seed=0)


def test_fitness_de_arquitectura_determinista():
    word = str_to_word("n8 tanh n3 tanh n2")
    f = make_fitness()
    r1, r2 = f(word), f(word)
    assert r1["fitness"] == r2["fitness"] and r1["r_val"] == r2["r_val"]
    assert r1["n_connections"] == 8 * 3 + 3 * 2
    assert r1["fitness"] == pytest.approx(0.9 * r1["r_val"] / 2 - 0.1 * 30 / 311)
    assert len(r1["weights"]) == Network(word).n_params


def test_puntuacion_tamano_frente_a_rendimiento():
    f = make_fitness()
    assert f.score(1.73, 40) > f.score(1.75, 96)   # pequeña y casi igual de buena gana
    assert f.score(1.73, 300) > f.score(0.05, 10)  # conducir manda sobre el tamaño
    assert make_fitness(alpha=1.0).score(1.75, 96) > make_fitness(alpha=1.0).score(1.73, 40)


def test_cache_entrena_cada_arquitectura_una_vez():
    calls = []

    def fake(word):
        calls.append(" ".join(word))
        return {"fitness": float(len(word))}

    ev = CachedEvaluator(fake)
    a, b = str_to_word("n2 tanh n1 linear n1"), str_to_word("n2 tanh n2 linear n1")
    assert list(ev([a, b, a])) == [len(a), len(b), len(a)]
    assert list(ev([b, a])) == [len(b), len(a)]
    assert calls == [" ".join(a), " ".join(b)] and ev.trained == 2 and ev.hits == 3


def test_pggg_con_evaluacion_de_poblacion():
    ev = CachedEvaluator(lambda w: {"fitness": -abs(len(w) - 8.0)})
    alg = PGGG(Grammar(2, 1), None, pop_size=10, seed=0, population_fitness=ev)
    alg.run(5)
    assert ev.trained + ev.hits == alg.evaluations and ev.hits > 0


def test_media_de_varios_entrenamientos():
    word = str_to_word("n8 tanh n3 tanh n2")
    one = make_fitness()(word)
    f3 = ArchitectureFitness(TRAIN_TRACKS, VAL_TRACKS[0], TINY_GA, generations=2, alpha=0.9, ct=311,
                             seed=0, n_trainings=3)
    three = f3(word)
    assert len(three["r_val_runs"]) == 3
    assert three["r_val_runs"][0] == round(one["r_val"], 4)  # el 1.er entrenamiento es el de siempre
    assert three["r_val"] == pytest.approx(np.mean([f3.train((word, i))["r_val"] for i in range(3)]))
    assert three["fitness"] == pytest.approx(f3.score(three["r_val"], 30))
    assert three["r_val"] == f3(word)["r_val"]  # sigue siendo determinista


class FakeRuns:
    """Arquitectura falsa con 2 entrenamientos por palabra: el resultado es la longitud + el nº de entrenamiento."""

    def __init__(self):
        self.calls = []

    def jobs(self, word):
        return [(word, 0), (word, 1)]

    def train(self, job):
        self.calls.append(job)
        return len(job[0]) + job[1]

    def combine(self, runs):
        return {"fitness": float(np.mean(runs))}


def test_cache_reparte_los_entrenamientos():
    fake = FakeRuns()
    ev = CachedEvaluator(fake)
    a, b = str_to_word("n2 tanh n1 linear n1"), str_to_word("n2 tanh n2 linear n1")
    assert list(ev([a, b, a])) == [len(a) + 0.5, len(b) + 0.5, len(a) + 0.5]
    assert len(fake.calls) == 4 and ev.trained == 2 and ev.hits == 1
