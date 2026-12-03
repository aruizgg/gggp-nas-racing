import numpy as np
import pytest

from src.ga import RealGA


def neg_sphere(x):
    """Máximo 0 en x = 0.3 (desplazado para no favorecer el origen)."""
    return -float(np.sum((x - 0.3) ** 2))


def test_converge_en_la_esfera():
    ga = RealGA(10, neg_sphere, pop_size=40, seed=0)
    start = ga.best[1]
    ga.run(150)
    x, f = ga.best
    assert f > -1e-3 and f > start
    assert np.allclose(x, 0.3, atol=0.05)


def test_elitismo_el_mejor_nunca_empeora():
    ga = RealGA(5, neg_sphere, pop_size=20, seed=1)
    ga.run(30)
    best = [h["best"] for h in ga.history]
    assert all(b2 >= b1 for b1, b2 in zip(best, best[1:]))


def test_reproducible_con_semilla():
    a = RealGA(5, neg_sphere, pop_size=20, seed=3)
    b = RealGA(5, neg_sphere, pop_size=20, seed=3)
    a.run(10)
    b.run(10)
    assert np.array_equal(a.pop, b.pop)


def test_pausar_y_reanudar_equivale_a_seguido():
    a = RealGA(5, neg_sphere, pop_size=20, seed=4)
    a.run(10)
    b = RealGA(5, neg_sphere, pop_size=20, seed=4)
    b.run(4)
    b.run(6)
    assert np.array_equal(a.pop, b.pop) and b.generation == 10


def test_evaluar_poblacion_entera_igual_que_uno_a_uno():
    a = RealGA(5, neg_sphere, pop_size=20, seed=5)
    b = RealGA(5, None, pop_size=20, seed=5,
               population_fitness=lambda pop: [neg_sphere(x) for x in pop])
    a.run(5)
    b.run(5)
    assert np.array_equal(a.pop, b.pop)


def test_blx_alpha_intervalo_y_simetria():
    ga = RealGA(3, neg_sphere, pop_size=4, blx_alpha=0.5, seed=0)
    a, b = np.array([0.0, 1.0, -2.0]), np.array([1.0, 1.0, 2.0])
    for _ in range(200):
        o1, o2 = ga._blx(a, b)
        lo, hi = np.minimum(a, b), np.maximum(a, b)
        d = 0.5 * (hi - lo)
        assert np.all(o1 >= lo - d) and np.all(o1 <= hi + d)
        assert np.allclose(o1 + o2, lo + hi)  # simétricos respecto al centro
    assert o1[1] == 1.0  # padres iguales -> hijo igual


def test_torneo_k_igual_a_poblacion_elige_siempre_el_mejor():
    ga = RealGA(3, neg_sphere, pop_size=6, tournament_k=6, seed=0)
    assert np.all(ga._tournament(20) == np.argmax(ga.fit))


def test_mutacion_probabilidad():
    ga = RealGA(3, neg_sphere, pop_size=4, pm=0.05, seed=0)
    x = np.zeros((2000, 50))
    changed = np.mean(ga._mutate(x) != 0)
    assert changed == pytest.approx(0.05, abs=0.005)


# --- Variantes de E6 ---------------------------------------------------------
from src.ga.real_ga import mmx_phi  # noqa: E402


@pytest.mark.parametrize("params", [
    {"selection": "roulette"}, {"blx_alpha": 0.0}, {"blx_alpha": 1.0}, {"crossover": "mmx"},
    {"pm": 0.0}, {"pm_schedule": "dynamic"}, {"replacement": "steady"},
    {"replacement": "generational"}, {"replacement": "doomsday"}, {"tournament_k": 2},
])
def test_variantes_mejoran_en_la_esfera(params):
    ga = RealGA(6, neg_sphere, pop_size=30, seed=0, **params)
    start = ga.best[1]
    ga.run(60)
    assert ga.best[1] > start and ga.best[1] > -0.5
    assert len(ga.pop) == len(ga.fit) == 30
    assert np.all(np.diff(ga.fit) <= 0)  # ordenada de mejor a peor


def test_variante_desconocida():
    with pytest.raises(ValueError):
        RealGA(3, neg_sphere, crossover="uniforme")


def test_ruleta_proporcional_al_fitness():
    ga = RealGA(2, neg_sphere, pop_size=4, seed=0, selection="roulette")
    ga.fit = np.array([11.0, 5.0, 3.0, 1.0]) - 2.0  # admite negativos: se desplaza
    counts = np.bincount(ga._roulette(10000), minlength=4)
    assert counts[0] > counts[1] > counts[2] > counts[3] > 0
    # Universal estocástico: el nº de veces que sale cada uno se aparta < 1 de su cuota.
    f = ga.fit - ga.fit.min()
    f = f + max(1e-3 * f.max(), 1e-12)
    assert np.all(np.abs(counts - 10000 * f / f.sum()) < 1)


def test_blx_alpha_cero_es_el_cruce_plano():
    ga = RealGA(4, neg_sphere, pop_size=4, seed=0, blx_alpha=0.0)
    a, b = np.array([0.0, 1, -1, 2]), np.array([1.0, 1, 1, -2])
    for _ in range(50):
        o1, o2 = ga._blx(a, b)
        assert np.all((o1 >= np.minimum(a, b)) & (o1 <= np.maximum(a, b)))


def test_funcion_exploracion_explotacion_mmx():
    assert mmx_phi(0.0) == pytest.approx(-0.001)
    assert mmx_phi(0.54) == pytest.approx(-0.133)
    assert mmx_phi(0.5400001) == pytest.approx(0.0, abs=1e-5)
    assert mmx_phi(1.0) == pytest.approx(0.226)


def test_mmx_ensancha_genes_convergidos_y_estrecha_dispersos():
    ga = RealGA(2, neg_sphere, pop_size=10, seed=0, crossover="mmx")
    ga.pop = np.column_stack([np.linspace(0, 1, 10), np.linspace(0, 1, 10)])  # rango 1 en ambos genes
    parents = np.array([[0.50, 0.0], [0.50, 0.5], [0.50, 1.0]])  # gen 0 convergido, gen 1 disperso
    lo, hi = [], []
    for _ in range(2000):
        o1, o2 = ga._mmx(parents)
        for o in (o1, o2):
            lo.append(o), hi.append(o)
    o = np.array(lo)
    assert o[:, 0].min() < 0.5 - 0.0005 and o[:, 0].max() > 0.5 + 0.0005  # φ(0) < 0: sale de [0.5, 0.5]
    assert o[:, 1].min() >= 0.226 - 1e-9 and o[:, 1].max() <= 1 - 0.226 + 1e-9  # φ(1) > 0: se estrecha


def test_estacionario_sustituye_a_los_peores():
    ga = RealGA(3, neg_sphere, pop_size=20, seed=0, replacement="steady", tg=0.2)
    assert ga.n_children == 4
    before = ga.pop[:16].copy()
    ga.step()
    assert ga.evaluations == 24
    assert all(any(np.array_equal(p, q) for q in ga.pop) for p in before)  # los 16 mejores siguen


def test_generacional_conserva_solo_al_mejor():
    ga = RealGA(3, neg_sphere, pop_size=20, seed=0, replacement="generational")
    best = ga.pop[0].copy()
    ga.step()
    assert ga.n_children == 19 and any(np.array_equal(best, q) for q in ga.pop)
    assert ga.best[1] >= neg_sphere(best)


def test_juicio_final_regenera_al_converger():
    ga = RealGA(3, neg_sphere, pop_size=20, seed=0, replacement="doomsday")
    ga.pop[:] = ga.pop[0]  # población convergida
    ga.fit[:] = ga.fit[0]
    ga.step()
    assert ga.doomsdays == 1
    assert len(np.unique(ga.pop, axis=0)) > 10


def test_pm_dinamica_crece_al_converger():
    ga = RealGA(3, neg_sphere, pop_size=20, seed=0, pm=0.05, pm_min=0.01, pm_schedule="dynamic")
    assert ga._current_pm() < 0.02
    ga.pop[:] = ga.pop[0]
    assert ga._current_pm() == pytest.approx(0.05)
