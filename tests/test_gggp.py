import numpy as np
import pytest

from src.gggp import PGGG, Grammar, gbim, gbm, standard_init, standard_mutation, wx
from src.gggp.target_fitness import architecture_distance, make_target_fitness
from src.nn import decode, str_to_word

VARIANTS = [False, True]  # depurada, ambigua


@pytest.mark.parametrize("ambiguous", VARIANTS)
def test_tabla_de_longitudes(ambiguous):
    g = Grammar(8, 2, ambiguous=ambiguous)
    assert g.length == {"S": 3, "A": 1, "Z": 1, "H": 2, "N": 1, "F": 1}
    assert g.min_depth == 3  # S -> H -> N -> n: 1 capa de 1 neurona


def valid(tree, g, max_depth):
    n_in, layers = decode(tree.word())
    return (n_in == g.n_inputs and layers[-1][1] == g.n_outputs
            and g.min_depth <= tree.depth() <= max_depth)


@pytest.mark.parametrize("ambiguous", VARIANTS)
def test_gbim_respeta_profundidad_y_da_redes_validas(ambiguous):
    g, rng = Grammar(8, 2, ambiguous=ambiguous), np.random.default_rng(0)
    trees = [gbim(g, rng, 10) for _ in range(300)]
    assert all(valid(t, g, 10) for t in trees)
    depths = {t.depth() for t in trees}
    assert min(depths) == 3 and max(depths) == 10  # cubre todo el rango [d, D]


@pytest.mark.parametrize("ambiguous", VARIANTS)
def test_wx_y_gbm_mantienen_el_cierre_y_la_profundidad(ambiguous):
    g, rng = Grammar(8, 2, ambiguous=ambiguous), np.random.default_rng(1)
    pop = [gbim(g, rng, 9) for _ in range(40)]
    changed = 0
    for _ in range(300):
        a, b = pop[rng.integers(40)], pop[rng.integers(40)]
        c1, c2 = wx(g, a, b, rng, 9)
        m = gbm(g, c1, rng, 9)
        assert valid(c1, g, 9) and valid(c2, g, 9) and valid(m, g, 9)
        changed += m.word() != c1.word()
    assert changed > 100  # la mutación cambia la red a menudo


def test_wx_intercambia_subarboles_del_mismo_simbolo():
    """Con padres de una sola capa, intercambiar F cambia solo las activaciones
    y la longitud total de las dos palabras se conserva."""
    g, rng = Grammar(2, 1), np.random.default_rng(2)
    for _ in range(50):
        a, b = gbim(g, rng, 8), gbim(g, rng, 8)
        c1, c2 = wx(g, a, b, rng, 20)  # sin límite efectivo de profundidad
        assert len(c1.word()) + len(c2.word()) == len(a.word()) + len(b.word())


def test_las_dos_gramaticas_generan_el_mismo_lenguaje():
    rng = np.random.default_rng(3)
    words = {}
    for amb in VARIANTS:
        g = Grammar(2, 1, activations=("tanh", "relu"), ambiguous=amb)
        words[amb] = {" ".join(gbim(g, rng, 6).word()) for _ in range(3000)}
    # Palabras de hasta 2 capas ocultas con pocas neuronas: aparecen en ambas.
    small = {w for w in words[False] if len(decode(w.split())[1]) <= 3 and len(w.split()) <= 8}
    assert small and small <= words[True]


def test_distancia_entre_arquitecturas():
    t = str_to_word("n2 tanh n3 relu n2 linear n1")
    assert architecture_distance(t, t) == 0
    assert architecture_distance(str_to_word("n2 tanh n3 relu n2 tanh n1"), t) == 1
    assert architecture_distance(str_to_word("n2 tanh n3 linear n1"), t) == 3  # falta capa de 2
    assert architecture_distance(str_to_word("n2 relu n4 relu n2 linear n1"), t) == 2


@pytest.mark.parametrize("ambiguous", VARIANTS)
def test_pggg_encuentra_arquitectura_objetivo(ambiguous):
    target = str_to_word("n2 tanh n3 relu n2 linear n1")
    g = Grammar(2, 1, ambiguous=ambiguous)
    alg = PGGG(g, make_target_fitness(target), pop_size=40, max_depth=8, pm=0.2, seed=0)
    alg.run(60)
    assert alg.best[1] == 0 and alg.best[0].word() == target
    best = [h["best"] for h in alg.history]
    assert all(b2 >= b1 for b1, b2 in zip(best, best[1:]))  # elitismo


def test_pggg_reproducible_y_estacionario():
    target = str_to_word("n2 tanh n3 linear n1")
    runs = []
    for _ in range(2):
        alg = PGGG(Grammar(2, 1), make_target_fitness(target), pop_size=20, n_offspring=2, seed=5)
        alg.run(10)
        runs.append([t.word() for t in alg.pop])
        assert alg.evaluations == 20 + 10 * 2  # λ = 2 hijos por generación
    assert runs[0] == runs[1]


def length_fitness(word):
    """Fitness con muchos empates: cuanto más corta la palabra, mejor (máximo en 0)."""
    return -float(len(word))


def test_empaquetado_sustituye_los_empates():
    alg = PGGG(Grammar(2, 1), length_fitness, pop_size=8, seed=0, replacement="packing")
    alg.fit = np.array([-4.0, -4.0, -4.0, -6.0, -6.0, -7.0, -8.0, -9.0])  # 3 empates sobrantes
    best, evals = alg.pop[0], alg.evaluations
    alg._pack()
    assert alg.packed == 3 and alg.evaluations == evals + 3 and len(alg.pop) == 8
    assert best in alg.pop  # el primero de cada grupo (y por tanto el mejor) se conserva


def test_reemplazo_empaquetado_conserva_al_mejor():
    alg = PGGG(Grammar(2, 1), length_fitness, pop_size=12, seed=0, replacement="packing")
    for _ in range(5):
        best_before = alg.fit[0]
        alg.step()
        assert alg.fit[0] >= best_before and len(alg.pop) == 12
    assert any(h["packed"] > 0 for h in alg.history)
    assert all(t.depth() <= alg.max_depth for t in alg.pop)


def test_reemplazo_generacional_con_un_elite():
    alg = PGGG(Grammar(2, 1), length_fitness, pop_size=10, seed=0, replacement="generational")
    assert alg.n_offspring == 9
    for _ in range(5):
        best_word, best_fit = alg.best
        alg.step()
        assert len(alg.pop) == 10 and alg.fit[0] >= best_fit   # el élite sobrevive
        assert alg.evaluations == 10 + 9 * alg.generation


def test_reemplazo_desconocido():
    with pytest.raises(ValueError):
        PGGG(Grammar(2, 1), length_fitness, pop_size=4, replacement="otro")


@pytest.mark.parametrize("ambiguous", VARIANTS)
def test_profundidad_minima_de_una_palabra(ambiguous):
    g = Grammar(8, 2, ambiguous=ambiguous)
    assert g.word_min_depth(str_to_word("n8 tanh n2 tanh n2")) == 4  # S→H→N→n→N→n
    assert g.word_min_depth(str_to_word("n8 relu n16 tanh n2")) == 18
    # Ningún árbol generado es menos profundo que la cota calculada para su palabra.
    rng = np.random.default_rng(4)
    for _ in range(300):
        t = gbim(g, rng, 12)
        assert g.word_min_depth(t.word()) <= t.depth()


def test_profundidad_minima_ambigua_equilibra_las_capas():
    word = str_to_word("n8 tanh n3 relu n3 tanh n3 sigmoid n3 tanh n2")
    assert Grammar(8, 2, ambiguous=False).word_min_depth(word) == 8  # capa 4 a profundidad 4
    assert Grammar(8, 2, ambiguous=True).word_min_depth(word) == 7  # árbol binario de 4 hojas


def test_objetivos_de_la_fase_4_generables_y_a_distancia_cero():
    import json
    from pathlib import Path
    cfg = json.loads((Path(__file__).parents[1] / "configs" / "fase4_pggg.json").read_text(encoding="utf-8"))
    D = cfg["pggg"]["max_depth"]
    targets = {k: str_to_word(v) for k, v in cfg["targets"].items()}
    for amb in VARIANTS:
        g = Grammar(cfg["n_inputs"], cfg["n_outputs"], cfg["activations"], ambiguous=amb)
        for t in targets.values():
            assert g.word_min_depth(t) <= D
            assert set(t) <= {"n", *g.activations}
    for name, t in targets.items():
        assert architecture_distance(t, t) == 0
        for other in targets.values():
            if other is not t:
                assert architecture_distance(other, t) > 0


@pytest.mark.parametrize("ambiguous", VARIANTS)
def test_inicializacion_y_mutacion_estandar_validas_y_dentro_de_D(ambiguous):
    g, rng = Grammar(8, 2, ambiguous=ambiguous), np.random.default_rng(5)
    trees = [standard_init(g, rng, 18) for _ in range(300)]
    assert all(valid(t, g, 18) for t in trees)
    changed = 0
    for t in trees:
        m = standard_mutation(g, t, rng, 18)
        assert valid(m, g, 18)
        changed += m.word() != t.word()
    assert changed > 100


@pytest.mark.parametrize("ambiguous", VARIANTS)
def test_gbx_equivale_a_wx_en_esta_gramatica(ambiguous):
    """GBX (Tema 3.2) solo cruza un nodo con otro de símbolo distinto si el padre
    tiene otra producción de igual longitud que difiere solo en esa posición.
    En G_I,O,F no ocurre nunca: el conjunto X es siempre el propio símbolo."""
    g = Grammar(8, 2, ambiguous=ambiguous)
    for prods in g.productions.values():
        for alpha in prods:
            for p, sym in enumerate(alpha):
                if g.is_terminal(sym):
                    continue
                X = {r[p] for r in prods if len(r) == len(alpha)
                     and all(r[i] == alpha[i] for i in range(len(alpha)) if i != p)}
                assert X == {sym}


def test_pggg_con_operadores_estandar():
    target = str_to_word("n2 tanh n3 relu n2 linear n1")
    alg = PGGG(Grammar(2, 1), make_target_fitness(target), pop_size=30, max_depth=10, pm=0.2,
               init="standard", mutation="standard", replacement="generational", seed=0)
    alg.run(40)
    assert alg.best[1] > -3
