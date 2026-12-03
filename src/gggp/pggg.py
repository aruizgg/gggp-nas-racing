"""Programación genética guiada por gramáticas (maximiza `fitness_fn(palabra)`).

Operadores (justificación en docs/DECISIONES.md):
  - población inicial y mutación con GBIM / GBM            (Temas 3.1 y 3.2)
    o con el algoritmo estándar (producciones al azar, se descartan los
    árboles que superan D)                                   (Temas 3.1 y 3.2)
  - cruce de Whigham (WX)                                    (Tema 3.2)
  - selección por torneo                                     (Tema 2.1)
  - reemplazo elitista (μ+λ); λ = hijos por generación       (Tema 2.2)
    (λ = μ: generacional elitista; λ pequeño: estacionario)

Igual que el AG real, se puede pausar y reanudar: cada `step()` es una generación.
"""
import time

import numpy as np

from src.nn import word_to_str

from .grammar import Node


def variable_symbols(grammar):
    """No terminales con más de una producción: los únicos cuyo subárbol puede
    cambiar (S, A y Z tienen una sola producción)."""
    return {s for s, prods in grammar.productions.items() if len(prods) > 1}


def gbim(grammar, rng, max_depth, symbol=None, depth_at=0):
    """Inicialización basada en gramáticas (GBIM, Tema 3.1).

    Elige una profundidad objetivo p uniforme en [P + L(symbol), D] y deriva
    eligiendo al azar, en cada no terminal A situado a profundidad P_A, una
    producción con P_A + L(A ::= α) ≤ p. Así ningún árbol supera D.
    Con symbol/depth_at genera un subárbol (para la mutación GBM).
    """
    symbol = symbol or grammar.start
    p = int(rng.integers(depth_at + grammar.length[symbol], max_depth + 1))

    def grow(sym, depth):
        if grammar.is_terminal(sym):
            return Node(sym)
        options = [rhs for rhs in grammar.productions[sym]
                   if depth + grammar.production_length(rhs) <= p]
        rhs = options[rng.integers(len(options))]
        return Node(sym, [grow(b, depth + 1) for b in rhs])

    return grow(symbol, depth_at)


def wx(grammar, parent1, parent2, rng, max_depth):
    """Cruce de Whigham (Tema 3.2): nodo no terminal al azar del primer padre y
    nodo al azar del segundo con el mismo símbolo; se intercambian los subárboles.
    Un hijo que supere la profundidad máxima se sustituye por una copia de su padre."""
    c1, c2 = parent1.copy(), parent2.copy()
    var = variable_symbols(grammar)
    cand1 = [(n, par, i) for n, _, par, i in c1.nodes() if n.symbol in var]
    n1, par1, i1 = cand1[rng.integers(len(cand1))]
    cand2 = [(n, par, i) for n, _, par, i in c2.nodes() if n.symbol == n1.symbol]
    if not cand2:
        return c1, c2
    n2, par2, i2 = cand2[rng.integers(len(cand2))]
    par1.children[i1], par2.children[i2] = n2, n1
    if c1.depth() > max_depth:
        c1 = parent1.copy()
    if c2.depth() > max_depth:
        c2 = parent2.copy()
    return c1, c2


def gbm(grammar, tree, rng, max_depth):
    """Mutación basada en gramáticas (GBM, Tema 3.2): se elige un nodo no
    terminal al azar y su subárbol se sustituye por otro generado con GBIM, sin
    superar la profundidad máxima."""
    t = tree.copy()
    var = variable_symbols(grammar)
    cand = [(n, d, par, i) for n, d, par, i in t.nodes() if n.symbol in var]
    node, depth, par, i = cand[rng.integers(len(cand))]
    par.children[i] = gbim(grammar, rng, max_depth, symbol=node.symbol, depth_at=depth)
    return t


class _TooDeep(Exception):
    pass


def standard_init(grammar, rng, max_depth, symbol=None, depth_at=0, max_tries=10000):
    """Inicialización estándar (Tema 3.1): desde el símbolo se elige al azar,
    con igual probabilidad, una producción de cada no terminal; si el árbol
    supera la profundidad máxima D se descarta y se vuelve a empezar.
    Con symbol/depth_at genera un subárbol (para la mutación estándar)."""
    symbol = symbol or grammar.start

    def grow(sym, depth):
        if grammar.is_terminal(sym):
            return Node(sym)
        if depth >= max_depth:  # un no terminal en D ya no cabe: el árbol se pasaría
            raise _TooDeep
        prods = grammar.productions[sym]
        rhs = prods[rng.integers(len(prods))]
        return Node(sym, [grow(b, depth + 1) for b in rhs])

    for _ in range(max_tries):
        try:
            return grow(symbol, depth_at)
        except _TooDeep:
            continue
    raise RuntimeError(f"la inicialización estándar no generó un árbol de profundidad ≤ {max_depth}")


def standard_mutation(grammar, tree, rng, max_depth):
    """Mutación estándar (Tema 3.2): como GBM, pero el subárbol nuevo se genera
    con la inicialización estándar (se descarta y repite si supera D)."""
    t = tree.copy()
    var = variable_symbols(grammar)
    cand = [(n, d, par, i) for n, d, par, i in t.nodes() if n.symbol in var]
    node, depth, par, i = cand[rng.integers(len(cand))]
    par.children[i] = standard_init(grammar, rng, max_depth, symbol=node.symbol, depth_at=depth)
    return t


INITS = {"gbim": gbim, "standard": standard_init}
MUTATIONS = {"gbm": gbm, "standard": standard_mutation}
REPLACEMENTS = ("elitist", "packing", "generational")


class PGGG:
    """PGGG con torneo, WX y GBM. Reemplazo (Tema 2.2):

    - "elitist": sobreviven los pop_size mejores de padres + hijos (μ+λ).
    - "packing": elitista y después empaquetado (reemplazo catastrofista): de
      cada grupo de individuos con el mismo fitness queda uno y el resto se
      sustituye por individuos nuevos generados con GBIM.
    - "generational": la nueva población son los hijos más el mejor padre
      (generacional con elitismo de 1); por defecto se generan pop_size − 1 hijos.
    """

    def __init__(self, grammar, fitness_fn, pop_size=30, max_depth=10, tournament_k=3,
                 pc=1.0, pm=0.05, n_offspring=None, seed=0, map_fn=map, population_fitness=None,
                 replacement="elitist", init="gbim", mutation="gbm"):
        if init not in INITS or mutation not in MUTATIONS:
            raise ValueError(f"init {init!r} / mutation {mutation!r} desconocidas")
        self.init, self.mutate = INITS[init], MUTATIONS[mutation]
        if replacement not in REPLACEMENTS:
            raise ValueError(f"reemplazo desconocido {replacement!r}; opciones: {REPLACEMENTS}")
        self.replacement = replacement
        self.g = grammar
        self.fitness_fn = fitness_fn
        # Alternativa a fitness_fn: evalúa la lista de palabras de una vez
        # (p. ej. con caché y en paralelo, src/nas.py).
        self.population_fitness = population_fitness
        self.pop_size = pop_size
        self.max_depth = max_depth
        self.k = tournament_k
        self.pc, self.pm = pc, pm
        self.n_offspring = n_offspring or (pop_size - 1 if replacement == "generational" else pop_size)  # λ
        self.packed = 0  # individuos sustituidos por el empaquetado en la última generación
        self.map_fn = map_fn
        self.rng = np.random.default_rng(seed)

        self.pop = [self.init(grammar, self.rng, max_depth) for _ in range(pop_size)]
        self.fit = self._evaluate(self.pop)
        self.evaluations = pop_size
        self.generation = 0
        self._sort()
        self.history = [self._stats(0.0)]

    def _evaluate(self, trees):
        if self.population_fitness is not None:
            return np.asarray(self.population_fitness([t.word() for t in trees]), dtype=float)
        return np.array(list(self.map_fn(self.fitness_fn, [t.word() for t in trees])), dtype=float)

    def _tournament(self, n):
        cand = np.array([self.rng.choice(self.pop_size, self.k, replace=False) for _ in range(n)])
        return cand[np.arange(n), np.argmax(self.fit[cand], axis=1)]

    def _sort(self):
        order = np.argsort(-self.fit, kind="stable")
        self.pop = [self.pop[i] for i in order]
        self.fit = self.fit[order]

    def step(self):
        t0 = time.perf_counter()
        n_pairs = (self.n_offspring + 1) // 2
        parents = self._tournament(2 * n_pairs).reshape(n_pairs, 2)
        children = []
        for i, j in parents:
            a, b = self.pop[i], self.pop[j]
            if self.rng.random() < self.pc:
                children += wx(self.g, a, b, self.rng, self.max_depth)
            else:
                children += [a.copy(), b.copy()]
        children = [self.mutate(self.g, c, self.rng, self.max_depth) if self.rng.random() < self.pm else c
                    for c in children[:self.n_offspring]]
        child_fit = self._evaluate(children)
        self.evaluations += len(children)

        if self.replacement == "generational":
            # Generacional con elitismo de 1: el mejor padre (pop[0]) y los hijos.
            self.pop = [self.pop[0]] + children[:self.pop_size - 1]
            self.fit = np.concatenate([self.fit[:1], child_fit[:self.pop_size - 1]])
            self._sort()
        else:
            # Reemplazo elitista (μ+λ): sobreviven los pop_size mejores de padres + hijos.
            self.pop = self.pop + children
            self.fit = np.concatenate([self.fit, child_fit])
            self._sort()
            self.pop, self.fit = self.pop[:self.pop_size], self.fit[:self.pop_size]
            if self.replacement == "packing":
                self._pack()

        self.generation += 1
        self.history.append(self._stats(time.perf_counter() - t0))
        return self.history[-1]

    def _pack(self):
        """Empaquetado: de los individuos con el mismo fitness solo queda uno (el
        primero, la población está ordenada); los demás se sustituyen por nuevos."""
        _, first = np.unique(self.fit, return_index=True)
        keep = np.zeros(self.pop_size, dtype=bool)
        keep[first] = True
        self.packed = int((~keep).sum())
        if self.packed:
            new = [self.init(self.g, self.rng, self.max_depth) for _ in range(self.packed)]
            self.pop = [t for t, k in zip(self.pop, keep) if k] + new
            self.fit = np.concatenate([self.fit[keep], self._evaluate(new)])
            self.evaluations += len(new)
            self._sort()

    def run(self, n_generations, callback=None):
        for _ in range(n_generations):
            stats = self.step()
            if callback:
                callback(stats)
        return self.best

    @property
    def best(self):
        return self.pop[0].copy(), float(self.fit[0])

    def _stats(self, seconds):
        words = [" ".join(t.word()) for t in self.pop]
        return {"generation": self.generation, "evaluations": self.evaluations,
                "best": float(self.fit[0]), "mean": float(self.fit.mean()),
                "std": float(self.fit.std()),
                "distinct": len(set(words)) / self.pop_size,   # diversidad de fenotipos
                "mean_depth": float(np.mean([t.depth() for t in self.pop])),
                "best_word": word_to_str(self.pop[0].word()),
                "packed": self.packed, "seconds": round(seconds, 4)}
