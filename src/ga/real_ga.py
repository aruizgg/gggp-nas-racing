"""Algoritmo genético con codificación real (maximiza `fitness_fn`).

Operadores (justificación en docs/DECISIONES.md). Los valores por defecto son
los del AG usado desde la fase 3; el resto son las variantes de E6:
  - selección: torneo de tamaño k | ruleta (universal estocástico)      (Tema 2.1)
  - cruce con probabilidad pc: BLX-α (α = 0 es el cruce plano) |
    morfológico (MMX, 3 padres)                                         (Tema 2.2)
  - mutación por modificación: + N(0, σ) con prob. pm por gen; pm fija
    o dinámica (crece de pm_min a pm a medida que la población converge) (Tema 2.1)
  - reemplazo: elitista (μ+λ) | estacionario (los λ = Tg·μ hijos sustituyen
    a los peores) | generacional con 1 élite | elitista con juicio final
    (si converge, se conserva el mejor 10 % y el resto se regenera)     (Tema 2.2)

El AG se puede pausar y reanudar: todo su estado vive en el objeto y cada
llamada a `step()` avanza una generación.
"""
import time

import numpy as np

SELECTIONS = ("tournament", "roulette")
CROSSOVERS = ("blx", "mmx")
PM_SCHEDULES = ("static", "dynamic")
REPLACEMENTS = ("elitist", "steady", "generational", "doomsday")

# Función de exploración/explotación del cruce morfológico (Tema 2.2):
# φ(0) = a, φ(c⁻) = b, φ(c⁺) = 0, φ(1) = d, lineal a trozos.
MMX_A, MMX_B, MMX_C, MMX_D = -0.001, -0.133, 0.54, 0.226


def mmx_phi(g):
    """φ(g): negativa (ensancha el intervalo) si el gen converge, positiva (lo estrecha) si está disperso."""
    g = np.asarray(g, dtype=float)
    return np.where(g <= MMX_C, MMX_A + (MMX_B - MMX_A) * g / MMX_C, MMX_D * (g - MMX_C) / (1 - MMX_C))


class RealGA:
    def __init__(self, n_genes, fitness_fn, pop_size=50, tournament_k=3, blx_alpha=0.5,
                 pc=1.0, pm=0.05, sigma=0.1, init_range=1.0, seed=0, map_fn=map,
                 population_fitness=None, selection="tournament", crossover="blx",
                 pm_schedule="static", pm_min=0.01, replacement="elitist", tg=0.2,
                 doomsday_threshold=0.9, doomsday_keep=0.1):
        for name, value, options in [("selection", selection, SELECTIONS), ("crossover", crossover, CROSSOVERS),
                                     ("pm_schedule", pm_schedule, PM_SCHEDULES),
                                     ("replacement", replacement, REPLACEMENTS)]:
            if value not in options:
                raise ValueError(f"{name} = {value!r}: debe ser uno de {options}")
        self.n_genes = n_genes
        self.fitness_fn = fitness_fn
        # Alternativa a fitness_fn: evalúa una matriz de individuos de una vez
        # (p. ej. todos los coches a la vez para verlos en pantalla).
        self.population_fitness = population_fitness
        self.pop_size = pop_size
        self.k = tournament_k
        self.alpha = blx_alpha
        self.pc = pc
        self.pm = pm
        self.pm_min = pm_min
        self.sigma = sigma
        self.init_range = init_range
        self.selection, self.crossover = selection, crossover
        self.pm_schedule, self.replacement = pm_schedule, replacement
        self.doomsday_threshold, self.doomsday_keep = doomsday_threshold, doomsday_keep
        self.map_fn = map_fn          # se puede cambiar por Pool.map para paralelizar
        self.rng = np.random.default_rng(seed)
        # λ: hijos por generación.
        self.n_children = {"steady": max(2, int(round(tg * pop_size))),
                           "generational": pop_size - 1}.get(replacement, pop_size)
        self.doomsdays = 0

        # Población inicial aleatoria uniforme en [-init_range, init_range].
        self.pop = self._random(pop_size)
        self.fit = self._evaluate(self.pop)
        self.evaluations = pop_size
        self.generation = 0
        self._sort()
        self.history = [self._stats(0.0)]

    # --- operadores ---------------------------------------------------------
    def _random(self, n):
        return self.rng.uniform(-self.init_range, self.init_range, size=(n, self.n_genes))

    def _evaluate(self, pop):
        if self.population_fitness is not None:
            return np.asarray(self.population_fitness(pop), dtype=float)
        return np.array(list(self.map_fn(self.fitness_fn, pop)), dtype=float)

    def _select(self, n):
        return self._tournament(n) if self.selection == "tournament" else self._roulette(n)

    def _tournament(self, n):
        """Índices de n padres, cada uno el mejor de k individuos al azar (sin repetición)."""
        cand = np.array([self.rng.choice(self.pop_size, self.k, replace=False) for _ in range(n)])
        return cand[np.arange(n), np.argmax(self.fit[cand], axis=1)]

    def _roulette(self, n):
        """Universal estocástico: n marcadores equiespaciados sobre sectores proporcionales
        al fitness. El fitness se desplaza para que el peor tenga un sector mínimo (puede
        ser negativo). Los elegidos se barajan para formar las parejas al azar."""
        f = self.fit - self.fit.min()
        f = f + max(1e-3 * f.max(), 1e-12)
        edges = np.cumsum(f / f.sum())
        marks = (self.rng.random() + np.arange(n)) / n
        idx = np.minimum(np.searchsorted(edges, marks), self.pop_size - 1)
        return self.rng.permutation(idx)

    def _blx(self, a, b):
        """BLX-α: hijo uniforme en [min − α·I, max + α·I] y su simétrico respecto al centro."""
        lo, hi = np.minimum(a, b), np.maximum(a, b)
        d = self.alpha * (hi - lo)
        o1 = self.rng.uniform(lo - d, hi + d)
        o2 = lo + hi - o1
        return o1, o2

    def _mmx(self, parents):
        """Cruce morfológico con n = 3 padres. Los genes se normalizan a [0, 1] con el
        mínimo y el máximo de la población en ese gen; la diversidad g es el gradiente
        morfológico (máx − mín de los padres) y el intervalo es [mín + φ(g), máx − φ(g)]."""
        scale = np.maximum(self.pop.max(axis=0) - self.pop.min(axis=0), 1e-12)
        lo, hi = parents.min(axis=0), parents.max(axis=0)
        phi = mmx_phi((hi - lo) / scale) * scale
        a, b = lo + phi, hi - phi
        o1 = self.rng.uniform(np.minimum(a, b), np.maximum(a, b))
        o2 = lo + hi - o1
        return o1, o2

    def _current_pm(self):
        if self.pm_schedule == "static":
            return self.pm
        return self.pm_min + (self.pm - self.pm_min) * self.converged_fraction()

    def _mutate(self, children):
        mask = self.rng.random(children.shape) < self._current_pm()
        return children + mask * self.rng.normal(0.0, self.sigma, children.shape)

    def _sort(self):
        order = np.argsort(-self.fit, kind="stable")
        self.pop, self.fit = self.pop[order], self.fit[order]

    def _offspring(self, n):
        n_parents = 3 if self.crossover == "mmx" else 2
        n_groups = (n + 1) // 2
        groups = self._select(n_parents * n_groups).reshape(n_groups, n_parents)
        children = []
        for g in groups:
            if self.rng.random() < self.pc:
                children += self._mmx(self.pop[g]) if self.crossover == "mmx" else self._blx(*self.pop[g])
            else:
                children += [self.pop[g[0]].copy(), self.pop[g[1]].copy()]
        return self._mutate(np.array(children[:n]))

    # --- bucle --------------------------------------------------------------
    def step(self):
        """Avanza una generación: selección, cruce, mutación, evaluación y reemplazo."""
        t0 = time.perf_counter()
        children = self._offspring(self.n_children)
        child_fit = self._evaluate(children)
        self.evaluations += len(children)

        if self.replacement == "steady":
            # Los λ hijos sustituyen a los λ peores (Tg = λ/μ).
            keep = self.pop_size - len(children)
            self.pop = np.vstack([self.pop[:keep], children])
            self.fit = np.concatenate([self.fit[:keep], child_fit])
        elif self.replacement == "generational":
            # Toda la descendencia sustituye a los padres salvo al mejor.
            self.pop = np.vstack([self.pop[:1], children])
            self.fit = np.concatenate([self.fit[:1], child_fit])
        else:
            # Elitista (μ+λ): sobreviven los pop_size mejores de padres + hijos.
            self.pop = np.vstack([self.pop, children])
            self.fit = np.concatenate([self.fit, child_fit])
            self._sort()
            self.pop, self.fit = self.pop[:self.pop_size], self.fit[:self.pop_size]
            if self.replacement == "doomsday" and self.converged_fraction() >= self.doomsday_threshold:
                self._doomsday()
        self._sort()

        self.generation += 1
        self.history.append(self._stats(time.perf_counter() - t0))
        return self.history[-1]

    def _doomsday(self):
        """Juicio final: se conserva el mejor 10 % y el resto se regenera al azar."""
        keep = max(1, int(round(self.doomsday_keep * self.pop_size)))
        new = self._random(self.pop_size - keep)
        self.pop = np.vstack([self.pop[:keep], new])
        self.fit = np.concatenate([self.fit[:keep], self._evaluate(new)])
        self.evaluations += len(new)
        self.doomsdays += 1

    def run(self, n_generations, callback=None):
        for _ in range(n_generations):
            stats = self.step()
            if callback:
                callback(stats)
        return self.best

    @property
    def best(self):
        return self.pop[0].copy(), float(self.fit[0])

    def converged_fraction(self, tol=0.05, share=0.95):
        """Fracción de genes convergidos (Tema 1): un gen converge cuando al menos el
        95 % de la población tiene un valor parecido. "Parecido" = a menos de
        tol·(anchura del rango inicial) de la mediana del gen."""
        width = 2 * self.init_range
        close = np.abs(self.pop - np.median(self.pop, axis=0)) <= tol * width
        return float(np.mean(close.mean(axis=0) >= share))

    def _stats(self, seconds):
        return {"generation": self.generation, "evaluations": self.evaluations,
                "best": float(self.fit[0]), "mean": float(self.fit.mean()),
                "std": float(self.fit.std()), "converged_genes": self.converged_fraction(),
                "doomsdays": self.doomsdays, "seconds": round(seconds, 3)}
