"""Integración de los dos bucles (fase 5): fitness de una arquitectura.

    palabra → red → AG real (fitness = rendimiento medio en las pistas de
    entrenamiento) → mejor individuo en validación → R = su rendimiento en
    validación → f = α·R/2 − (1−α)·Ca/Ct

La semilla del AG interno se deriva de la palabra: el fitness de una
arquitectura es determinista y basta calcularlo una vez (caché). Para reducir
el ruido de un solo entrenamiento, R puede ser la media de varios
entrenamientos con semillas distintas (n_trainings).
"""
import os
import pickle
import time
import zlib
from functools import lru_cache
from pathlib import Path

import numpy as np

from src.ga import RealGA
from src.game import evaluate_batch, load_track, simulate
from src.nn import BatchNetwork, Network, word_to_str


def max_connections(n_inputs, n_outputs, max_depth, ambiguous=True):
    """Ct: máximo de conexiones de una red cuyo árbol de derivación no supera max_depth.

    Una capa cuya hoja `H ::= F N` está a profundidad P tiene como mucho
    max_depth − P − 1 neuronas (N ::= n N encadena una neurona por nivel), y las
    conexiones crecen con el ancho, así que cada capa toma su ancho máximo y se
    busca la mejor forma del árbol de capas.
    """
    D = max_depth
    width = lambda P: D - P - 1  # noqa: E731
    if not ambiguous:  # depurada: la capa j cuelga de la H a profundidad j
        best = 0
        for m in range(1, D - 1):
            w = [width(j) for j in range(1, m + 1)]
            if w[-1] < 1:
                break
            best = max(best, n_inputs * w[0] + sum(a * b for a, b in zip(w, w[1:])) + w[-1] * n_outputs)
        return best

    @lru_cache(None)
    def subtrees(P):
        """Para un H a profundidad P: {(prof. 1.ª hoja, prof. última hoja): máx Σ w_i·w_i+1}."""
        out = {}
        if width(P) >= 1:
            out[(P, P)] = 0
        if width(P + 1) >= 1:
            sub = subtrees(P + 1)
            for (a, b), v1 in sub.items():
                for (c, d), v2 in sub.items():
                    v = v1 + v2 + width(b) * width(c)
                    out[(a, d)] = max(out.get((a, d), -1), v)
        return out

    return max(n_inputs * width(a) + v + width(d) * n_outputs for (a, d), v in subtrees(1).items())


def word_seed(word, seed):
    """Semilla estable (no depende del proceso) a partir de la palabra y la semilla del experimento."""
    return zlib.crc32(" ".join(word).encode()) ^ seed


@lru_cache(None)
def _tracks(names):
    return [load_track(n) for n in names]


def train_architecture(word, train_tracks, val_tracks, ga_params, generations, seed, run=0):
    """Entrena los pesos de una arquitectura con el AG real y devuelve el mejor
    individuo en validación (Tema 4.2, módulo de entrenamiento).

    `val_tracks` es una pista o una lista de pistas; r_val es la media en ellas.
    Además de ese individuo, devuelve las curvas por generación del mejor en
    entrenamiento: su fitness, su validación (media y por pista) y la fracción
    de genes convergidos. `run` distingue entrenamientos repetidos de la misma
    palabra; run = 0 usa la misma semilla que antes de existir este parámetro."""
    t0 = time.perf_counter()
    if isinstance(val_tracks, str):
        val_tracks = [val_tracks]
    train, vals = _tracks(tuple(train_tracks)), _tracks(tuple(val_tracks))
    net = Network(word)

    def population_fitness(pop):  # toda la población a la vez (src/game/batch.py)
        return evaluate_batch(BatchNetwork(word, pop), train, len(pop))

    ga_seed = word_seed(word, seed) if run == 0 else [word_seed(word, seed), run]
    ga = RealGA(net.n_params, None, seed=ga_seed,
                population_fitness=population_fitness, **ga_params)
    best = {"r_val": -np.inf}
    last, scores = None, None
    val_curve = []
    for g in range(generations + 1):
        if g:
            ga.step()
        w, f_train = ga.best
        if last is None or not np.array_equal(w, last):  # si no cambia el mejor, misma validación
            last = w
            net.set_weights(w)
            scores = [simulate(net, v)[0] for v in vals]
            if np.mean(scores) > best["r_val"]:
                best = {"r_val": float(np.mean(scores)), "r_val_tracks": scores, "r_train": f_train,
                        "generation": g, "weights": w}
        val_curve.append(scores)
    best.update(word=word_to_str(word), n_connections=net.n_connections,
                evaluations=ga.evaluations, seconds=round(time.perf_counter() - t0, 1),
                converged=[h["converged_genes"] for h in ga.history],
                best_train=[h["best"] for h in ga.history], val_curve=val_curve,
                doomsdays=ga.doomsdays)
    return best


class ArchitectureFitness:
    """Fitness de una arquitectura (picklable, para evaluar en paralelo).

    f = α·R/2 − (1−α)·Ca/Ct, con R el rendimiento en validación del mejor
    individuo del AG interno (Temas 4.1 y 4.2). Con n_trainings > 1, R es la
    media de ese rendimiento en n_trainings entrenamientos independientes.
    """

    def __init__(self, train_tracks, val_track, ga_params, generations, alpha, ct, seed=0,
                 n_trainings=1):
        self.train_tracks, self.val_track = list(train_tracks), val_track
        self.ga_params, self.generations = ga_params, generations
        self.alpha, self.ct, self.seed = alpha, ct, seed
        self.n_trainings = n_trainings

    def score(self, r_val, n_connections):
        return self.alpha * r_val / 2 - (1 - self.alpha) * n_connections / self.ct

    def jobs(self, word):
        """Entrenamientos que hacen falta para puntuar `word` (se pueden repartir entre procesos)."""
        return [(word, run) for run in range(self.n_trainings)]

    def train(self, job):
        word, run = job
        return train_architecture(word, self.train_tracks, self.val_track, self.ga_params,
                                  self.generations, self.seed, run)

    def combine(self, runs):
        """Junta los entrenamientos de una palabra: R es la media; los pesos, los del mejor."""
        r_vals = [r["r_val"] for r in runs]
        best = runs[int(np.argmax(r_vals))]
        res = dict(best, r_val=float(np.mean(r_vals)), r_val_std=float(np.std(r_vals)),
                   r_val_runs=[round(v, 4) for v in r_vals],
                   r_train=float(np.mean([r["r_train"] for r in runs])),
                   evaluations=sum(r["evaluations"] for r in runs),
                   seconds=round(sum(r["seconds"] for r in runs), 1))
        res["fitness"] = self.score(res["r_val"], res["n_connections"])
        return res

    def __call__(self, word):
        return self.combine([self.train(job) for job in self.jobs(word)])


class CachedEvaluator:
    """Evalúa poblaciones de palabras: solo entrena las arquitecturas que no ha
    visto nunca (en paralelo con `map_fn`) y recuerda todos los resultados.
    Si arch_fitness reparte cada palabra en varios entrenamientos (jobs/train/
    combine), se reparten todos los entrenamientos entre los procesos."""

    def __init__(self, arch_fitness, map_fn=map, on_new=None):
        self.arch_fitness, self.map_fn, self.on_new = arch_fitness, map_fn, on_new
        self.cache = {}
        self.hits = self.trained = 0
        self.seen = {}  # palabras evaluadas por este evaluador (en orden), aunque vengan de la caché

    def __call__(self, words):
        keys = [" ".join(w) for w in words]
        self.seen.update(dict.fromkeys(keys))
        new = list(dict.fromkeys(k for k in keys if k not in self.cache))
        if hasattr(self.arch_fitness, "jobs"):
            jobs = [[job for job in self.arch_fitness.jobs(k.split())] for k in new]
            done = iter(list(self.map_fn(self.arch_fitness.train, [j for js in jobs for j in js])))
            results = [self.arch_fitness.combine([next(done) for _ in js]) for js in jobs]
        else:
            results = self.map_fn(self.arch_fitness, [k.split() for k in new])
        for key, res in zip(new, results):
            self.cache[key] = res
            if self.on_new:
                self.on_new(res)
        self.trained += len(new)
        self.hits += len(keys) - len(new)
        return np.array([self.cache[k]["fitness"] for k in keys])


def _train_job(args):
    """Un entrenamiento (para Pool.imap_unordered): devuelve la clave, el run y el resultado."""
    arch_fitness, key, run = args
    return key, run, arch_fitness.train((key.split(), run))


class PersistentEvaluator:
    """Como CachedEvaluator, pero la caché es de entrenamientos (palabra, run) y
    cada uno se guarda en disco (`store_dir`, un .pkl por entrenamiento) en
    cuanto termina. Si la ejecución se interrumpe, al relanzarla se cargan los
    entrenamientos guardados y solo se hacen los que faltan.
    `pool` es un multiprocessing.Pool (o None para entrenar en este proceso)."""

    def __init__(self, arch_fitness, store_dir, pool=None, on_new=None):
        self.arch_fitness, self.pool, self.on_new = arch_fitness, pool, on_new
        self.store = Path(store_dir)
        self.store.mkdir(parents=True, exist_ok=True)
        self.trainings = {}
        for f in self.store.glob("*.pkl"):
            r = pickle.loads(f.read_bytes())
            self.trainings[(r["_key"], r["_run"])] = r
        self.cache = {}
        self.hits = self.trained = self.trainings_done = 0
        self.seen = {}

    def _path(self, key, run):
        return self.store / f"{word_to_str(key.split()).replace(' ', '_')}__run{run}.pkl"

    def add_training(self, key, run, res):
        """Guarda un entrenamiento (escritura atómica: archivo temporal y renombrado)."""
        res = dict(res, _key=key, _run=run)
        path = self._path(key, run)
        tmp = path.with_suffix(".tmp")
        tmp.write_bytes(pickle.dumps(res))
        os.replace(tmp, path)
        self.trainings[(key, run)] = res

    def __call__(self, words):
        keys = [" ".join(w) for w in words]
        self.seen.update(dict.fromkeys(keys))
        new = list(dict.fromkeys(k for k in keys if k not in self.cache))
        runs = {k: [run for _, run in self.arch_fitness.jobs(k.split())] for k in new}
        pending = [(self.arch_fitness, k, run) for k in new for run in runs[k] if (k, run) not in self.trainings]
        results = (self.pool.imap_unordered(_train_job, pending) if self.pool
                   else (_train_job(p) for p in pending))
        for key, run, res in results:
            self.add_training(key, run, res)
            self.trainings_done += 1
        for k in new:
            res = self.arch_fitness.combine([self.trainings[(k, run)] for run in runs[k]])
            self.cache[k] = res
            if self.on_new:
                self.on_new(res)
        self.trained += len(new)
        self.hits += len(keys) - len(new)
        return np.array([self.cache[k]["fitness"] for k in keys])
