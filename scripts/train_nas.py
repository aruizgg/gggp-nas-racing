"""Búsqueda de arquitecturas (fase 5): PGGG (bucle externo) + AG real (bucle interno).

Uso: python scripts/train_nas.py configs/nas.json [--watch]

Cada arquitectura nueva se entrena con el AG real en un proceso aparte
(`workers` a la vez) y se puntúa con f = α·R/2 − (1−α)·Ca/Ct, con R el
rendimiento en validación. Las arquitecturas repetidas no se reentrenan
(caché; el AG interno usa una semilla derivada de la palabra). No se evalúa
en test: la evaluación final se hace aparte, una sola vez, al final del proyecto.

Con --watch, tras cada generación se ve a la mejor arquitectura hasta el
momento conduciendo en la pista de validación.

Guarda en experiments/AAAA-MM-DD_<nombre>/: config.json, log.csv (por
generación de la PGGG), archs.csv (todas las arquitecturas entrenadas),
best.json y plots/.
"""
import csv
import datetime
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from train_fixed import plot_trajectories, track_results  # noqa: E402
from src.game import RacingEnv, load_track, simulate_population  # noqa: E402
from src.game.controllers import make_rule_controller  # noqa: E402
from src.gggp import PGGG, Grammar  # noqa: E402
from src.nas import ArchitectureFitness, CachedEvaluator, PersistentEvaluator, max_connections  # noqa: E402
from src.nn import Network, str_to_word  # noqa: E402

BEST, MEAN, MUTED, GRID = "#2a78d6", "#eb6834", "#52514e", "#e6e5e1"
ARCH_FIELDS = ["pggg_generation", "word", "n_connections", "r_train", "r_val", "r_val_std", "r_val_runs",
               "fitness", "generation", "evaluations", "seconds"]


def style(ax, title, xlabel):
    ax.set_title(title, loc="left", fontsize=10, color=MUTED)
    ax.set_xlabel(xlabel, color=MUTED)
    ax.grid(axis="y", color=GRID, lw=0.8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def save(fig, path):
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(path.with_suffix(f".{ext}"), dpi=150)
    plt.close(fig)


def plot_search(history, archs, best_word, out):
    gens = [h["generation"] for h in history]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(gens, [h["best"] for h in history], color=BEST, lw=2, label="Mejor")
    ax.plot(gens, [h["mean"] for h in history], color=MEAN, lw=2, label="Media")
    ax.legend(frameon=False, loc="lower right")
    style(ax, "Fitness de la arquitectura  f = α·R/2 − (1−α)·Ca/Ct", "Generación de la PGGG")
    save(fig, out / "convergencia_pggg")

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(gens, [h["best_connections"] for h in history], color=BEST, lw=2, label="Mejor arquitectura")
    ax.plot(gens, [h["mean_connections"] for h in history], color=MEAN, lw=2, label="Media de la población")
    ax.legend(frameon=False)
    style(ax, "Tamaño de las redes (nº de conexiones)", "Generación de la PGGG")
    save(fig, out / "tamano_redes")

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ca = [a["n_connections"] for a in archs]
    r = [a["r_val"] for a in archs]
    ax.scatter(ca, r, s=18, color=MEAN, alpha=0.6, lw=0, label="Arquitecturas entrenadas")
    b = next(a for a in archs if a["word"] == best_word)
    ax.scatter([b["n_connections"]], [b["r_val"]], s=60, color=BEST, zorder=3, label="Mejor")
    ax.annotate(best_word, (b["n_connections"], b["r_val"]), textcoords="offset points",
                xytext=(6, -14), fontsize=8, color=MUTED)
    ax.set_ylabel("R en validación", color=MUTED)
    ax.legend(frameon=False, loc="center right")
    style(ax, "Tamaño frente a rendimiento", "Nº de conexiones (Ca)")
    save(fig, out / "tamano_vs_rendimiento")


def main(config_path, watch=False, shared_cache=None, out_dir=None):
    """Una ejecución de la NAS. Con shared_cache (dict palabra → resultado), las
    arquitecturas ya entrenadas en otras ejecuciones no se reentrenan: su R es el
    mismo, porque la semilla del AG interno se deriva de la palabra y de `seed`.
    Devuelve el resumen (best.json) y la lista de arquitecturas vistas."""
    cfg = config_path if isinstance(config_path, dict) else \
        json.loads(Path(config_path).read_text(encoding="utf-8"))
    out = Path(out_dir) if out_dir else ROOT / "experiments" / f"{datetime.date.today():%Y-%m-%d}_{cfg['name']}"
    if out.exists():
        sys.exit(f"Ya existe {out}: cambia 'name' en la configuración para no sobrescribirlo.")
    (out / "plots").mkdir(parents=True)

    train = [load_track(n) for n in cfg["train_tracks"]]
    vals = [load_track(n) for n in cfg["val_tracks"]]
    env = RacingEnv(train[0])
    n_in, n_out = env.obs_size, env.action_size
    ambiguous = cfg["grammar"] == "ambigua"
    grammar = Grammar(n_in, n_out, cfg["activations"], ambiguous=ambiguous)
    ct = max_connections(n_in, n_out, cfg["pggg"]["max_depth"], ambiguous=ambiguous)
    cfg["computed"] = {"n_inputs": n_in, "n_outputs": n_out, "ct": ct}
    (out / "config.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"I = {n_in}, O = {n_out}, gramática {grammar.variant()}, D = {cfg['pggg']['max_depth']}, Ct = {ct}")

    arch_fitness = ArchitectureFitness(cfg["train_tracks"], cfg["val_tracks"], cfg["inner_ga"]["params"],
                                       cfg["inner_ga"]["generations"], cfg["alpha"], ct, cfg["seed"],
                                       cfg["inner_ga"].get("trainings", 1))
    archs, state = [], {"generation": 0}
    arch_file = open(out / "archs.csv", "w", newline="", encoding="utf-8")
    arch_writer = csv.DictWriter(arch_file, fieldnames=ARCH_FIELDS, extrasaction="ignore")
    arch_writer.writeheader()

    def on_new(res):
        res["pggg_generation"] = state["generation"]
        archs.append(res)
        arch_writer.writerow(res)
        arch_file.flush()

    viewer = None
    if watch:
        from src.game.render import PopulationRenderer
        viewer = PopulationRenderer(vals[:1], panel=720)

    pool = Pool(cfg["workers"]) if cfg["workers"] > 1 else None
    map_fn = (lambda f, xs: pool.map(f, xs, chunksize=1)) if pool else map
    if cfg.get("store_dir"):  # cada entrenamiento se guarda en disco: la ejecución se puede reanudar
        evaluator = PersistentEvaluator(arch_fitness, ROOT / cfg["store_dir"], pool, on_new)
        print(f"Entrenamientos ya guardados en {cfg['store_dir']}: {len(evaluator.trainings)}", flush=True)
    else:
        evaluator = CachedEvaluator(arch_fitness, map_fn, on_new)
        if shared_cache is not None:
            evaluator.cache = shared_cache

    t0 = time.perf_counter()
    log_file = open(out / "log.csv", "w", newline="", encoding="utf-8")
    writer = None
    try:
        # pggg_seed solo cambia el camino de la PGGG; seed fija los entrenamientos (R de cada palabra).
        alg = PGGG(grammar, None, seed=cfg.get("pggg_seed", cfg["seed"]), population_fitness=evaluator, **cfg["pggg"])
        while True:
            h = alg.history[-1]
            best = evaluator.cache[" ".join(alg.pop[0].word())]
            words = [" ".join(t.word()) for t in alg.pop]
            h.update(best_connections=best["n_connections"], best_r_val=best["r_val"],
                     best_r_train=best["r_train"],
                     mean_connections=float(np.mean([evaluator.cache[w]["n_connections"] for w in words])),
                     trained_total=evaluator.trained, cache_hits_total=evaluator.hits,
                     elapsed_min=round((time.perf_counter() - t0) / 60, 2))
            if writer is None:
                writer = csv.DictWriter(log_file, fieldnames=list(h))
                writer.writeheader()
            writer.writerow(h)
            log_file.flush()
            print(f"gen {h['generation']:2d}  mejor {h['best']:.4f} ({h['best_word']}, Ca {h['best_connections']},"
                  f" R val {h['best_r_val']:.3f})  media {h['mean']:.4f}  distintas {h['distinct']:.0%}"
                  f"  entrenadas {evaluator.trained}  caché {evaluator.hits}  {h['elapsed_min']:.1f} min",
                  flush=True)
            if viewer:
                show_best(viewer, best, vals[0], h, cfg)
                if viewer.quit:
                    print("Detenido desde el visor.")
                    break
            if alg.generation >= cfg["generations"]:
                break
            state["generation"] = alg.generation + 1
            alg.step()
    finally:
        log_file.close()
        arch_file.close()
        if pool:
            pool.close()
            pool.join()
    search_min = (time.perf_counter() - t0) / 60

    # Mejor arquitectura de la búsqueda, con los pesos de su entrenamiento (sin test).
    best_word = alg.pop[0].word()
    search_best = evaluator.cache[" ".join(best_word)]
    net = Network(best_word).set_weights(search_best["weights"])
    results = track_results(net, train + vals)
    seen = [evaluator.cache[k] for k in evaluator.seen]  # vistas en esta ejecución (entrenadas o de la caché)
    with open(out / "vistas.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["word", "n_connections", "r_val", "fitness"], extrasaction="ignore")
        w.writeheader()
        w.writerows(sorted(seen, key=lambda a: -a["fitness"]))
    summary = {
        "word": search_best["word"], "n_connections": search_best["n_connections"], "n_params": net.n_params,
        "ct": ct, "alpha": cfg["alpha"], "pggg_seed": cfg.get("pggg_seed", cfg["seed"]),
        "search": {k: search_best[k] for k in ("fitness", "r_train", "r_val", "r_val_tracks", "generation")},
        "per_track": results, "weights": search_best["weights"].tolist(),
        "top": [{k: a[k] for k in ("word", "n_connections", "r_val", "fitness")}
                for a in sorted(seen, key=lambda a: -a["fitness"])[:10]],
        "pggg_generations": alg.generation, "architectures_seen": len(seen),
        "architectures_trained": evaluator.trained, "cache_hits": evaluator.hits,
        "search_minutes": round(search_min, 1),
    }
    (out / "best.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=float),
                                   encoding="utf-8")

    plot_search(alg.history, seen, search_best["word"], out / "plots")
    plot_trajectories(net, train + vals, results, out / "plots" / "trayectorias_mejor")
    if viewer:
        viewer.close()
    print(f"Mejor: {search_best['word']}  (Ca {search_best['n_connections']}, R val {search_best['r_val']:.3f},"
          f" f {search_best['fitness']:.4f}). Entrenadas {evaluator.trained}, caché {evaluator.hits}."
          f" Búsqueda {search_min:.1f} min. Resultados en {out}")
    return summary, seen


def show_best(viewer, best, val, h, cfg):
    """Muestra a la mejor arquitectura hasta el momento conduciendo en validación."""
    viewer.start_generation({
        "title": f"PGGG generación {h['generation']} de {cfg['generations']}   ·   mejor: {best['word']}",
        "stats": f"f = {h['best']:.3f}   R val = {best['r_val']:.3f}   Ca = {best['n_connections']}"
                 f"   ·   media f = {h['mean']:.3f}   arquitecturas distintas {h['distinct']:.0%}"})
    net = Network(str_to_word(best["word"])).set_weights(best["weights"])
    simulate_population([net], [val], on_step=viewer)


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    main(args[0] if args else ROOT / "configs" / "nas.json", watch="--watch" in sys.argv)
