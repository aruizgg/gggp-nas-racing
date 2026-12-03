"""Entrena con el AG real los pesos de una arquitectura fija (fase 3).

Uso: python scripts/train_fixed.py configs/ga_red_fija.json [--watch] [--seed N]

--seed N sustituye la semilla de la configuración y añade _sN al nombre del experimento.

Con --watch se abre una ventana de pygame y, en cada generación, se ve a todos
los individuos evaluados conduciendo a la vez en las pistas de entrenamiento
(los resultados son idénticos a los de la ejecución sin gráficos). Los
resultados van entonces a una carpeta con sufijo _visor.

En cada generación se mide el mejor individuo en la pista de validación
(columna `val` de log.csv); la de test solo se usa al final.

Guarda en experiments/AAAA-MM-DD_<nombre>/: config.json, log.csv, best.json y
plots/ (convergencia y trayectorias del mejor individuo). notas.md se escribe a mano.
"""
import csv
import datetime
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from plot_track import draw_track  # noqa: E402
from src.ga import RealGA  # noqa: E402
from src.game import evaluate, evaluate_batch, load_track, simulate, simulate_population  # noqa: E402
from src.game.controllers import make_rule_controller  # noqa: E402
from src.nn import BatchNetwork, Network, str_to_word, word_to_str  # noqa: E402

BEST, MEAN, VAL, REF, INK, MUTED = "#2a78d6", "#eb6834", "#1baf7a", "#8a8984", "#0b0b0b", "#52514e"


def track_results(controller, tracks):
    out = {}
    for t in tracks:
        f, info = simulate(controller, t)
        out[t.name] = {"fitness": round(f, 4), "progress": round(info["progress"], 4),
                       "finished": info["finished"], "crashed": info["crashed"],
                       "steps": info["steps"]}
    return out


def plot_convergence(history, ref, path):
    gens = [h["generation"] for h in history]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(gens, [h["best"] for h in history], color=BEST, lw=2, label="Mejor")
    ax.plot(gens, [h["mean"] for h in history], color=MEAN, lw=2, label="Media")
    if "val" in history[0]:
        ax.plot(gens, [h["val"] for h in history], color=VAL, lw=2, label="Mejor, en validación")
    ax.axhline(ref, color=REF, lw=1.5, ls="--")
    ax.text(gens[0], ref, "controlador a mano (entrenamiento)", color=MUTED, va="bottom", ha="left", fontsize=9)
    ax.set_xlabel("Generación", color=MUTED)
    ax.set_ylabel("Fitness", color=MUTED)
    ax.grid(axis="y", color="#e6e5e1", lw=0.8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(path.with_suffix(f".{ext}"), dpi=150)
    plt.close(fig)


def plot_trajectories(controller, tracks, results, path):
    fig, axes = plt.subplots(1, len(tracks), figsize=(4.5 * len(tracks), 4.5))
    for ax, t in zip(axes, tracks):
        _, info = simulate(controller, t, record=True)
        r = results[t.name]
        state = "termina" if r["finished"] else ("choca" if r["crashed"] else "se para")
        draw_track(ax, t, info["trajectory"],
                   f"{t.name}\nprogreso {r['progress']:.0%}, {state}, f = {r['fitness']:.3f}")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(path.with_suffix(f".{ext}"), dpi=150)
    plt.close(fig)


def main(config_path, watch=False, seed=None):
    cfg = json.loads(Path(config_path).read_text(encoding="utf-8"))
    if seed is not None:
        cfg["seed"], cfg["name"] = seed, f"{cfg['name']}_s{seed}"
    suffix = "_visor" if watch else ""
    out = ROOT / "experiments" / f"{datetime.date.today():%Y-%m-%d}_{cfg['name']}{suffix}"
    if out.exists():
        sys.exit(f"Ya existe {out}: cambia 'name' en la configuración para no sobrescribirlo.")
    (out / "plots").mkdir(parents=True)
    (out / "config.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")

    train = [load_track(n) for n in cfg["train_tracks"]]
    val = load_track(cfg["val_track"])
    test = load_track(cfg["test_track"])
    net = Network(str_to_word(cfg["word"]))

    def population_fitness(pop):  # toda la población a la vez (src/game/batch.py)
        return evaluate_batch(BatchNetwork(net.word, pop), train, len(pop))

    rule = make_rule_controller()
    ref_train = evaluate(rule, train)
    print(f"Red {word_to_str(net.word)}: {net.n_params} parámetros, {net.n_connections} conexiones")
    print(f"Controlador a mano: fitness entrenamiento {ref_train:.4f}")

    viewer = None
    if watch:  # con visor: misma simulación coche a coche, dibujando cada paso
        from src.game.render import PopulationRenderer
        viewer = PopulationRenderer(train)

        def population_fitness(pop):
            nets = [Network(net.word).set_weights(w) for w in pop]
            return simulate_population(nets, train, on_step=viewer).mean(axis=1)

        def show(gen, prev):
            stats = "" if prev is None else (
                f"Generación {gen - 1}:  mejor {prev['best']:.3f}   media {prev['mean']:.3f}   "
                f"validación {prev['val']:.3f}   genes convergidos {prev['converged_genes']:.0%}"
                f"   ·   controlador a mano {ref_train:.3f}")
            viewer.start_generation({"title": f"{word_to_str(net.word)}   ·   generación {gen}"
                                     f" de {cfg['generations']}", "stats": stats})
        show(0, None)

    t0 = time.perf_counter()
    ga = RealGA(net.n_params, None, seed=cfg["seed"], population_fitness=population_fitness, **cfg["ga"])
    best_val = {"val": -np.inf}

    def add_val(stats):
        """Mide el mejor individuo actual en validación y guarda el mejor visto."""
        w, _ = ga.best
        net.set_weights(w)
        stats["val"] = simulate(net, val)[0]
        if stats["val"] > best_val["val"]:
            best_val.update(val=stats["val"], generation=stats["generation"], weights=w)
        return stats

    add_val(ga.history[0])
    with open(out / "log.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(ga.history[0]))
        writer.writeheader()
        writer.writerow(ga.history[0])
        for _ in range(cfg["generations"]):
            if viewer:
                if viewer.quit:
                    print("Detenido desde el visor.")
                    break
                show(ga.generation + 1, ga.history[-1])
            stats = add_val(ga.step())
            writer.writerow(stats)
            f.flush()
            print(f"gen {stats['generation']:3d}  mejor {stats['best']:.4f}  media {stats['mean']:.4f}"
                  f"  val {stats['val']:.4f}  genes conv. {stats['converged_genes']:.0%}  ({stats['seconds']:.1f} s)", flush=True)
    weights, best_fit = ga.best
    elapsed = time.perf_counter() - t0
    if viewer:
        viewer.close()

    # Evaluación final. El resultado del entrenamiento es el mejor individuo en
    # validación; el mejor de la última generación se guarda solo como referencia.
    all_tracks = train + [val, test]
    rule_results = track_results(rule, all_tracks)
    net_last = Network(net.word).set_weights(weights)
    results_last = track_results(net_last, all_tracks)
    net.set_weights(best_val["weights"])
    results = track_results(net, all_tracks)
    best = {
        "word": word_to_str(net.word), "tokens": net.word,
        "n_params": net.n_params, "n_connections": net.n_connections,
        "selected_by": "validation", "generation": best_val["generation"],
        "fitness_train": float(np.mean([results[t.name]["fitness"] for t in train])),
        "fitness_val": results[val.name]["fitness"],
        "fitness_test": results[test.name]["fitness"],
        "per_track": results, "weights": best_val["weights"].tolist(),
        "last_generation": {
            "generation": ga.generation, "fitness_train": best_fit,
            "fitness_val": results_last[val.name]["fitness"],
            "fitness_test": results_last[test.name]["fitness"],
            "per_track": results_last, "weights": weights.tolist(),
        },
        "reference_rule_controller": {"fitness_train": ref_train, "per_track": rule_results},
        "generations_run": ga.generation,
        "evaluations": ga.evaluations, "seconds": round(elapsed, 1),
    }
    (out / "best.json").write_text(json.dumps(best, indent=2, ensure_ascii=False), encoding="utf-8")

    plot_convergence(ga.history, ref_train, out / "plots" / "convergencia_fitness")
    plot_trajectories(net, all_tracks, results, out / "plots" / "trayectorias_mejor")
    plot_trajectories(net_last, all_tracks, results_last, out / "plots" / "trayectorias_ultima_generacion")
    print(f"Hecho en {elapsed / 60:.1f} min. Resultados en {out}")


if __name__ == "__main__":
    argv = sys.argv[1:]
    seed = int(argv.pop(argv.index("--seed") + 1)) if "--seed" in argv else None
    args = [a for a in argv if not a.startswith("--")]
    main(args[0] if args else ROOT / "configs" / "ga_red_fija.json", watch="--watch" in argv, seed=seed)
