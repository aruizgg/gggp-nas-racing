"""Duración del AG y elección del individuo final (fase 3, paso 1).

Entrena las arquitecturas de la configuración con varias semillas durante muchas
generaciones y guarda, por generación, el fitness del mejor en entrenamiento, su
rendimiento en cada pista de validación y la fracción de genes convergidos.
Con esas curvas se compara, para cada número de generaciones G:
  - "mejor_val": el individuo con mejor validación de las generaciones 0..G;
  - "ultima": el mejor en entrenamiento de la generación G.
Si la configuración tiene "checkpoints", se usan esos G (si no, de 25 en 25) y se
compara cada G con el máximo mediante una prueba de permutación pareada por
(arquitectura, semilla) sobre el R_val del individuo elegido por validación.
No se evalúa en test.
Uso: python scripts/ga_duracion.py configs/fase3_duracion.json
"""
import csv
import datetime
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.nas import train_architecture  # noqa: E402
from src.nn import str_to_word  # noqa: E402

FINISH = 1.0  # rendimiento > 1 ⇔ termina la vuelta
COLORS = ["#2a78d6", "#eb6834"]
MUTED, GRID = "#52514e", "#e6e5e1"
N_PERM = 20000


def paired_permutation(a, b, rng):
    """p-valor bilateral de la diferencia media pareada (a - b), cambiando signos al azar."""
    d = np.asarray(a) - np.asarray(b)
    obs = abs(d.mean())
    signs = rng.choice([-1.0, 1.0], size=(N_PERM, d.size))
    return float(((np.abs((signs * d).mean(axis=1)) >= obs - 1e-12).sum() + 1) / (N_PERM + 1))


def run_job(job):
    word_str, seed, cfg = job
    res = train_architecture(str_to_word(word_str), cfg["train_tracks"], cfg["val_tracks"], cfg["ga"]["params"],
                             cfg["ga"]["generations"], seed)
    return {"word": word_str, "seed": seed, "best_train": res["best_train"], "val_curve": res["val_curve"],
            "converged": res["converged"], "seconds": res["seconds"]}


def select(run, G, rule):
    """Rendimiento en validación (por pista) del individuo elegido con G generaciones."""
    curve = np.array(run["val_curve"][:G + 1])
    if rule == "ultima":
        return curve[-1]
    return curve[int(np.argmax(curve.mean(axis=1)))]  # primera generación con la mejor media


def style(ax):
    ax.grid(axis="y", color=GRID, lw=0.8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def plot_curves(runs, words, path):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    for word, color in zip(words, COLORS):
        rs = [r for r in runs if r["word"] == word]
        gens = np.arange(len(rs[0]["best_train"]))
        for key, ax in [("best_train", axes[0]), ("val", axes[1]), ("converged", axes[2])]:
            ys = np.array([np.mean(r["val_curve"], axis=1) if key == "val" else r[key] for r in rs])
            ys = 100 * ys if key == "converged" else ys
            for y in ys:
                ax.plot(gens, y, color=color, lw=0.5, alpha=0.3)
            ax.plot(gens, ys.mean(axis=0), color=color, lw=2.2, label=word)
    for ax, t in zip(axes, ["Mejor en entrenamiento (media de las 4 pistas)",
                            "Ese individuo en validación (media de las 2 pistas)",
                            "Genes convergidos (%)"]):
        ax.set_title(t, loc="left", fontsize=10, color=MUTED)
        ax.set_xlabel("Generación", color=MUTED)
        style(ax)
    axes[0].legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(path.with_suffix(f".{ext}"), dpi=150)
    plt.close(fig)


def plot_rules(table, words, Gs, path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    for word, color in zip(words, COLORS):
        for rule, ls in [("mejor_val", "-"), ("ultima", "--")]:
            rows = [t for t in table if t["word"] == word and t["rule"] == rule]
            axes[0].plot(Gs, [t["r_val_mean"] for t in rows], color=color, ls=ls, lw=2, marker="o", ms=4,
                         label=f"{word}, {rule}")
            axes[1].plot(Gs, [t["finished"] for t in rows], color=color, ls=ls, lw=2, marker="o", ms=4)
    axes[0].set_title("R_val medio del individuo elegido (10 semillas)", loc="left", fontsize=10, color=MUTED)
    axes[1].set_title("Pares (semilla, pista de validación) que terminan, de 20", loc="left", fontsize=10,
                      color=MUTED)
    for ax in axes:
        ax.set_xlabel("Generaciones del AG", color=MUTED)
        style(ax)
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(path.with_suffix(f".{ext}"), dpi=150)
    plt.close(fig)


def main(config_path):
    cfg = json.loads(Path(config_path).read_text(encoding="utf-8"))
    out = ROOT / "experiments" / f"{datetime.date.today():%Y-%m-%d}_{cfg['name']}"
    if out.exists():
        sys.exit(f"Ya existe {out}: cambia 'name' en la configuración para no sobrescribirlo.")
    (out / "plots").mkdir(parents=True)
    (out / "config.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")

    words = cfg["architectures"]
    jobs = [(w, s, cfg) for w in words for s in cfg["seeds"]]
    runs = []
    with Pool(min(cfg["workers"], len(jobs))) as pool:
        for r in pool.imap_unordered(run_job, jobs):
            runs.append(r)
            v = np.array(r["val_curve"]).mean(axis=1)
            print(f"{r['word']:28s} s{r['seed']}: entren. {r['best_train'][-1]:.3f}  val máx {v.max():.3f}"
                  f" (gen. {int(np.argmax(v))})  val última {v[-1]:.3f}  ({r['seconds'] / 60:.1f} min)"
                  f"  [{len(runs)}/{len(jobs)}]", flush=True)
    runs.sort(key=lambda r: (words.index(r["word"]), r["seed"]))

    # Curvas por generación.
    vt = cfg["val_tracks"]
    with open(out / "log.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["word", "seed", "generation", "best_train", "val_mean", *[f"val_{t}" for t in vt], "converged"])
        for r in runs:
            for g, (bt, vc, cv) in enumerate(zip(r["best_train"], r["val_curve"], r["converged"])):
                w.writerow([r["word"], r["seed"], g, bt, np.mean(vc), *vc, cv])

    # Comparación de reglas de elección y número de generaciones.
    G_max = cfg["ga"]["generations"]
    Gs = cfg.get("checkpoints") or [G for G in range(25, G_max + 1, 25)]
    table = []
    for word in words:
        rs = [r for r in runs if r["word"] == word]
        for rule in ("mejor_val", "ultima"):
            for G in Gs:
                chosen = np.array([select(r, G, rule) for r in rs])  # (semillas, pistas)
                table.append({"word": word, "rule": rule, "G": G, "r_val_mean": float(chosen.mean()),
                              "r_val_std": float(chosen.mean(axis=1).std()),
                              "finished": int((chosen > FINISH).sum()), "pairs": chosen.size})
    with open(out / "reglas.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)
    print(f"\n{'arquitectura':28s} {'regla':10s} " + " ".join(f"{G:>11d}" for G in Gs))
    for word in words:
        for rule in ("mejor_val", "ultima"):
            rows = [t for t in table if t["word"] == word and t["rule"] == rule]
            print(f"{word:28s} {rule:10s} " + " ".join(f"{t['r_val_mean']:.3f} {t['finished']:2d}/{t['pairs']}"
                                                     for t in rows))
    # Presupuesto: cada G frente al máximo, ambas redes juntas, pareado por (arquitectura, semilla).
    rng = np.random.default_rng(0)
    per_run = {G: np.array([select(r, G, "mejor_val").mean() for r in runs]) for G in Gs}
    budget = []
    for G in Gs:
        diff = float(per_run[G].mean() - per_run[G_max].mean())
        p = paired_permutation(per_run[G], per_run[G_max], rng) if G != G_max else 1.0
        fin = sum(int((select(r, G, "mejor_val") > FINISH).sum()) for r in runs)
        budget.append({"G": G, "evaluations": cfg["ga"]["params"]["pop_size"] * (G + 1) - G,
                       "r_val_mean": float(per_run[G].mean()), "r_val_std": float(per_run[G].std()),
                       "finished": fin, "pairs": len(runs) * len(vt), "diff_vs_max": diff, "p_vs_max": p})
    with open(out / "presupuesto.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(budget[0]))
        w.writeheader()
        w.writerows(budget)
    print(f"\nPresupuesto (elegido por validación, {len(runs)} entrenamientos, frente a G = {G_max}):")
    for b in budget:
        print(f"  G = {b['G']:4d} ({b['evaluations']:5d} evals.): R_val {b['r_val_mean']:.3f} ± {b['r_val_std']:.3f}"
              f"  {b['finished']:2d}/{b['pairs']} pares  dif. {b['diff_vs_max']:+.3f}  p = {b['p_vs_max']:.4f}"
              f"{' *' if b['p_vs_max'] < 0.05 else ''}")
    summary = {"runs": [{k: r[k] for k in ("word", "seed", "seconds")} for r in runs], "reglas": table, "presupuesto": budget}
    (out / "best.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
    plot_curves(runs, words, out / "plots" / "curvas")
    plot_rules(table, words, Gs, out / "plots" / "reglas_de_eleccion")
    print(f"Resultados en {out}")


if __name__ == "__main__":
    main(sys.argv[1])
