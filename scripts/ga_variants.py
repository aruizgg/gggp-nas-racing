"""Compara variantes de operadores del AG real (fase 3, paso 2).

Cada variante cambia un solo operador respecto a la base y pertenece a un grupo
(selección, cruce, mutación, reemplazo). Todas entrenan las mismas arquitecturas
con las mismas semillas y se quedan con el mejor individuo en validación. Los
resultados se comparan dentro de cada grupo: la base y las variantes del grupo,
todas contra todas (prueba de permutación sobre la media de R_val).
No se evalúa en test.
Uso: python scripts/ga_variants.py configs/fase3_operadores.json
"""
import csv
import datetime
import itertools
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
from src.game import load_track, simulate  # noqa: E402
from src.nas import train_architecture  # noqa: E402
from src.nn import Network, str_to_word  # noqa: E402

COLORS = ["#2a78d6", "#eb6834"]
MUTED, GRID, REF = "#52514e", "#e6e5e1", "#8a8984"
FINISH = 1.0  # rendimiento > 1 ⇔ termina la vuelta (progreso 1 + bonus)
N_PERM = 20000
TITLES = {"k del torneo": "k del torneo", "alfa del BLX": "α del BLX-α", "pm": "pm de la mutación",
          "sigma": "σ de la mutación", "poblacion": "Tamaño de la población"}


def run_job(job):
    variant, word_str, seed, cfg = job
    v = cfg["variants"][variant]
    params = {**cfg["ga"]["params"], **v.get("params", {})}
    word = str_to_word(word_str)
    res = train_architecture(word, cfg["train_tracks"], cfg["val_tracks"], params,
                             v.get("generations", cfg["ga"]["generations"]), seed)
    net = Network(word).set_weights(res["weights"])
    train = [simulate(net, load_track(n))[0] for n in cfg["train_tracks"]]
    return {"variant": variant, "word": word_str, "seed": seed, "generation": res["generation"],
            "train": float(np.mean(train)), "val": res["r_val"], "val_tracks": res["r_val_tracks"],
            "val_finished": int(sum(x > FINISH for x in res["r_val_tracks"])),
            "evaluations": res["evaluations"], "doomsdays": res["doomsdays"],
            "converged_final": res["converged"][-1], "seconds": res["seconds"],
            "converged": res["converged"], "best_train": res["best_train"],
            "weights": res["weights"].tolist()}


def perm_test(x, y, rng):
    """p-valor bilateral de la diferencia de medias (prueba de permutación)."""
    x, y = np.asarray(x), np.asarray(y)
    obs = abs(x.mean() - y.mean())
    z = np.concatenate([x, y])
    count = 0
    for _ in range(N_PERM):
        rng.shuffle(z)
        count += abs(z[:len(x)].mean() - z[len(x):].mean()) >= obs - 1e-12
    return count / N_PERM


def style(ax):
    ax.grid(axis="y", color=GRID, lw=0.8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


VARIANT_COLORS = ["#111111", "#2a78d6", "#eb6834", "#1baf7a", "#7a5af8"]  # la base siempre en negro
MARKERS = ["o", "^"]  # una forma por arquitectura


def plot_group(rows, group, members, words, comps, path):
    """Figura de un grupo: R_val de cada entrenamiento, genes convergidos y mejor en
    entrenamiento frente a las evaluaciones, con las comparaciones por parejas al pie."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2), gridspec_kw={"width_ratios": [1.2, 1, 1]})
    ax_v, ax_c, ax_f = axes
    for i, (v, color) in enumerate(zip(members, VARIANT_COLORS)):
        rs = [r for r in rows if r["variant"] == v]
        for j, (w, marker) in enumerate(zip(words, MARKERS)):
            ys = [r["val"] for r in rs if r["word"] == w]
            x = i + (j - 0.5) * 0.28 + np.linspace(-0.07, 0.07, len(ys))
            ax_v.scatter(x, ys, s=22, marker=marker, color=color, alpha=0.85, zorder=3,
                         label=w if i == 0 else None)
        vals = [r["val"] for r in rs]
        ax_v.hlines(np.mean(vals), i - 0.38, i + 0.38, color=color, lw=2.5)
        pairs = sum(r["val_finished"] for r in rs)
        ax_v.text(i, 1.86, f"{np.mean(vals):.3f} ± {np.std(vals):.3f}\n{pairs}/{2 * len(rs)} pares",
                  ha="center", va="bottom", fontsize=8, color=MUTED)
        n = min(len(r["converged"]) for r in rs)
        evals = np.linspace(0, np.mean([r["evaluations"] for r in rs]), n)
        lw = 2.4 if v == "base" else 1.6
        ax_c.plot(evals, 100 * np.mean([r["converged"][:n] for r in rs], axis=0), color=color, lw=lw, label=v)
        ax_f.plot(evals, np.mean([r["best_train"][:n] for r in rs], axis=0), color=color, lw=lw, label=v)
    ax_v.axhline(FINISH, color=REF, lw=1, ls="--")
    ax_v.text(len(members) - 0.45, FINISH, "termina la vuelta", fontsize=8, color=MUTED, ha="right", va="bottom")
    ax_v.set_xticks(range(len(members)))
    ax_v.set_xticklabels(members, fontsize=9)
    ax_v.set_ylim(top=2.0)
    ax_v.set_title("R_val del individuo elegido (raya = media de 20)", loc="left", fontsize=10, color=MUTED)
    ax_v.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.07), ncol=2, fontsize=8)
    ax_c.set_title("Genes convergidos (%), media de 20", loc="left", fontsize=10, color=MUTED)
    ax_f.set_title("Mejor en entrenamiento, media de 20", loc="left", fontsize=10, color=MUTED)
    ax_c.legend(frameon=False, fontsize=8)
    for ax in (ax_c, ax_f):
        ax.set_xlabel("Evaluaciones", color=MUTED)
    for ax in axes:
        style(ax)
    fig.suptitle(TITLES.get(group, group[0].upper() + group[1:]), x=0.01, ha="left", fontsize=13, color="#0b0b0b")
    pie = "Comparaciones (permutación, bilateral):  " + "   ".join(
        f"{c['a']} vs {c['b']}: {c['diff']:+.3f}, p = {c['p']:.3f}{' *' if c['p'] < 0.05 else ''}" for c in comps)
    fig.text(0.01, 0.01, pie, fontsize=8, color=MUTED, wrap=True)
    fig.tight_layout(rect=(0, 0.07, 1, 0.97))
    for ext in ("png", "pdf"):
        fig.savefig(path.with_suffix(f".{ext}"), dpi=150)
    plt.close(fig)


def plot_all(rows, groups, words, comparisons, plots_dir):
    for group, members in groups.items():
        slug = group.replace("ó", "o").replace("é", "e").replace("á", "a").replace(" ", "_")
        plot_group(rows, group, members, words, comparisons[group], plots_dir / slug)


def main(config_path):
    cfg = json.loads(Path(config_path).read_text(encoding="utf-8"))
    out = ROOT / "experiments" / f"{datetime.date.today():%Y-%m-%d}_{cfg['name']}"
    if out.exists():
        sys.exit(f"Ya existe {out}: cambia 'name' en la configuración para no sobrescribirlo.")
    (out / "plots").mkdir(parents=True)
    (out / "config.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")

    variants, words = list(cfg["variants"]), cfg["architectures"]
    groups = {g: ["base"] + [v for v in variants if cfg["variants"][v].get("group") == g]
              for g in cfg["groups"]}
    jobs = [(v, w, s, cfg) for v in variants for w in words for s in cfg["seeds"]]
    rows = []
    with Pool(min(cfg["workers"], len(jobs))) as pool:
        for r in pool.imap_unordered(run_job, jobs):
            rows.append(r)
            print(f"{r['variant']:14s} {r['word']:28s} s{r['seed']}: entren. {r['train']:.3f}"
                  f"  val {r['val']:.3f} ({r['val_finished']}/2)  (gen. {r['generation']},"
                  f" conv. {r['converged_final']:.0%}, {r['seconds'] / 60:.1f} min)  [{len(rows)}/{len(jobs)}]",
                  flush=True)
    rows.sort(key=lambda r: (variants.index(r["variant"]), words.index(r["word"]), r["seed"]))

    fields = ["variant", "word", "seed", "generation", "train", "val", "val_finished", "evaluations",
              "doomsdays", "converged_final", "seconds"]
    with open(out / "log.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    def stats(v, word=None):
        rs = [r for r in rows if r["variant"] == v and (word is None or r["word"] == word)]
        vals = [r["val"] for r in rs]
        return {"n": len(rs), "val_mean": float(np.mean(vals)), "val_std": float(np.std(vals)),
                "pairs_finished": sum(r["val_finished"] for r in rs), "pairs": 2 * len(rs),
                "train_mean": float(np.mean([r["train"] for r in rs])),
                "converged_final": float(np.mean([r["converged_final"] for r in rs])),
                "evaluations": float(np.mean([r["evaluations"] for r in rs]))}

    rng = np.random.default_rng(0)
    vals = {v: [r["val"] for r in rows if r["variant"] == v] for v in variants}
    summary = {"variants": {v: {"group": cfg["variants"][v].get("group", "base"),
                                "todas": stats(v), **{w: stats(v, w) for w in words}} for v in variants},
               "comparisons": {}}
    for group, members in groups.items():
        print(f"\n=== {group} ===")
        print(f"{'variante':14s} {'R_val (20)':>17s} {'pares':>7s} {'entren.':>8s} {'conv.':>6s} {'evals':>6s}"
              + "".join(f" {w:>28s}" for w in words))
        for v in sorted(members, key=lambda m: -summary["variants"][m]["todas"]["val_mean"]):
            s = summary["variants"][v]["todas"]
            per = "".join(f" {summary['variants'][v][w]['val_mean']:21.3f} ({summary['variants'][v][w]['pairs_finished']:2d}/20)"
                          for w in words)
            print(f"{v:14s} {s['val_mean']:8.3f} ± {s['val_std']:.3f} {s['pairs_finished']:3d}/40 {s['train_mean']:8.3f}"
                  f" {s['converged_final']:6.0%} {s['evaluations']:6.0f}{per}")
        comps = []
        for a, b in itertools.combinations(members, 2):
            p = perm_test(vals[a], vals[b], rng)
            diff = float(np.mean(vals[a]) - np.mean(vals[b]))
            comps.append({"a": a, "b": b, "diff": diff, "p": p})
            print(f"  {a:14s} vs {b:14s}: diferencia {diff:+.3f}  p = {p:.4f}{'  *' if p < 0.05 else ''}")
        summary["comparisons"][group] = comps
    (out / "best.json").write_text(json.dumps({"summary": summary, "runs": rows}, indent=1, ensure_ascii=False),
                                   encoding="utf-8")
    plot_all(rows, groups, words, summary["comparisons"], out / "plots")
    print(f"Resultados en {out}")


def replot(exp_dir):
    """Vuelve a dibujar las figuras de un experimento ya hecho a partir de best.json."""
    exp_dir = Path(exp_dir)
    cfg = json.loads((exp_dir / "config.json").read_text(encoding="utf-8"))
    data = json.loads((exp_dir / "best.json").read_text(encoding="utf-8"))
    variants = list(cfg["variants"])
    groups = {g: ["base"] + [v for v in variants if cfg["variants"][v].get("group") == g] for g in cfg["groups"]}
    plot_all(data["runs"], groups, cfg["architectures"], data["summary"]["comparisons"], exp_dir / "plots")


if __name__ == "__main__":
    if sys.argv[1] == "--replot":
        replot(sys.argv[2])
    else:
        main(sys.argv[1])
