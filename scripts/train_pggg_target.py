"""Valida la PGGG con un fitness artificial: encontrar una arquitectura objetivo (fase 4).

Ejecuta cada variante de gramática (depurada / ambigua) con varias semillas.
Uso: python scripts/train_pggg_target.py configs/pggg_objetivo.json

Guarda en experiments/AAAA-MM-DD_<nombre>/: config.json, log.csv (una fila por
variante, semilla y generación), best.json (resumen por variante) y plots/.
"""
import csv
import datetime
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.gggp import PGGG, Grammar  # noqa: E402
from src.gggp.target_fitness import make_target_fitness  # noqa: E402
from src.nn import str_to_word, word_to_str  # noqa: E402

COLORS = {"depurada": "#2a78d6", "ambigua": "#eb6834"}
MUTED = "#52514e"


def plot(runs, generations, path):
    gens = np.arange(generations + 1)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for variant, hists in runs.items():
        c = COLORS[variant]
        best = np.array([[h["best"] for h in hist] for hist in hists])
        found = np.array([[h["best"] == 0 for h in hist] for hist in hists])
        distinct = np.array([[h["distinct"] for h in hist] for hist in hists])
        q25, med, q75 = np.percentile(best, [25, 50, 75], axis=0)
        axes[0].fill_between(gens, q25, q75, color=c, alpha=0.15, lw=0)
        axes[0].plot(gens, med, color=c, lw=2, label=variant)
        axes[1].plot(gens, 100 * found.mean(axis=0), color=c, lw=2, label=variant)
        axes[2].plot(gens, 100 * distinct.mean(axis=0), color=c, lw=2, label=variant)
    titles = ["Mejor fitness (mediana y rango intercuartílico)",
              "Ejecuciones que han encontrado el objetivo (%)",
              "Arquitecturas distintas en la población (%)"]
    for ax, title in zip(axes, titles):
        ax.set_title(title, loc="left", fontsize=10, color=MUTED)
        ax.set_xlabel("Generación", color=MUTED)
        ax.grid(axis="y", color="#e6e5e1", lw=0.8)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].legend(frameon=False, loc="lower right")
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

    target = str_to_word(cfg["target"])
    fitness = make_target_fitness(target)
    runs, summary = {}, {"target": cfg["target"]}
    with open(out / "log.csv", "w", newline="", encoding="utf-8") as f:
        writer = None
        for variant in cfg["variants"]:
            g = Grammar(cfg["n_inputs"], cfg["n_outputs"], cfg["activations"],
                        ambiguous=(variant == "ambigua"))
            runs[variant], hits, finals = [], [], []
            for seed in cfg["seeds"]:
                alg = PGGG(g, fitness, seed=seed, **cfg["pggg"])
                alg.run(cfg["generations"])
                for h in alg.history:
                    row = {"variant": variant, "seed": seed, **h}
                    if writer is None:
                        writer = csv.DictWriter(f, fieldnames=list(row))
                        writer.writeheader()
                    writer.writerow(row)
                runs[variant].append(alg.history)
                hit = next((h["generation"] for h in alg.history if h["best"] == 0), None)
                hits.append(hit)
                finals.append({"seed": seed, "best": alg.best[1],
                               "word": word_to_str(alg.best[0].word()), "found_at": hit})
            found = [h for h in hits if h is not None]
            summary[variant] = {
                "found": f"{len(found)}/{len(hits)}",
                "median_generation_found": float(np.median(found)) if found else None,
                "median_final_best": float(np.median([r["best"] for r in finals])),
                "runs": finals,
            }
            print(f"{variant}: encuentra el objetivo en {summary[variant]['found']} ejecuciones, "
                  f"generación mediana {summary[variant]['median_generation_found']}, "
                  f"mejor final mediano {summary[variant]['median_final_best']}")
    (out / "best.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    plot(runs, cfg["generations"], out / "plots" / "comparacion_gramaticas")
    print(f"Resultados en {out}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ROOT / "configs" / "pggg_objetivo.json")
