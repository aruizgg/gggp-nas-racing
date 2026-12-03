"""Compara dos reemplazos de la PGGG con varias semillas: mejor fitness y diversidad por generación.

Uso: python scripts/plot_pggg_seeds.py <nombre_salida> <título_A> <carpetas_A,...> <título_B> <carpetas_B,...>
Guarda experiments/plots/<nombre_salida>.png y .pdf.
"""
import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
REF, MUTED = "#8a8984", "#52514e"


def load(d):
    d = Path(d)
    rows = list(csv.DictReader(open(d / "log.csv", encoding="utf-8")))
    cfg = json.loads((d / "config.json").read_text(encoding="utf-8"))
    return cfg.get("pggg_seed", cfg["seed"]), rows


def main(out_name, groups):
    runs = {title: [load(d) for d in dirs.split(",")] for title, dirs in groups}
    best_known = max(float(r["best"]) for rs in runs.values() for _, rows in rs for r in rows)
    fig, axes = plt.subplots(2, len(runs), figsize=(10, 6.5), sharex=True, sharey="row")
    for col, (title, rs) in enumerate(runs.items()):
        ax_f, ax_d = axes[0, col], axes[1, col]
        for color, (seed, rows) in zip(COLORS, rs):
            gens = [int(r["generation"]) for r in rows]
            ax_f.plot(gens, [float(r["best"]) for r in rows], color=color, lw=2, label=f"semilla {seed}")
            ax_d.plot(gens, [100 * float(r["distinct"]) for r in rows], color=color, lw=1.6)
        ax_f.axhline(best_known, color=REF, lw=1.2, ls="--")
        ax_f.text(15, best_known, "mejor conocida", color=MUTED, fontsize=8, ha="right", va="bottom")
        ax_f.set_title(f"{title}: mejor fitness", loc="left", fontsize=10, color=MUTED)
        ax_d.set_title(f"{title}: palabras distintas (%)", loc="left", fontsize=10, color=MUTED)
        ax_d.set_xlabel("Generación de la PGGG", color=MUTED)
        for ax in (ax_f, ax_d):
            ax.grid(axis="y", color="#e6e5e1", lw=0.8)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
    axes[0, 0].set_ylim(0.65, best_known + 0.015)
    axes[0, 0].legend(frameon=False, loc="lower right")
    fig.tight_layout()
    out = ROOT / "experiments" / "plots" / out_name
    for ext in ("png", "pdf"):
        fig.savefig(out.with_suffix(f".{ext}"), dpi=150)
    print(f"Guardado en {out}.png")


if __name__ == "__main__":
    args = sys.argv[2:]
    main(sys.argv[1], list(zip(args[0::2], args[1::2])))
