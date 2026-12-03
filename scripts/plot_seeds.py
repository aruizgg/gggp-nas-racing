"""Compara varias ejecuciones (semillas) del AG: mejor en entrenamiento y en validación.

Uso: python scripts/plot_seeds.py <nombre_salida> <carpeta_experimento> [...]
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
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]
REF, MUTED = "#8a8984", "#52514e"


def main(out_name, dirs):
    fig, (ax_t, ax_v) = plt.subplots(2, 1, figsize=(8, 6.5), sharex=True)
    for color, d in zip(COLORS, dirs):
        d = Path(d)
        rows = list(csv.DictReader(open(d / "log.csv", encoding="utf-8")))
        seed = json.loads((d / "config.json").read_text(encoding="utf-8"))["seed"]
        gens = [int(r["generation"]) for r in rows]
        ax_t.plot(gens, [float(r["best"]) for r in rows], color=color, lw=2, label=f"semilla {seed}")
        ax_v.plot(gens, [float(r["val"]) for r in rows], color=color, lw=1.6, label=f"semilla {seed}")
    ref = json.loads((Path(dirs[0]) / "best.json").read_text(encoding="utf-8"))["reference_rule_controller"]
    ax_t.axhline(ref["fitness_train"], color=REF, lw=1.2, ls="--")
    ax_v.axhline(ref["per_track"]["val_circuito"]["fitness"], color=REF, lw=1.2, ls="--")
    for ax, title in [(ax_t, "Mejor individuo: fitness en entrenamiento"),
                      (ax_v, "Mismo individuo: fitness en validación (val_circuito)")]:
        ax.set_title(title, loc="left", fontsize=10, color=MUTED)
        ax.text(0, ax.get_lines()[-1].get_ydata()[0], "controlador a mano", color=MUTED,
                fontsize=8, va="bottom")
        ax.grid(axis="y", color="#e6e5e1", lw=0.8)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    ax_v.set_xlabel("Generación", color=MUTED)
    ax_t.legend(frameon=False, loc="lower right", ncol=2)
    fig.tight_layout()
    out = ROOT / "experiments" / "plots" / out_name
    for ext in ("png", "pdf"):
        fig.savefig(out.with_suffix(f".{ext}"), dpi=150)
    print(f"Guardado en {out}.png")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
