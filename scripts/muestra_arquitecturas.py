"""Muestra de arquitecturas entrenadas con el AG real (fase 5, paso 1).

Genera arquitecturas distintas con GBIM (gramática y D de la PGGG), les añade
las de "extra" y entrena cada una con el AG final. Registra su rendimiento en
validación (R_val), sus conexiones (CA) y el tiempo de entrenamiento, para
elegir el peso α del fitness f = α·R − (1−α)·CA y estimar el coste de la NAS.
No se evalúa en test.
Uso: python scripts/muestra_arquitecturas.py configs/fase5_muestra.json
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
from src.gggp import Grammar, gbim  # noqa: E402
from src.nas import train_architecture  # noqa: E402
from src.nn import decode, str_to_word, word_to_str  # noqa: E402

MUTED, GRID = "#52514e", "#e6e5e1"
FINISH = 1.0


def sample_words(cfg):
    g = Grammar(cfg["n_inputs"], cfg["n_outputs"], cfg["activations"], ambiguous=cfg["grammar"] == "ambigua")
    rng = np.random.default_rng(cfg["sample_seed"])
    words = {word_to_str(str_to_word(w)): "extra" for w in cfg.get("extra", [])}
    while len(words) < len(cfg.get("extra", [])) + cfg["n_gbim"]:
        w = word_to_str(gbim(g, rng, cfg["max_depth"]).word())
        words.setdefault(w, "gbim")
    return list(words.items())


def run_job(job):
    word_str, origin, cfg = job
    res = train_architecture(str_to_word(word_str), cfg["train_tracks"], cfg["val_tracks"], cfg["ga"]["params"],
                             cfg["ga"]["generations"], cfg["seed"])
    _, layers = decode(str_to_word(word_str))
    return {"word": word_str, "origin": origin, "hidden_layers": len(layers) - 1,
            "max_width": max(k for _, k in layers[:-1]), "n_connections": res["n_connections"],
            "r_val": res["r_val"], "val_finished": int(sum(x > FINISH for x in res["r_val_tracks"])),
            "r_train": res["r_train"], "generation": res["generation"], "seconds": res["seconds"]}


def style(ax):
    ax.grid(axis="y", color=GRID, lw=0.8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def plot(rows, path):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.6))
    for origin, color, label in [("gbim", "#2a78d6", "generadas con GBIM"), ("extra", "#eb6834", "objetivos de la fase 4")]:
        rs = [r for r in rows if r["origin"] == origin]
        a1.scatter([r["n_connections"] for r in rs], [r["r_val"] for r in rs], color=color, s=28, label=label)
        a2.scatter([r["n_connections"] for r in rs], [r["seconds"] / 60 for r in rs], color=color, s=28)
    a1.axhline(FINISH, color=MUTED, ls="--", lw=0.8)
    a1.set_title("R_val del individuo elegido frente a las conexiones (CA)", loc="left", fontsize=10, color=MUTED)
    a2.set_title("Minutos de entrenamiento frente a las conexiones", loc="left", fontsize=10, color=MUTED)
    for ax in (a1, a2):
        ax.set_xlabel("Conexiones (CA)", color=MUTED)
        ax.set_xscale("log")
        style(ax)
    a1.legend(frameon=False, fontsize=8)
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

    jobs = [(w, o, cfg) for w, o in sample_words(cfg)]
    rows = []
    with Pool(min(cfg["workers"], len(jobs))) as pool:
        for r in pool.imap_unordered(run_job, jobs):
            rows.append(r)
            print(f"{r['word']:42s} CA {r['n_connections']:4d}  R_val {r['r_val']:.3f} ({r['val_finished']}/2)"
                  f"  {r['seconds'] / 60:.1f} min  [{len(rows)}/{len(jobs)}]", flush=True)
    rows.sort(key=lambda r: r["n_connections"])
    with open(out / "archs.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    plot(rows, out / "plots" / "rendimiento_y_coste")

    r = np.array([x["r_val"] for x in rows])
    ca = np.array([x["n_connections"] for x in rows])
    sec = np.array([x["seconds"] for x in rows])
    ok = r > FINISH
    print(f"\n{len(rows)} arquitecturas: terminan las 2 pistas {sum(x['val_finished'] == 2 for x in rows)},"
          f" R_val > 1 {ok.sum()}")
    print(f"R_val: mediana {np.median(r):.3f}; entre las que terminan: {r[ok].min():.3f}–{r[ok].max():.3f}"
          f" (desv. {r[ok].std():.3f})" if ok.any() else "")
    print(f"CA: mediana {np.median(ca):.0f}, rango {ca.min()}–{ca.max()}")
    print(f"Tiempo por entrenamiento: mediana {np.median(sec) / 60:.1f} min, máx {sec.max() / 60:.1f} min;"
          f" correlación con CA {np.corrcoef(ca, sec)[0, 1]:.2f}")
    print(f"Resultados en {out}")


if __name__ == "__main__":
    main(sys.argv[1])
