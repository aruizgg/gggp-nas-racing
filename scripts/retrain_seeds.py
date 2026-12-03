"""Reentrena varias arquitecturas con el mismo AG y varias semillas, en paralelo (E1).

Cada entrenamiento devuelve el mejor individuo en validación (como en la NAS),
que después se mide en todas las pistas, test incluido.
Uso: python scripts/retrain_seeds.py configs/e1_robustez.json

Guarda en experiments/AAAA-MM-DD_<nombre>/: config.json, log.csv (una fila por
arquitectura y semilla), best.json (resumen y pesos), plots/.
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
from src.game import load_track, simulate  # noqa: E402
from src.game.controllers import make_rule_controller  # noqa: E402
from src.nas import train_architecture  # noqa: E402
from src.nn import Network, str_to_word  # noqa: E402

COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
REF, MUTED, GRID = "#8a8984", "#52514e", "#e6e5e1"


def run_job(job):
    label, word_str, seed, cfg = job
    word = str_to_word(word_str)
    res = train_architecture(word, cfg["train_tracks"], cfg["val_track"], cfg["ga"]["params"],
                             cfg["ga"]["generations"], seed)
    net = Network(word).set_weights(res["weights"])
    names = cfg["train_tracks"] + [cfg["val_track"], cfg["test_track"]]
    scores = {n: simulate(net, load_track(n))[0] for n in names}
    return {"label": label, "word": word_str, "seed": seed, "generation": res["generation"],
            "n_connections": res["n_connections"],
            "train": float(np.mean([scores[n] for n in cfg["train_tracks"]])),
            "val": scores[cfg["val_track"]], "test": scores[cfg["test_track"]],
            "seconds": res["seconds"], "weights": res["weights"].tolist()}


def plot(rows, labels, ref, path):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    for ax, key, title in [(axes[0], "val", "Validación (val_circuito)"), (axes[1], "test", "Test (test_circuito)")]:
        for i, (label, color) in enumerate(zip(labels, COLORS)):
            ys = [r[key] for r in rows if r["label"] == label]
            ax.scatter(np.full(len(ys), i) + np.linspace(-0.08, 0.08, len(ys)), ys, s=40, color=color, zorder=3)
            ax.hlines(np.mean(ys), i - 0.25, i + 0.25, color=color, lw=2.5)
        ax.axhline(ref[key], color=REF, lw=1.2, ls="--")
        ax.text(-0.45, ref[key], "controlador a mano", color=MUTED, fontsize=8, va="bottom")
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels([f"{lab}\n{next(r['word'] for r in rows if r['label'] == lab)}" for lab in labels],
                           fontsize=8)
        ax.set_xlim(-0.5, len(labels) - 0.5)
        ax.set_title(title, loc="left", fontsize=10, color=MUTED)
        ax.grid(axis="y", color=GRID, lw=0.8)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].set_ylabel("Fitness (un punto por semilla; raya = media)", color=MUTED)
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

    jobs = [(label, word, seed, cfg) for label, word in cfg["architectures"].items() for seed in cfg["seeds"]]
    with Pool(min(cfg["workers"], len(jobs))) as pool:
        rows = []
        for r in pool.imap_unordered(run_job, jobs):
            rows.append(r)
            print(f"{r['word']:28s} semilla {r['seed']}: entren. {r['train']:.3f}  val {r['val']:.3f}"
                  f"  test {r['test']:.3f}  (gen. {r['generation']}, {r['seconds'] / 60:.1f} min)", flush=True)
    rows.sort(key=lambda r: (list(cfg["architectures"]).index(r["label"]), r["seed"]))

    fields = ["label", "word", "seed", "n_connections", "generation", "train", "val", "test", "seconds"]
    with open(out / "log.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    rule = make_rule_controller()
    ref = {"val": simulate(rule, load_track(cfg["val_track"]))[0],
           "test": simulate(rule, load_track(cfg["test_track"]))[0]}
    summary = {"reference_rule_controller": ref, "architectures": {}}
    for label, word in cfg["architectures"].items():
        rs = [r for r in rows if r["label"] == label]
        summary["architectures"][label] = {
            "word": word, "n_connections": rs[0]["n_connections"],
            **{f"{k}_mean": float(np.mean([r[k] for r in rs])) for k in ("train", "val", "test")},
            **{f"{k}_std": float(np.std([r[k] for r in rs])) for k in ("train", "val", "test")},
            "finished_test": sum(r["test"] > 1 for r in rs), "runs": rs,
        }
        s = summary["architectures"][label]
        print(f"{label}: test {s['test_mean']:.3f} ± {s['test_std']:.3f}, val {s['val_mean']:.3f} ± {s['val_std']:.3f},"
              f" termina test {s['finished_test']}/{len(rs)}")
    (out / "best.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    plot(rows, list(cfg["architectures"]), ref, out / "plots" / "comparacion_semillas")
    print(f"Resultados en {out}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ROOT / "configs" / "e1_robustez.json")
