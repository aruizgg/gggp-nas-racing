"""Reevaluación de las arquitecturas finalistas con varios entrenamientos (fase 6, paso 3).

Entrena cada arquitectura de "finalists" y "references" con el AG final y
"runs" semillas (run = run_offset .. run_offset + runs − 1; con run_offset
mayor que los entrenamientos que usó la NAS, son entrenamientos nuevos) y
calcula, por arquitectura, el R medio en validación y su fitness
f = α·R/2 − (1−α)·CA/Ct. La ganadora es la de mayor fitness medio; se compara
con las demás con una prueba de permutación sobre R. Guarda los pesos del
mejor entrenamiento (en validación) de cada arquitectura para la evaluación
final. Si la configuración tiene "folder", la salida va a esa carpeta fija y
cada entrenamiento se guarda en disco al terminar: se puede interrumpir y
relanzar con el mismo comando. No se evalúa en test.
Uso: python scripts/finalistas.py configs/fase6_finalistas.json
"""
import csv
import datetime
import json
import os
import pickle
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

MUTED, GRID = "#52514e", "#e6e5e1"
FINISH = 1.0
N_PERM = 20000


def run_job(job):
    word, run, cfg = job
    res = train_architecture(str_to_word(word), cfg["train_tracks"], cfg["val_tracks"], cfg["ga"]["params"],
                             cfg["ga"]["generations"], cfg["seed"], run)
    return {"word": word, "run": run, "r_val": res["r_val"], "r_val_tracks": res["r_val_tracks"],
            "finished": int(sum(x > FINISH for x in res["r_val_tracks"])), "n_connections": res["n_connections"],
            "seconds": res["seconds"], "weights": res["weights"].tolist()}


def permutation(a, b, rng):
    a, b = np.asarray(a), np.asarray(b)
    obs, pooled = abs(a.mean() - b.mean()), np.concatenate([a, b])
    count = 0
    for _ in range(N_PERM):
        p = rng.permutation(pooled)
        count += abs(p[:len(a)].mean() - p[len(a):].mean()) >= obs - 1e-12
    return float((count + 1) / (N_PERM + 1))


def main(config_path):
    cfg = json.loads(Path(config_path).read_text(encoding="utf-8"))
    if cfg.get("folder"):
        out = ROOT / "experiments" / cfg["folder"]
        if (out / "config.json").exists() and                 json.loads((out / "config.json").read_text(encoding="utf-8")) != cfg:
            sys.exit(f"{out / 'config.json'} no coincide con {config_path}: no se reanuda con otra configuración.")
    else:
        out = ROOT / "experiments" / f"{datetime.date.today():%Y-%m-%d}_{cfg['name']}"
        if out.exists():
            sys.exit(f"Ya existe {out}: cambia 'name' en la configuración para no sobrescribirlo.")
    (out / "plots").mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")
    store = out / "entrenamientos"
    store.mkdir(exist_ok=True)

    def path(word, run):
        return store / f"{word.replace(' ', '_')}__run{run}.pkl"

    words = cfg["finalists"] + cfg["references"]
    offset = cfg.get("run_offset", 0)
    all_runs = [(w, run) for w in words for run in range(offset, offset + cfg["runs"])]
    runs = [pickle.loads(path(w, run).read_bytes()) for w, run in all_runs if path(w, run).exists()]
    jobs = [(w, run, cfg) for w, run in all_runs if not path(w, run).exists()]
    print(f"Entrenamientos ya guardados: {len(runs)}; pendientes: {len(jobs)}", flush=True)
    if jobs:
        with Pool(min(cfg["workers"], len(jobs))) as pool:
            for r in pool.imap_unordered(run_job, jobs):
                tmp = path(r["word"], r["run"]).with_suffix(".tmp")
                tmp.write_bytes(pickle.dumps(r))
                os.replace(tmp, path(r["word"], r["run"]))
                runs.append(r)
                print(f"{r['word']:36s} run {r['run']}: R {r['r_val']:.3f} ({r['finished']}/2)"
                      f"  {r['seconds'] / 60:.1f} min  [{len(runs)}/{len(all_runs)}]", flush=True)
    runs.sort(key=lambda r: (words.index(r["word"]), r["run"]))
    with open(out / "entrenamientos.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["word", "run", "r_val", "finished", "n_connections", "seconds"],
                           extrasaction="ignore")
        w.writeheader()
        w.writerows(runs)

    a, ct = cfg["alpha"], cfg["ct"]
    nas_r = {}  # R con el que la NAS vio cada arquitectura (si se indica de dónde leerlo)
    if cfg.get("nas_results"):
        nas_r = {r["word"]: float(r["r_val"])
                 for r in csv.DictReader(open(ROOT / cfg["nas_results"], encoding="utf-8"))}
    table = []
    for word in words:
        rs = [r for r in runs if r["word"] == word]
        r_vals = np.array([r["r_val"] for r in rs])
        ca = rs[0]["n_connections"]
        best = max(rs, key=lambda r: r["r_val"])
        table.append({"word": word, "kind": "finalista" if word in cfg["finalists"] else "referencia",
                      "n_connections": ca, "r_mean": float(r_vals.mean()), "r_std": float(r_vals.std()),
                      "r_min": float(r_vals.min()), "pairs_finished": sum(r["finished"] for r in rs),
                      "f_mean": float(a * r_vals.mean() / 2 - (1 - a) * ca / ct),
                      "r_nas": nas_r.get(word, float("nan")),
                      "best_run": best["run"], "best_r_val": best["r_val"], "best_weights": best["weights"],
                      "r_vals": r_vals.tolist()})
    table.sort(key=lambda t: -t["f_mean"])
    rng = np.random.default_rng(0)
    winner = table[0]
    for t in table:
        t["p_vs_winner"] = 1.0 if t is winner else permutation(winner["r_vals"], t["r_vals"], rng)

    with open(out / "ranking.csv", "w", newline="", encoding="utf-8") as f:
        fields = ["word", "kind", "n_connections", "r_mean", "r_std", "r_min", "pairs_finished", "f_mean", "r_nas",
                  "p_vs_winner"]
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(table)
    (out / "finalistas.json").write_text(json.dumps(
        {"alpha": a, "ct": ct, "winner": winner["word"],
         "ranking": [{k: v for k, v in t.items() if k != "r_vals"} for t in table]},
        indent=1, ensure_ascii=False), encoding="utf-8")

    n = cfg["runs"]
    print(f"\n=== Ranking por fitness medio ({n} entrenamientos por arquitectura) ===")
    print(f"{'arquitectura':36s} {'tipo':10s} {'CA':>4s} {'R medio':>8s} {'desv.':>6s} {'R mín':>6s} "
          f"{'pares':>6s} {'f medio':>8s} {'R NAS':>6s}  p (R vs ganadora)")
    for t in table:
        print(f"{t['word']:36s} {t['kind']:10s} {t['n_connections']:4d} {t['r_mean']:8.3f} {t['r_std']:6.3f} "
              f"{t['r_min']:6.3f} {t['pairs_finished']:3d}/{2 * n:<2d} {t['f_mean']:8.4f} {t['r_nas']:6.3f}  "
              f"{'-' if t is winner else f'{t[chr(112) + "_vs_winner"]:.4f}'}")

    fig, ax = plt.subplots(figsize=(12, 5))
    for x, t in enumerate(table):
        color = "#2a78d6" if t["kind"] == "finalista" else "#eb6834"
        jitter = np.random.default_rng(x).uniform(-0.2, 0.2, n)
        ax.scatter(x + jitter, t["r_vals"], s=16, color=color, alpha=0.7, lw=0)
        ax.hlines(t["r_mean"], x - 0.3, x + 0.3, color=color, lw=2.5)
        ax.text(x, 1.01, f"CA {t['n_connections']}\nf {t['f_mean']:.4f}", transform=ax.get_xaxis_transform(),
                ha="center", va="bottom", fontsize=7, color=MUTED)
    ax.set_xticks(range(len(table)), [t["word"].replace("n8 ", "").replace(" n2", "")[:22] for t in table],
                  rotation=35, ha="right", fontsize=7)
    ax.set_ylabel("R en validación", color=MUTED)
    ax.set_title(f"Finalistas (azul) y referencias (naranja), {n} entrenamientos cada una; ordenadas por fitness medio",
                 loc="left", fontsize=10, color=MUTED, pad=28)
    ax.grid(axis="y", color=GRID, lw=0.8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig((out / "plots" / "finalistas").with_suffix(f".{ext}"), dpi=150)
    plt.close(fig)
    print(f"Resultados en {out}")


if __name__ == "__main__":
    main(sys.argv[1])
