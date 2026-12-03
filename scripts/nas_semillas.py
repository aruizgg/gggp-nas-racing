"""NAS con varias semillas de la PGGG, reanudable (fase 6).

Ejecuta scripts/train_nas.py una vez por cada semilla de "pggg_seeds", en
experiments/<carpeta>/s<semilla>/. Cada entrenamiento del AG interno se guarda
en disco en cuanto termina (experiments/<carpeta>/entrenamientos/), y todas las
semillas los comparten: el R de una palabra no depende de la ejecución (la
semilla del AG interno sale de la palabra, de "seed" y del número de
entrenamiento).

Se puede interrumpir en cualquier momento (cerrar, apagar el ordenador) y
relanzar con el mismo comando: las semillas terminadas (con best.json) se
saltan, la que estaba a medias se repite desde el principio (la PGGG es
determinista y todo lo ya entrenado se lee de disco) y solo se entrenan las
arquitecturas que faltan.

"import_run0_from": caché (cache.pkl) de un experimento con un entrenamiento por
arquitectura y el mismo AG y "seed"; esos entrenamientos se reutilizan como
run 0. No se evalúa en test.
Uso: python scripts/nas_semillas.py configs/fase6_nas_3ent.json
"""
import copy
import csv
import json
import pickle
import shutil
import sys
from collections import Counter
from multiprocessing import freeze_support
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import train_nas  # noqa: E402
from src.nas import ArchitectureFitness, PersistentEvaluator  # noqa: E402
from src.nn import decode, str_to_word  # noqa: E402

MUTED, GRID = "#52514e", "#e6e5e1"


def shape(word):
    """Forma de la red sin activaciones, p. ej. '2' o '3-2'."""
    _, layers = decode(str_to_word(word))
    return "-".join(str(k) for _, k in layers[:-1])


def import_run0(cfg, store):
    """Copia los entrenamientos de una caché antigua como run 0 (solo los que falten)."""
    old = pickle.loads((ROOT / cfg["import_run0_from"]).read_bytes())
    ev = PersistentEvaluator(None, store)
    added = 0
    for key, res in old.items():
        if (key, 0) not in ev.trainings:
            ev.add_training(key, 0, res)
            added += 1
    print(f"Importados {added} entrenamientos como run 0 desde {cfg['import_run0_from']}", flush=True)


def summarize(cfg, root):
    rows, seen_all = [], {}
    for seed in cfg["pggg_seeds"]:
        f = root / f"s{seed}" / "best.json"
        if not f.exists():
            continue
        b = json.loads(f.read_text(encoding="utf-8"))
        rows.append({"pggg_seed": seed, "word": b["word"], "shape": shape(b["word"]),
                     "n_connections": b["n_connections"], "r_val": b["search"]["r_val"],
                     "fitness": b["search"]["fitness"], "seen": b["architectures_seen"],
                     "new_architectures": b["architectures_trained"], "minutes": b["search_minutes"]})
        for a in csv.DictReader(open(root / f"s{seed}" / "vistas.csv", encoding="utf-8")):
            seen_all.setdefault(a["word"], {"word": a["word"], "n_connections": int(a["n_connections"]),
                                            "r_val": float(a["r_val"]), "fitness": float(a["fitness"])})
    if not rows:
        return
    with open(root / "resumen.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    top = sorted(seen_all.values(), key=lambda a: -a["fitness"])
    with open(root / "arquitecturas.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["word", "n_connections", "r_val", "fitness"])
        w.writeheader()
        w.writerows(top)

    fit = np.array([r["fitness"] for r in rows])
    n_store = len(list((root / "entrenamientos").glob("*.pkl")))
    print(f"\n=== {cfg['name']}: mejor de cada semilla ({len(rows)}/{len(cfg['pggg_seeds'])} terminadas) ===")
    for r in rows:
        print(f"s{r['pggg_seed']}: {r['word']:34s} CA {r['n_connections']:3d}  R {r['r_val']:.3f}  f {r['fitness']:.4f}"
              f"  vistas {r['seen']}  nuevas {r['new_architectures']}  {r['minutes']:.0f} min")
    print(f"f: media {fit.mean():.4f}, desv. {fit.std():.4f}, rango {fit.min():.4f}–{fit.max():.4f}")
    print("Formas ganadoras:", dict(Counter(r["shape"] for r in rows)))
    print("Arquitecturas ganadoras:", dict(Counter(r["word"] for r in rows)))
    print(f"Arquitecturas distintas vistas: {len(seen_all)}; entrenamientos guardados: {n_store}")
    print("10 mejores de todas las semillas:")
    for a in top[:10]:
        print(f"  {a['word']:34s} CA {a['n_connections']:3d}  R {a['r_val']:.3f}  f {a['fitness']:.4f}")

    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.scatter([a["n_connections"] for a in top], [a["r_val"] for a in top], s=12, color="#b9b8b3", lw=0,
               label="arquitecturas vistas")
    ax.scatter([r["n_connections"] for r in rows], [r["r_val"] for r in rows], s=50, color="#2a78d6",
               label="mejor de cada semilla")
    ax.set_xscale("log")
    ax.set_xlabel("Conexiones (CA)", color=MUTED)
    ax.set_ylabel("R en validación (media de los entrenamientos)", color=MUTED)
    ax.set_title(f"{cfg['name']}: {len(rows)} semillas de la PGGG", loc="left", fontsize=10, color=MUTED)
    ax.grid(axis="y", color=GRID, lw=0.8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig((root / "plots" / "mejores_por_semilla").with_suffix(f".{ext}"), dpi=150)
    plt.close(fig)


def main(config_path):
    cfg = json.loads(Path(config_path).read_text(encoding="utf-8"))
    folder = cfg["folder"]  # fija (sin fecha) para poder reanudar otro día
    root = ROOT / "experiments" / folder
    (root / "plots").mkdir(parents=True, exist_ok=True)
    cfg_file = root / "config.json"
    if cfg_file.exists():
        if json.loads(cfg_file.read_text(encoding="utf-8")) != cfg:
            sys.exit(f"{cfg_file} no coincide con {config_path}: no se reanuda con otra configuración.")
        print(f"Reanudando {root}", flush=True)
    else:
        cfg_file.write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")
    store = root / "entrenamientos"
    if cfg.get("import_run0_from"):
        import_run0(cfg, store)

    for seed in cfg["pggg_seeds"]:
        out = root / f"s{seed}"
        if (out / "best.json").exists():
            print(f"Semilla {seed}: ya terminada", flush=True)
            continue
        if out.exists():
            shutil.rmtree(out)  # a medias: se repite (lo ya entrenado se lee de disco)
        run_cfg = copy.deepcopy(cfg)
        run_cfg.update(pggg_seed=seed, store_dir=str(store.relative_to(ROOT)))
        run_cfg["name"] = None
        print(f"\n===== semilla de la PGGG {seed} =====", flush=True)
        train_nas.main(run_cfg, out_dir=out)
        summarize(cfg, root)
    summarize(cfg, root)
    print(f"Resultados en {root}")


if __name__ == "__main__":
    freeze_support()
    main(sys.argv[1])
