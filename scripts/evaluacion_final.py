"""Evaluación final en test (fase 6, paso 4). Es el ÚNICO script que usa las pistas de test.

Evalúa en las pistas de test (y, como referencia, en entrenamiento y validación):
  - el modelo final: la arquitectura elegida en la reevaluación de finalistas,
    con los pesos de su mejor entrenamiento en validación;
  - las arquitecturas de referencia, del mismo modo;
  - el controlador hecho a mano;
  - además, los "runs" entrenamientos guardados de cada arquitectura (media y
    desviación en test), para ver cómo generaliza la arquitectura y no solo un
    entrenamiento concreto.
Se ejecuta una sola vez: si la carpeta de salida ya existe, no hace nada.
Uso: python scripts/evaluacion_final.py configs/fase6_evaluacion_final.json
"""
import csv
import json
import pickle
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from plot_track import draw_track  # noqa: E402
from src.game import TEST_TRACKS, TRAIN_TRACKS, VAL_TRACKS, load_track, simulate  # noqa: E402
from src.game.controllers import make_rule_controller  # noqa: E402
from src.nn import Network, str_to_word  # noqa: E402

DT = 0.1  # s por paso de simulación
FINISH = 1.0


def run(controller, track, record=False):
    f, info = simulate(controller, track, record=record)
    return {"fitness": round(float(f), 4), "finished": bool(info["finished"]), "crashed": bool(info["crashed"]),
            "progress": round(float(info["progress"]), 4),
            "lap_s": round(info["steps"] * DT, 1) if info["finished"] else None}, info


def main(config_path):
    cfg = json.loads(Path(config_path).read_text(encoding="utf-8"))
    out = ROOT / "experiments" / cfg["folder"]
    if out.exists():
        sys.exit(f"Ya existe {out}: el test solo se evalúa una vez.")
    (out / "plots").mkdir(parents=True)
    (out / "config.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")

    store = ROOT / cfg["trainings_dir"]
    tests = [load_track(n) for n in TEST_TRACKS]
    others = [load_track(n) for n in TRAIN_TRACKS + VAL_TRACKS]
    models, per_run = {}, []
    for word in [cfg["final"]] + cfg["references"]:
        trainings = sorted((pickle.loads(p.read_bytes()) for p in store.glob(f"{word.replace(' ', '_')}__run*.pkl")),
                           key=lambda r: r["run"])
        assert len(trainings) == cfg["runs"], (word, len(trainings))
        for t in trainings:
            net = Network(str_to_word(word)).set_weights(np.array(t["weights"]))
            res = {tr.name: run(net, tr)[0] for tr in tests}
            per_run.append({"word": word, "run": t["run"], "r_val": t["r_val"],
                            "r_test": float(np.mean([res[tr.name]["fitness"] for tr in tests])),
                            "test_finished": sum(res[tr.name]["finished"] for tr in tests),
                            **{f"test_{k}": v["fitness"] for k, v in res.items()}})
        best = max(trainings, key=lambda r: r["r_val"])  # elegido por validación, nunca por test
        models[word] = {"run": best["run"], "net": Network(str_to_word(word)).set_weights(np.array(best["weights"]))}
    models["controlador a mano"] = {"run": None, "net": make_rule_controller()}

    # Modelos concretos en todas las pistas.
    summary = {}
    for name, m in models.items():
        res = {tr.name: run(m["net"], tr)[0] for tr in others + tests}
        summary[name] = {"run": m["run"], "per_track": res,
                         "R_train": float(np.mean([res[n]["fitness"] for n in TRAIN_TRACKS])),
                         "R_val": float(np.mean([res[n]["fitness"] for n in VAL_TRACKS])),
                         "R_test": float(np.mean([res[n]["fitness"] for n in TEST_TRACKS]))}
    # Los runs entrenamientos de cada arquitectura en test.
    by_arch = {}
    for word in [cfg["final"]] + cfg["references"]:
        rs = [r for r in per_run if r["word"] == word]
        rt = np.array([r["r_test"] for r in rs])
        by_arch[word] = {"r_test_mean": float(rt.mean()), "r_test_std": float(rt.std()), "r_test_min": float(rt.min()),
                         "pairs_finished": sum(r["test_finished"] for r in rs), "pairs": 2 * len(rs),
                         "r_val_mean": float(np.mean([r["r_val"] for r in rs]))}

    with open(out / "test_por_entrenamiento.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(per_run[0]))
        w.writeheader()
        w.writerows(per_run)
    (out / "resultados.json").write_text(json.dumps({"final": cfg["final"], "modelos": summary,
                                                     "arquitecturas": by_arch}, indent=2, ensure_ascii=False),
                                         encoding="utf-8")

    print(f"=== Modelos concretos (pesos del mejor entrenamiento en validación) ===")
    print(f"{'modelo':34s} {'run':>4s} {'R entren.':>9s} {'R val':>7s} {'R test':>7s}   " +
          "   ".join(f"{n} (R, vuelta)" for n in TEST_TRACKS))
    for name, s in summary.items():
        cells = []
        for n in TEST_TRACKS:
            p = s["per_track"][n]
            state = f"{p['lap_s']} s" if p["finished"] else ("choca" if p["crashed"] else "se para")
            cells.append(f"{p['fitness']:.3f}, {state}")
        run_txt = "-" if s["run"] is None else str(s["run"])
        print(f"{name:34s} {run_txt:>4s} {s['R_train']:9.3f} {s['R_val']:7.3f} {s['R_test']:7.3f}   " + "   ".join(cells))
    print(f"\n=== Cada arquitectura: sus {cfg['runs']} entrenamientos en test ===")
    for word, a in by_arch.items():
        print(f"{word:34s} R val {a['r_val_mean']:.3f}  R test {a['r_test_mean']:.3f} ± {a['r_test_std']:.3f}"
              f" (mín {a['r_test_min']:.3f})  pares que terminan {a['pairs_finished']}/{a['pairs']}")

    fig, axes = plt.subplots(len(models), len(tests), figsize=(5 * len(tests), 4.6 * len(models)))
    for row, (name, m) in zip(axes, models.items()):
        for ax, tr in zip(row, tests):
            r, info = run(m["net"], tr, record=True)
            state = f"vuelta en {r['lap_s']} s" if r["finished"] else ("choca" if r["crashed"] else "se para")
            draw_track(ax, tr, info["trajectory"], f"{name}\n{tr.name}: R = {r['fitness']:.3f}, {state}")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig((out / "plots" / "trayectorias_test").with_suffix(f".{ext}"), dpi=150)
    plt.close(fig)
    print(f"Resultados en {out}")


if __name__ == "__main__":
    main(sys.argv[1])
