"""PGGG con fitness artificial: buscar varias arquitecturas objetivo (fase 4).

Ejecuta cada variante de la configuración sobre cada objetivo y semilla. Una
variante puede cambiar la gramática ("grammar": "ambigua" | "depurada") y
cualquier parámetro de la PGGG ("params"). Como el reemplazo conserva al mejor,
de cada ejecución se obtiene lo que se habría logrado parando en cada G de
"checkpoints".
Uso: python scripts/pggg_objetivos.py configs/fase4_pggg.json

Guarda en experiments/AAAA-MM-DD_<nombre>/: config.json, log.csv (una fila por
variante, objetivo, semilla y generación), cortes.csv (métricas por G) y plots/.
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
from src.gggp import PGGG, Grammar  # noqa: E402
from src.gggp.target_fitness import make_target_fitness  # noqa: E402
from src.nn import str_to_word  # noqa: E402

COLORS = ["#2a78d6", "#eb6834", "#1f9e6e", "#9b59b6", "#c0392b", "#7f8c8d"]
MUTED, GRID = "#52514e", "#e6e5e1"
VARIANT_COLORS = ["#111111", "#2a78d6", "#eb6834", "#1f9e6e", "#9b59b6"]
N_PERM = 20000


def stratified_permutation(a, b, strata_a, strata_b, rng):
    """p-valor bilateral de la diferencia de medias (a - b), permutando las
    etiquetas dentro de cada estrato (objetivo)."""
    a, b, sa, sb = map(np.asarray, (a, b, strata_a, strata_b))
    obs = abs(a.mean() - b.mean())
    vals = np.concatenate([a, b])
    strata = np.concatenate([sa, sb])
    is_a = np.concatenate([np.ones(len(a), bool), np.zeros(len(b), bool)])
    groups = [np.flatnonzero(strata == st) for st in np.unique(strata)]
    count = 0
    for _ in range(N_PERM):
        lab = is_a.copy()
        for idx in groups:
            lab[idx] = rng.permutation(lab[idx])
        count += abs(vals[lab].mean() - vals[~lab].mean()) >= obs - 1e-12
    return float((count + 1) / (N_PERM + 1))


def plot_group(runs, group, variants, targets, comps, path):
    fig, (ax_d, ax_f, ax_v) = plt.subplots(1, 3, figsize=(15, 4.8))
    for x, (v, color) in enumerate(zip(variants, VARIANT_COLORS)):
        rs = [r for r in runs if r["variant"] == v]
        d = np.array([-r["history"][-1]["best"] for r in rs])
        jitter = np.random.default_rng(x).uniform(-0.25, 0.25, len(d))
        ax_d.scatter(x + jitter, d, s=14, color=color, alpha=0.6, lw=0)
        ax_d.hlines(d.mean(), x - 0.32, x + 0.32, color=color, lw=2.5)
        ax_d.text(x, 1.01, f"media {d.mean():.2f}\n{int((d == 0).sum())}/{len(d)} exactos",
                  transform=ax_d.get_xaxis_transform(), ha="center", va="bottom", fontsize=8, color=MUTED)
        evals = [h["evaluations"] for h in rs[0]["history"]]
        found = np.array([[h["best"] == 0 for h in r["history"]] for r in rs]).mean(axis=0)
        distinct = np.array([[h["distinct"] for h in r["history"]] for r in rs]).mean(axis=0)
        ax_f.plot(evals, 100 * found, color=color, lw=2.4 if v == "base" else 1.8, label=v)
        ax_v.plot(evals, 100 * distinct, color=color, lw=2.4 if v == "base" else 1.8)
    ax_d.set_xticks(range(len(variants)), [v.replace("_", "\n") for v in variants], fontsize=8)
    ax_d.set_ylim(-0.5, None)
    ax_d.set_title(f"Distancia final del mejor ({len(targets)} objetivos x semillas; raya = media)",
                   loc="left", fontsize=10, color=MUTED, pad=30)
    ax_f.set_title("Ejecuciones que han encontrado el objetivo (%)", loc="left", fontsize=10, color=MUTED)
    ax_v.set_title("Arquitecturas distintas en la población (%)", loc="left", fontsize=10, color=MUTED)
    for ax in (ax_f, ax_v):
        ax.set_xlabel("Evaluaciones", color=MUTED)
    for ax in (ax_d, ax_f, ax_v):
        style(ax)
    ax_f.legend(frameon=False, fontsize=8)
    fig.suptitle(group[0].upper() + group[1:], x=0.01, ha="left", fontsize=13)
    pie = ("Comparaciones con la base (diferencia de distancia media; permutación estratificada por objetivo):  "
           + "   ".join(f"{c['variant']}: {c['diff']:+.2f}, p = {c['p']:.3f}{' *' if c['p'] < 0.05 else ''}"
                        for c in comps))
    fig.text(0.01, 0.01, pie, fontsize=8, color=MUTED, wrap=True)
    fig.tight_layout(rect=(0, 0.06, 1, 0.97))
    for ext in ("png", "pdf"):
        fig.savefig(path.with_suffix(f".{ext}"), dpi=150)
    plt.close(fig)


def run_job(job):
    variant, target_name, seed, cfg = job
    v = cfg["variants"][variant]
    g = Grammar(cfg["n_inputs"], cfg["n_outputs"], cfg["activations"],
                ambiguous=v.get("grammar", cfg["grammar"]) == "ambigua")
    params = {**cfg["pggg"], **v.get("params", {})}
    alg = PGGG(g, make_target_fitness(str_to_word(cfg["targets"][target_name])), seed=seed, **params)
    alg.run(v.get("generations", cfg["generations"]))
    return {"variant": variant, "target": target_name, "seed": seed, "history": alg.history}


def at(history, G):
    """Estado de la ejecución al final de la generación G."""
    return history[min(G, len(history) - 1)]


def style(ax):
    ax.grid(axis="y", color=GRID, lw=0.8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def plot_distance(runs, targets, budget, path):
    fig, axes = plt.subplots(2, 3, figsize=(15, 7.5), sharex=True)
    for ax, (name, word), color in zip(axes.flat, targets.items(), COLORS):
        rs = [r for r in runs if r["target"] == name]
        ys = np.array([[-h["best"] for h in r["history"]] for r in rs])
        gens = np.arange(ys.shape[1])
        for y in ys:
            ax.plot(gens, y, color=color, lw=0.6, alpha=0.3)
        ax.plot(gens, np.median(ys, axis=0), color=color, lw=2.2)
        ax.axvline(budget, color=MUTED, ls="--", lw=0.8)
        found = sum(y[budget] == 0 for y in ys)
        ax.set_title(f"{name}  ·  {word}\nencontrado con G = {budget}: {found}/{len(ys)}  ·  "
                     f"con G = {gens[-1]}: {sum(y[-1] == 0 for y in ys)}/{len(ys)}",
                     loc="left", fontsize=9, color=MUTED)
        ax.set_ylim(bottom=-0.5)
        style(ax)
    for ax in axes[-1]:
        ax.set_xlabel("Generación", color=MUTED)
    for ax in axes[:, 0]:
        ax.set_ylabel("Distancia del mejor al objetivo", color=MUTED)
    fig.suptitle("Distancia del mejor individuo al objetivo (línea gruesa: mediana de las semillas; "
                 "discontinua: presupuesto)", x=0.01, ha="left", fontsize=12)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(path.with_suffix(f".{ext}"), dpi=150)
    plt.close(fig)


def plot_found_diversity(runs, targets, path):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    for (name, _), color in zip(targets.items(), COLORS):
        rs = [r for r in runs if r["target"] == name]
        found = np.array([[h["best"] == 0 for h in r["history"]] for r in rs])
        distinct = np.array([[h["distinct"] for h in r["history"]] for r in rs])
        depth = np.array([[h["mean_depth"] for h in r["history"]] for r in rs])
        gens = np.arange(found.shape[1])
        axes[0].plot(gens, 100 * found.mean(axis=0), color=color, lw=2, label=name)
        axes[1].plot(gens, 100 * distinct.mean(axis=0), color=color, lw=2)
        axes[2].plot(gens, depth.mean(axis=0), color=color, lw=2)
    for ax, t in zip(axes, ["Ejecuciones que han encontrado el objetivo (%)",
                            "Arquitecturas distintas en la población (%)",
                            "Profundidad media de los árboles"]):
        ax.set_title(t, loc="left", fontsize=10, color=MUTED)
        ax.set_xlabel("Generación", color=MUTED)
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

    targets = cfg["targets"]
    jobs = [(v, t, s, cfg) for v in cfg["variants"] for t in targets for s in cfg["seeds"]]
    runs = []
    with Pool(min(cfg.get("workers", 11), len(jobs))) as pool:
        for r in pool.imap_unordered(run_job, jobs):
            runs.append(r)
            last = r["history"][-1]
            print(f"{r['variant']:12s} {r['target']:18s} s{r['seed']}: distancia final {-last['best']:.0f}"
                  f"  ({last['best_word']})  [{len(runs)}/{len(jobs)}]", flush=True)
    runs.sort(key=lambda r: (list(cfg["variants"]).index(r["variant"]), list(targets).index(r["target"]),
                             r["seed"]))

    with open(out / "log.csv", "w", newline="", encoding="utf-8") as f:
        w = None
        for r in runs:
            for h in r["history"]:
                row = {"variant": r["variant"], "target": r["target"], "seed": r["seed"], **h}
                if w is None:
                    w = csv.DictWriter(f, fieldnames=list(row))
                    w.writeheader()
                w.writerow(row)

    # Métricas por corte G, por variante y objetivo.
    table = []
    for v in cfg["variants"]:
        for t in targets:
            rs = [r for r in runs if r["variant"] == v and r["target"] == t]
            for G in cfg["checkpoints"]:
                hs = [at(r["history"], G) for r in rs]
                d = np.array([-h["best"] for h in hs])
                first = [next((h["generation"] for h in r["history"] if h["best"] == 0), None) for r in rs]
                table.append({"variant": v, "target": t, "G": G, "evaluations": hs[0]["evaluations"],
                              "found": int((d == 0).sum()), "runs": len(rs),
                              "distance_median": float(np.median(d)), "distance_mean": float(d.mean()),
                              "distinct_mean": float(np.mean([h["distinct"] for h in hs])),
                              "depth_mean": float(np.mean([h["mean_depth"] for h in hs])),
                              "found_generation_median": float(np.median([x for x in first if x is not None]))
                              if any(x is not None for x in first) else None})
    with open(out / "cortes.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)

    Gs = cfg["checkpoints"]
    for v in cfg["variants"]:
        print(f"\n=== {v}: encontrados / distancia mediana del mejor ===")
        print(f"{'objetivo':18s} " + " ".join(f"{'G=' + str(G):>12s}" for G in Gs))
        for t in list(targets) + ["TOTAL"]:
            cells = []
            for G in Gs:
                rows = [x for x in table if x["variant"] == v and x["G"] == G and (t == "TOTAL" or x["target"] == t)]
                fnd, n = sum(x["found"] for x in rows), sum(x["runs"] for x in rows)
                med = np.median([x["distance_median"] for x in rows])
                cells.append(f"{fnd:3d}/{n:<3d} {med:4.1f}")
            print(f"{t:18s} " + " ".join(f"{c:>12s}" for c in cells))
        if len(cfg["variants"]) > 1:
            continue
        vr = [r for r in runs if r["variant"] == v]
        slug = v.replace(" ", "_")
        plot_distance(vr, targets, cfg["budget_generations"], out / "plots" / f"distancia_{slug}")
        plot_found_diversity(vr, targets, out / "plots" / f"encontrado_diversidad_{slug}")
    # Comparación de variantes (paso 3 en adelante): cada una frente a la base al final.
    if "groups" in cfg:
        rng = np.random.default_rng(0)
        final = {v: [(-r["history"][-1]["best"], r["target"]) for r in runs if r["variant"] == v]
                 for v in cfg["variants"]}
        base = final["base"]
        comps_all = []
        print("\n=== Comparación con la base al final (mismo presupuesto) ===")
        print(f"{'variante':22s} {'evals':>6s} {'exactos':>8s} {'dist. media':>12s}  p (vs base)   exactos por objetivo")
        for v in cfg["variants"]:
            d = np.array([x for x, _ in final[v]])
            ev = [r for r in runs if r["variant"] == v][0]["history"][-1]["evaluations"]
            p = 1.0 if v == "base" else stratified_permutation(
                d, [x for x, _ in base], [t for _, t in final[v]], [t for _, t in base], rng)
            per_t = " ".join(str(sum(x == 0 for x, t in final[v] if t == tn)) for tn in targets)
            comps_all.append({"variant": v, "evaluations": ev, "found": int((d == 0).sum()), "runs": len(d),
                              "distance_mean": float(d.mean()),
                              "diff": float(d.mean() - np.mean([x for x, _ in base])), "p": p})
            ptxt = "-" if v == "base" else f"{p:.4f}"
            print(f"{v:22s} {ev:6d} {int((d == 0).sum()):4d}/{len(d):<3d} {d.mean():12.2f}  "
                  f"{ptxt}{' *' if p < 0.05 else '  '}   {per_t}")
        with open(out / "comparacion.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(comps_all[0]))
            w.writeheader()
            w.writerows(comps_all)
        for group in cfg["groups"]:
            vs = ["base"] + [v for v, x in cfg["variants"].items() if x.get("group") == group]
            comps = [c for c in comps_all if c["variant"] in vs[1:]]
            slug = group.replace(" ", "_").replace("ó", "o").replace("é", "e").replace("á", "a")
            plot_group([r for r in runs if r["variant"] in vs], group, vs, targets, comps,
                       out / "plots" / slug)
    print(f"\nResultados en {out}")


if __name__ == "__main__":
    main(sys.argv[1])
