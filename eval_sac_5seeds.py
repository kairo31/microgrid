import csv
import json
import os
import numpy as np
from stable_baselines3 import SAC
from train_final import (
    _gap,
    bootstrap_ci,
    evaluate,
    load_data,
    make_config,
    mean_summary,
    pick_days,
    sb3_predict,
)

def main():
    params_path = "out/best_sac_S2_small_sedang.json"
    baselines_path = "out/baselines_S2_sedang.json"
    out_dir = "out"
    seeds = [100, 101, 102, 103, 104]

    with open(params_path) as f:
        best = json.load(f)

    algo, scenario, arch, fuel = best["algo"], best["scenario"], best["arch"], best["fuel"]
    prefix = f"{algo}_{scenario}_{arch}_{fuel}"
    cfg = make_config(fuel)
    splits, shifts = load_data(scenario, cfg, seed=0)
    eval_sets = {"test": splits["test"], **{f"shift_{k}": v for k, v in shifts.items()}}

    baselines = None
    if os.path.exists(baselines_path):
        with open(baselines_path) as f:
            baselines = json.load(f)

    per_seed = {}
    for seed in seeds:
        model_path = os.path.join(out_dir, f"{prefix}_seed{seed}.zip")
        curve_path = os.path.join(out_dir, f"curve_{prefix}_seed{seed}.csv")

        with open(curve_path) as f:
            rows_curve = list(csv.DictReader(f))
        val_final = float(rows_curve[-1]["daily_cost"])
        timesteps = int(float(rows_curve[-1]["timesteps"]))

        model = SAC.load(model_path, device="cpu")
        res = {"val_final": val_final, "timesteps": timesteps}

        for name, ds in eval_sets.items():
            days = pick_days(ds, None)
            rows = evaluate(sb3_predict(model), ds, cfg, days)
            res[name] = mean_summary(rows)
            res[name]["days"] = [int(d) for d in days]
            res[name]["daily_costs"] = [float(r["daily_cost"]) for r in rows]
            if baselines and name in baselines:
                cost_by_day = {int(d): r["daily_cost"] for d, r in zip(days, rows)}
                res[name].update(_gap(cost_by_day, baselines[name]))

        per_seed[seed] = res
        print(f"seed {seed}: val {res['val_final']:.1f}  test {res['test']['daily_cost']:.1f} kRp/hari")

    agg = {}
    for name in eval_sets:
        vals = [per_seed[s][name]["daily_cost"] for s in seeds]
        lo, hi = bootstrap_ci(vals)
        agg[name] = {
            "mean": float(np.mean(vals)),
            "std": float(np.std(vals)),
            "ci95": [lo, hi],
            "n_seeds": len(vals),
        }

    out = {"run": prefix, "params": best["model_params"], "per_seed": per_seed, "aggregate": agg}
    out_path = os.path.join(out_dir, f"results_{prefix}.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)

    print("\nTersimpan:", out_path)
    print("\n=== Ringkasan Agregat SAC (5 Seeds: 100-104) ===")
    for k, v in agg.items():
        print(f"{k:18s}: {v['mean']:.2f} ± {v['std']:.2f} kRp/hari (95% CI: [{v['ci95'][0]:.2f}, {v['ci95'][1]:.2f}])")

if __name__ == "__main__":
    main()
