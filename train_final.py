"""Latih ulang hyperparameter terbaik dengan banyak seed, lalu evaluasi.

Per seed: kurva konvergensi (validation, tiap ``--eval-every`` timestep), model
tersimpan, evaluasi test dan set shift. Agregat lintas seed: rata-rata, std, dan 95%
bootstrap CI. Bila file baselines tersedia, dihitung juga optimality gap terhadap MILP.

Test set dipakai SEKALI, setelah semua pemilihan hyperparameter selesai.

Contoh:
    python train_final.py --params out/best_sac_S2_small_sedang.json --seeds 5 \
        --timesteps 500000 --eval-every 10000 --out out
"""
from __future__ import annotations

import argparse
import csv
import json
import os

import numpy as np

from mg_config import FUEL_PRICE_SCENARIOS
from rl_common import (bootstrap_ci, build_model, evaluate, hard_day_weights, load_data,
                       make_config, make_env, mean_summary, pick_days, sb3_predict)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--params", required=True, help="best_*.json dari train_optuna.py")
    ap.add_argument("--fuel", choices=list(FUEL_PRICE_SCENARIOS), default=None)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--seed-start", type=int, default=100)
    ap.add_argument("--timesteps", type=int, default=500_000)
    ap.add_argument("--eval-every", type=int, default=10_000)
    ap.add_argument("--val-days", type=int, default=20)
    ap.add_argument("--max-eval-days", type=int, default=None,
                    help="batasi hari per set test/shift (uji cepat; default semua hari)")
    ap.add_argument("--arch", choices=["small", "default"], default=None)
    ap.add_argument("--oversample-hard", type=float, default=None,
                    help="default: ikut nilai saat tuning (best_*.json)")
    ap.add_argument("--baselines", default=None, help="baselines_*.json (opsional)")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--data-seed", type=int, default=0)
    ap.add_argument("--out", default="out")
    return ap.parse_args(argv)


def make_curve_callback(val, cfg, days, every, rows):
    from stable_baselines3.common.callbacks import BaseCallback

    class CurveCallback(BaseCallback):
        def __init__(self):
            super().__init__()
            self.last = -every

        def _eval(self):
            s = mean_summary(evaluate(sb3_predict(self.model), val, cfg, days))
            rows.append({"timesteps": int(self.num_timesteps), **s})
            self.last = self.num_timesteps

        def _on_step(self) -> bool:
            if self.num_timesteps - self.last >= every:
                self._eval()
            return True

        def _on_training_end(self) -> None:
            if not rows or rows[-1]["timesteps"] != self.num_timesteps:
                self._eval()

    return CurveCallback()


def _gap(cost_by_day: dict, base: dict) -> dict:
    """Optimality gap pada hari yang dimiliki baik RL maupun baseline."""
    days = [d for d in base["days"] if d in cost_by_day]
    if not days:
        return {}
    idx = [base["days"].index(d) for d in days]
    rl = np.array([cost_by_day[d] for d in days])
    milp = np.array([base["milp"][i] for i in idx])
    rule = np.array([base["rule_based"][i] for i in idx])
    denom = float(np.mean(rule - milp))
    return {"gap_abs_vs_milp": float(np.mean(rl - milp)),
            "gap_closed_vs_rule": float((np.mean(rule) - np.mean(rl)) / denom) if denom > 1e-9 else float("nan"),
            "gap_days": len(days)}


def main(argv=None) -> dict:
    args = parse_args(argv)
    import torch

    torch.set_num_threads(args.threads)
    with open(args.params) as f:
        best = json.load(f)
    algo, scenario = best["algo"], best["scenario"]
    arch = args.arch or best["arch"]
    fuel = args.fuel or best["fuel"]
    cfg = make_config(fuel)
    splits, shifts = load_data(scenario, cfg, seed=args.data_seed)
    train, val, test = splits["train"], splits["val"], splits["test"]
    val_days = pick_days(val, args.val_days)
    ov = args.oversample_hard
    if ov is None:
        ov = best.get("budget", {}).get("oversample_hard", 1.0)
    weights = hard_day_weights(train, cfg, ov) if ov != 1.0 else None
    eval_sets = {"test": test, **{f"shift_{k}": v for k, v in shifts.items()}}
    baselines = None
    if args.baselines and os.path.exists(args.baselines):
        with open(args.baselines) as f:
            baselines = json.load(f)

    prefix = f"{algo}_{scenario}_{arch}_{fuel}"
    os.makedirs(args.out, exist_ok=True)
    per_seed = {}
    for seed in range(args.seed_start, args.seed_start + args.seeds):
        curve = []
        model = build_model(algo, best["model_params"], make_env(train, cfg, weights), seed, arch, args.device)
        cb = make_curve_callback(val, cfg, val_days, args.eval_every, curve)
        model.learn(total_timesteps=args.timesteps, callback=cb)
        model.save(os.path.join(args.out, f"{prefix}_seed{seed}"))
        with open(os.path.join(args.out, f"curve_{prefix}_seed{seed}.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(curve[0].keys()))
            w.writeheader()
            w.writerows(curve)

        res = {"val_final": curve[-1]["daily_cost"], "timesteps": int(model.num_timesteps)}
        for name, ds in eval_sets.items():
            days = pick_days(ds, args.max_eval_days)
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
        vals = [per_seed[s][name]["daily_cost"] for s in per_seed]
        lo, hi = bootstrap_ci(vals)
        agg[name] = {"mean": float(np.mean(vals)), "std": float(np.std(vals)),
                     "ci95": [lo, hi], "n_seeds": len(vals)}
    out = {"run": prefix, "params": best["model_params"], "per_seed": per_seed, "aggregate": agg}
    path = os.path.join(args.out, f"results_{prefix}.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print("tersimpan:", path)
    return out


if __name__ == "__main__":
    main()
