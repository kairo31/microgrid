"""Hitung biaya baseline per hari: diesel-only, rule-based, dan MILP perfect-foresight.

Hasil disimpan ke ``baselines_<skenario>_<harga>.json`` dan dipakai ``train_final.py``
untuk menghitung optimality gap terhadap MILP (batas bawah).

Contoh: python evaluate_baselines.py --scenario S2 --out out
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

from mg_config import FUEL_PRICE_SCENARIOS
from mg_env import DieselOnlyPolicy, RuleBasedPolicy, without_renewables
from mg_milp import solve_day_milp
from rl_common import (SCENARIOS, SOC0_EVAL, evaluate, load_data, make_config,
                       mean_summary, pick_days)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scenario", choices=list(SCENARIOS), default="S2")
    ap.add_argument("--fuel", choices=list(FUEL_PRICE_SCENARIOS), default="sedang")
    ap.add_argument("--max-days", type=int, default=None, help="batasi hari per set (uji cepat)")
    ap.add_argument("--data-seed", type=int, default=0)
    ap.add_argument("--out", default="out")
    return ap.parse_args(argv)


def main(argv=None) -> dict:
    args = parse_args(argv)
    cfg = make_config(args.fuel)
    splits, shifts = load_data(args.scenario, cfg, seed=args.data_seed)
    sets = {"val": splits["val"], "test": splits["test"],
            **{f"shift_{k}": v for k, v in shifts.items()}}
    out = {}
    for name, ds in sets.items():
        days = pick_days(ds, args.max_days)
        rule = evaluate(RuleBasedPolicy(cfg), ds, cfg, days)
        diesel = evaluate(DieselOnlyPolicy(cfg), without_renewables(ds), cfg, days)
        milp = [solve_day_milp(ds, int(d), soc0=SOC0_EVAL, cfg=cfg)["cost"] for d in days]
        out[name] = {
            "days": [int(d) for d in days],
            "diesel_only": [r["daily_cost"] for r in diesel],
            "rule_based": [r["daily_cost"] for r in rule],
            "milp": [float(c) for c in milp],
            "mean": {"diesel_only": float(np.mean([r["daily_cost"] for r in diesel])),
                     "rule_based": mean_summary(rule)["daily_cost"],
                     "milp": float(np.mean(milp)),
                     "rule_ens_kwh": mean_summary(rule)["ens_kwh"],
                     "rule_fuel_l": mean_summary(rule)["fuel_l"]},
        }
        m = out[name]["mean"]
        print(f"{name:22s} diesel {m['diesel_only']:8.1f}  rule {m['rule_based']:8.1f}  "
              f"milp {m['milp']:8.1f}  (kRp/hari, {len(days)} hari)")
    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, f"baselines_{args.scenario}_{args.fuel}.json")
    with open(path, "w") as f:
        json.dump(out, f)
    print("tersimpan:", path)
    return out


if __name__ == "__main__":
    main()
