"""Kalibrasi reward_scale dan VoLL (c_ens) memakai baseline dan MILP.

1. reward_scale: dibuat ~ 1 / biaya harian diesel-only rata-rata (hari train), agar return
   per episode berorde 1 dan ent_coef SAC tidak membutuhkan rentang ekstrem.
2. VoLL: sweep c_ens pada set kegagalan PLTMH (S2) dan hari-hari S1. Pilih VoLL terkecil
   yang membuat MILP menekan energi tak terlayani (ENS) mendekati minimum, supaya agen
   tidak memilih padam demi menghemat solar. c_flex dijaga di 0,8 x c_ens (< c_ens).

Contoh: python calibrate.py --days 12
"""
from __future__ import annotations

import argparse
from dataclasses import replace

import numpy as np

from mg_config import FUEL_PRICE_SCENARIOS
from mg_data import generate_dataset
from mg_env import DieselOnlyPolicy, MicrogridEnv, rollout, without_renewables
from mg_milp import solve_day_milp
from rl_common import SCENARIOS, load_data, make_config, pick_days


def milp_ens(ds, cfg, days):
    """ENS (kWh), liter solar, dan biaya MILP rata-rata per hari."""
    env = MicrogridEnv(ds, cfg)
    ens, fuel, cost = [], [], []
    for d in days:
        sol = solve_day_milp(ds, int(d), soc0=0.6, cfg=cfg)
        env.reset(seed=0, options={"day": int(d), "soc0": 0.6})
        for k in range(cfg.steps):
            *_, info = env.step(np.array([sol["a_bat"][k], sol["a_gen"][k], sol["a_flex"][k]]))
        s = info["episode_summary"]
        ens.append(s["ens_kwh"]); fuel.append(s["fuel_l"]); cost.append(sol["cost"])
    return float(np.mean(ens)), float(np.mean(fuel)), float(np.mean(cost))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--days", type=int, default=12)
    ap.add_argument("--fuel", choices=list(FUEL_PRICE_SCENARIOS), default="sedang")
    ap.add_argument("--voll", type=float, nargs="+", default=[0.5, 1, 2, 5, 10, 20, 50, 100])
    args = ap.parse_args(argv)

    cfg = make_config(args.fuel)
    splits, shifts = load_data("S2", cfg)
    train = splits["train"]
    days = pick_days(train, args.days)
    env_d = MicrogridEnv(without_renewables(train), cfg)
    diesel = [rollout(env_d, DieselOnlyPolicy(cfg), int(d))[0]["daily_cost"] for d in days]
    mean_d = float(np.mean(diesel))
    print(f"Diesel-only rata-rata: {mean_d:.0f} kRp/hari -> reward_scale disarankan = 1/{mean_d:.0f} "
          f"= {1.0 / mean_d:.2e} (saat ini {cfg.reward_scale:.2e})\n")

    cases = {"S2 pltmh_padam": (shifts["pltmh_padam"], "S2"),
             "S1 val": (load_data("S1", cfg)[0]["val"], "S1")}
    print(f"Sweep VoLL (c_flex = 0,8 x c_ens), harga solar '{args.fuel}':")
    print(f"{'kasus':16s} {'c_ens':>6s} {'ENS kWh':>9s} {'solar L':>9s} {'biaya':>8s}")
    for label, (ds, _) in cases.items():
        d_days = pick_days(ds, args.days)
        for v in args.voll:
            c = replace(cfg, c_ens=v, c_flex=0.8 * v)
            ens, fuel, cost = milp_ens(ds, c, d_days)
            print(f"{label:16s} {v:6.1f} {ens:9.2f} {fuel:9.1f} {cost:8.1f}")
        print()
    print("Ambang: c_ens terkecil di mana ENS MILP mencapai plateau (nol). Pilih beberapa kali di atasnya\n"
          f"(biaya energi diesel marjinal sekitar {cfg.lambda_ref:.1f} kRp/kWh); c_ens = 50 memberi margin ~5x.")


if __name__ == "__main__":
    main()
