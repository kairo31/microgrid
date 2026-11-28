import json
import os
import numpy as np
from stable_baselines3 import PPO, SAC

from mg_env import MicrogridEnv, RuleBasedPolicy
from rl_common import SOC0_EVAL, load_data, make_config, sb3_predict

def run_episode(predict_fn, ds, cfg, day_idx: int, soc0: float = SOC0_EVAL) -> dict:
    env = MicrogridEnv(ds, cfg)
    obs, _ = env.reset(seed=int(day_idx), options={"day": int(day_idx), "soc0": soc0})
    steps = []
    done = False
    step_idx = 0
    while not done:
        action = predict_fn(obs)
        obs, reward, term, trunc, info = env.step(action)
        done = term or trunc
        hour = round(step_idx * cfg.dt_h, 2)
        step_cost = float(
            info.get("cost_fuel", 0.0)
            + info.get("cost_start", 0.0)
            + info.get("cost_aging", 0.0)
            + info.get("cost_ens", 0.0)
        )
        steps.append({
            "step": step_idx,
            "hour": hour,
            "p_load": round(float(info["p_load"]), 3),
            "p_pv": round(float(info["p_pv"]), 3),
            "p_hydro": round(float(info["p_hydro"]), 3),
            "p_gen": round(float(info["p_gen"]), 3),
            "p_bat": round(float(info["p_bat"]), 3),       # >0 discharge, <0 charge
            "p_flex": round(float(info["p_flex"]), 3),
            "p_unmet": round(float(info["p_unmet"]), 3),
            "p_dump": round(float(info["p_dump"]), 3),
            "soc": round(float(info["soc"]), 4),
            "gen_on": bool(info["gen_on"]),
            "flex_rem": round(float(info["flex_rem"]), 3),
            "step_cost": round(step_cost, 3),
        })
        step_idx += 1

    summary = {k: round(float(v), 3) for k, v in info["episode_summary"].items() if isinstance(v, (int, float, np.floating, np.integer))}
    return {"day_index": int(day_idx), "summary": summary, "steps": steps}

def pick_best_seed(results_path: str, default_seed: int = 100) -> int:
    if not os.path.exists(results_path):
        return default_seed
    with open(results_path) as f:
        res = json.load(f)
    per_seed = res.get("per_seed", {})
    if not per_seed:
        return default_seed
    best_s = min(per_seed.keys(), key=lambda s: per_seed[s]["test"]["daily_cost"])
    return int(best_s)

def main():
    cfg = make_config("sedang")
    splits, shifts = load_data("S2", cfg, seed=0)

    sac_seed = pick_best_seed("out/results_sac_S2_small_sedang.json", 100)
    ppo_seed = pick_best_seed("out/results_ppo_S2_small_sedang.json", 100)

    sac_model = SAC.load(f"out/sac_S2_small_sedang_seed{sac_seed}.zip", device="cpu")
    ppo_model = PPO.load(f"out/ppo_S2_small_sedang_seed{ppo_seed}.zip", device="cpu")
    rule_policy = RuleBasedPolicy(cfg)

    policies = {
        "sac": {"label": f"SAC (Seed {sac_seed})", "fn": sb3_predict(sac_model)},
        "ppo": {"label": f"PPO (Seed {ppo_seed})", "fn": sb3_predict(ppo_model)},
        "rule": {"label": "Rule-Based Heuristic", "fn": rule_policy},
    }

    scenarios = {
        "test_normal": {"label": "Hari Uji Normal", "ds": splits["test"], "day": 0},
        "hujan_lebat": {"label": "Shift: Hujan Lebat", "ds": shifts["hujan_lebat"], "day": 0},
        "kemarau_ekstrem": {"label": "Shift: Kemarau Ekstrem", "ds": shifts["kemarau_ekstrem"], "day": 0},
        "beban_naik": {"label": "Shift: Beban Naik", "ds": shifts["beban_naik"], "day": 0},
        "pltmh_padam": {"label": "Shift: PLTMH Padam", "ds": shifts["pltmh_padam"], "day": 0},
    }

    payload = {
        "meta": {
            "project": "Microgrid Desa-01 RL Dispatch",
            "dt_h": float(cfg.dt_h),
            "steps_per_day": int(cfg.steps),
            "bat_capacity_kwh": float(cfg.bat_capacity_kwh),
            "soc_min": float(cfg.soc_min),
            "soc_max": float(cfg.soc_max),
            "gen_rated_kw": float(cfg.gen_rated_kw),
            "sac_best_seed": sac_seed,
            "ppo_best_seed": ppo_seed,
        },
        "scenarios": {},
    }

    for sc_key, sc_info in scenarios.items():
        ds = sc_info["ds"]
        day_idx = sc_info["day"]
        payload["scenarios"][sc_key] = {
            "label": sc_info["label"],
            "policies": {},
        }
        for pol_key, pol_info in policies.items():
            ep = run_episode(pol_info["fn"], ds, cfg, day_idx=day_idx)
            payload["scenarios"][sc_key]["policies"][pol_key] = {
                "label": pol_info["label"],
                **ep,
            }
            print(f"[{sc_key:16s}] {pol_info['label']:22s} -> {ep['summary']['daily_cost']:7.2f} kRp/hari")

    os.makedirs("out", exist_ok=True)
    out_file = "out/replay_data.json"
    with open(out_file, "w") as f:
        json.dump(payload, f, indent=2)
    print("\nBerhasil mengekspor:", out_file)

if __name__ == "__main__":
    main()
