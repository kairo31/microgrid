"""Tuning hyperparameter SAC atau PPO dengan Optuna (budget identik untuk keduanya).

Keadilan: jumlah trial, timestep per run, seed per trial, hari validasi, sampler (TPE),
dan pruner (Median) sama untuk kedua algoritma; hanya ruang pencarian yang berbeda.
Objektif = rata-rata biaya harian (kRp/hari) pada hari-hari validation (diminimalkan).

Tahan putus sesi: storage SQLite persisten dan ``load_if_exists``. ``--n-trials`` adalah
TARGET TOTAL trial selesai; menjalankan ulang melanjutkan sisanya. ``--timeout`` (detik)
menghentikan dengan rapi sebelum sesi habis.

Contoh:
    python train_optuna.py --algo sac --scenario S2 --n-trials 40 --timesteps 100000 \
        --seeds 2 --timeout 36000 --out out
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

from rl_common import (SCENARIOS, build_model, evaluate, hard_day_weights, load_data,
                       make_config, make_env, mean_summary, pick_days, sb3_predict)
from mg_config import FUEL_PRICE_SCENARIOS


def suggest_params(trial, algo: str) -> dict:
    """Ruang pencarian dideklarasikan sebelum eksperimen (proposal, Bagian 5.2)."""
    if algo == "sac":
        if trial.suggest_categorical("ent_mode", ["auto", "fixed"]) == "auto":
            ent = "auto"
        else:
            ent = trial.suggest_float("ent_coef", 1e-3, 0.3, log=True)
        return dict(
            learning_rate=trial.suggest_float("learning_rate", 1e-5, 1e-3, log=True),
            gamma=trial.suggest_float("gamma", 0.95, 0.9999),
            buffer_size=trial.suggest_categorical("buffer_size", [100_000, 300_000, 1_000_000]),
            tau=trial.suggest_float("tau", 0.005, 0.05, log=True),
            ent_coef=ent,
            batch_size=trial.suggest_categorical("batch_size", [64, 128, 256]),
            gradient_steps=trial.suggest_categorical("gradient_steps", [1, 2, 4]),
        )
    if algo == "ppo":
        return dict(
            learning_rate=trial.suggest_float("learning_rate", 1e-5, 1e-3, log=True),
            gamma=trial.suggest_float("gamma", 0.95, 0.9999),
            clip_range=trial.suggest_float("clip_range", 0.1, 0.3),
            n_steps=trial.suggest_categorical("n_steps", [512, 1024, 2048]),
            gae_lambda=trial.suggest_float("gae_lambda", 0.9, 0.99),
            ent_coef=trial.suggest_float("ent_coef", 1e-8, 0.05, log=True),
        )
    raise ValueError("algo: 'sac' atau 'ppo'")


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--algo", choices=["sac", "ppo"], required=True)
    ap.add_argument("--scenario", choices=list(SCENARIOS), default="S2")
    ap.add_argument("--fuel", choices=list(FUEL_PRICE_SCENARIOS), default="sedang")
    ap.add_argument("--arch", choices=["small", "default"], default="small")
    ap.add_argument("--n-trials", type=int, default=40, help="target total trial selesai")
    ap.add_argument("--timesteps", type=int, default=100_000, help="timestep per run (per seed)")
    ap.add_argument("--n-checks", type=int, default=4, help="jumlah titik evaluasi/pruning per run")
    ap.add_argument("--seeds", type=int, default=2, help="seed per trial")
    ap.add_argument("--val-days", type=int, default=20)
    ap.add_argument("--sde-freq", type=int, default=0,
                    help="gSDE (eksplorasi berkorelasi waktu) dengan resampling tiap N langkah; "
                         "0 = mati. Berlaku sama untuk SAC dan PPO")
    ap.add_argument("--oversample-hard", type=float, default=1.0,
                    help="bobot hari defisit pada data latih (1 = mati); evaluasi tidak dipengaruhi")
    ap.add_argument("--timeout", type=float, default=None, help="detik; berhenti rapi setelah ini")
    ap.add_argument("--n-jobs", type=int, default=1)
    ap.add_argument("--threads", type=int, default=1, help="thread PyTorch")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--data-seed", type=int, default=0)
    ap.add_argument("--sampler-seed", type=int, default=0)
    ap.add_argument("--storage", default=None, help="default: SQLite di folder --out")
    ap.add_argument("--out", default="out")
    return ap.parse_args(argv)


def main(argv=None) -> dict:
    args = parse_args(argv)
    import optuna
    import torch

    torch.set_num_threads(args.threads)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    cfg = make_config(args.fuel)
    splits, _ = load_data(args.scenario, cfg, seed=args.data_seed)
    train, val = splits["train"], splits["val"]
    val_days = pick_days(val, args.val_days)
    weights = (hard_day_weights(train, cfg, args.oversample_hard)
               if args.oversample_hard != 1.0 else None)
    chunk = max(1, args.timesteps // args.n_checks)
    seeds = list(range(args.seeds))

    os.makedirs(args.out, exist_ok=True)
    name = f"{args.algo}_{args.scenario}_{args.arch}_{args.fuel}"
    storage = args.storage or f"sqlite:///{os.path.abspath(os.path.join(args.out, 'optuna_' + name + '.db'))}"
    study = optuna.create_study(
        study_name=name, storage=storage, load_if_exists=True, direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=args.sampler_seed),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=1),
    )

    def objective(trial):
        params = suggest_params(trial, args.algo)
        if args.sde_freq:
            params.update(use_sde=True, sde_sample_freq=args.sde_freq)
        trial.set_user_attr("model_params", params)
        finals, ens, step_idx, total_ts = [], [], 0, 0
        for seed in seeds:
            model = build_model(args.algo, params, make_env(train, cfg, weights), seed, args.arch, args.device)
            for _ in range(args.n_checks):
                model.learn(total_timesteps=chunk, reset_num_timesteps=False)
                rows = evaluate(sb3_predict(model), val, cfg, val_days)
                cost = mean_summary(rows)["daily_cost"]
                trial.report(cost, step_idx)
                step_idx += 1
                if trial.should_prune():
                    raise optuna.TrialPruned()
            finals.append(cost)
            ens.append(mean_summary(rows)["ens_kwh"])
            total_ts += model.num_timesteps
        trial.set_user_attr("timesteps_total", int(total_ts))
        trial.set_user_attr("val_ens_kwh", float(np.mean(ens)))
        return float(np.mean(finals))

    done_states = (optuna.trial.TrialState.COMPLETE, optuna.trial.TrialState.PRUNED)
    finished = sum(t.state in done_states for t in study.trials)
    remaining = max(0, args.n_trials - finished)
    if remaining:
        study.optimize(objective, n_trials=remaining, timeout=args.timeout,
                       n_jobs=args.n_jobs, gc_after_trial=True)

    complete = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    result = {"study": name, "finished": sum(t.state in done_states for t in study.trials),
              "complete": len(complete)}
    study.trials_dataframe().to_csv(os.path.join(args.out, f"trials_{name}.csv"), index=False)
    if complete:
        best = study.best_trial
        result.update({
            "value_kRp_per_day": best.value, "model_params": best.user_attrs["model_params"],
            "algo": args.algo, "scenario": args.scenario, "arch": args.arch, "fuel": args.fuel,
            "budget": {"n_trials": args.n_trials, "timesteps": args.timesteps,
                       "seeds": args.seeds, "val_days": int(len(val_days)),
                       "n_checks": args.n_checks, "sde_freq": args.sde_freq,
                       "oversample_hard": args.oversample_hard, "sampler": "TPE", "pruner": "Median"},
        })
        with open(os.path.join(args.out, f"best_{name}.json"), "w") as f:
            json.dump(result, f, indent=2)
    print(json.dumps({k: v for k, v in result.items() if k != "model_params"}, indent=2))
    return result


if __name__ == "__main__":
    main()
