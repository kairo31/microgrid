"""Utilitas bersama untuk tuning dan pelatihan SAC/PPO pada microgrid."""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from mg_config import FUEL_PRICE_SCENARIOS, MicrogridConfig
from mg_data import make_shift_sets, make_splits
from mg_env import MicrogridEnv

SCENARIOS = {"S1": False, "S2": True}   # nilai = with_hydro
SOC0_EVAL = 0.6                          # SoC awal tetap untuk evaluasi yang dapat dibandingkan
SUM_KEYS = ("daily_cost", "ens_kwh", "fuel_l", "gen_hours", "gen_starts",
            "efc_bat", "flex_unfinished_kwh", "dump_kwh")


def make_config(fuel: str = "sedang", **overrides) -> MicrogridConfig:
    return replace(MicrogridConfig(), fuel_price=FUEL_PRICE_SCENARIOS[fuel], **overrides)


def load_data(scenario: str, cfg: MicrogridConfig, seed: int = 0):
    """Kembalikan (splits train/val/test, set shift) untuk skenario S1 atau S2."""
    with_hydro = SCENARIOS[scenario]
    return (make_splits(seed=seed, with_hydro=with_hydro, cfg=cfg),
            make_shift_sets(with_hydro=with_hydro, cfg=cfg))


def pick_days(ds, n=None) -> np.ndarray:
    """Pilih ``n`` hari tersebar merata (semua hari bila n None)."""
    if n is None or n >= len(ds):
        return np.arange(len(ds))
    return np.unique(np.linspace(0, len(ds) - 1, n).round().astype(int))


def hard_day_weights(ds, cfg: MicrogridConfig, factor: float = 4.0, threshold: float = 100.0):
    """Bobot hari latih: hari 'sulit' (biaya rule-based > ``threshold`` kRp) dikali ``factor``.

    Hanya untuk data LATIH. Evaluasi (val/test/shift) selalu memakai distribusi asli.
    """
    from mg_env import RuleBasedPolicy
    cost = np.array([r["daily_cost"] for r in evaluate(RuleBasedPolicy(cfg), ds, cfg)])
    return np.where(cost > threshold, float(factor), 1.0)


def make_env(ds, cfg: MicrogridConfig, day_weights=None):
    from stable_baselines3.common.monitor import Monitor
    return Monitor(MicrogridEnv(ds, cfg, day_sampling="random", day_weights=day_weights))


def build_model(algo: str, params: dict, env, seed: int, arch: str = "small",
                device: str = "cpu"):
    """Bangun SAC atau PPO. ``arch``: 'small' (64x64 untuk keduanya) atau 'default' SB3."""
    from stable_baselines3 import PPO, SAC

    common = dict(seed=seed, device=device, verbose=0)
    if arch == "small":
        common["policy_kwargs"] = dict(net_arch=[64, 64])
    elif arch != "default":
        raise ValueError("arch: 'small' atau 'default'")
    p = dict(params)
    if algo == "sac":
        return SAC("MlpPolicy", env, learning_starts=1000, train_freq=1, **p, **common)
    if algo == "ppo":
        return PPO("MlpPolicy", env, batch_size=64, n_epochs=10, **p, **common)
    raise ValueError("algo: 'sac' atau 'ppo'")


def evaluate(predict, ds, cfg: MicrogridConfig, days=None, soc0: float = SOC0_EVAL) -> list[dict]:
    """Jalankan kebijakan deterministik pada ``days``; kembalikan ringkasan per episode."""
    env = MicrogridEnv(ds, cfg)
    days = np.arange(len(ds)) if days is None else days
    rows = []
    for d in days:
        obs, _ = env.reset(seed=int(d), options={"day": int(d), "soc0": soc0})
        done = False
        while not done:
            obs, _, term, trunc, info = env.step(predict(obs))
            done = term or trunc
        rows.append(info["episode_summary"])
    return rows


def mean_summary(rows: list[dict]) -> dict:
    return {k: float(np.mean([r[k] for r in rows])) for k in SUM_KEYS}


def sb3_predict(model):
    return lambda obs: model.predict(obs, deterministic=True)[0]


def bootstrap_ci(values, n_boot: int = 5000, alpha: float = 0.05, seed: int = 0):
    """CI bootstrap persentil untuk rata-rata (mis. lintas seed)."""
    v = np.asarray(values, dtype=float)
    if len(v) < 2:
        return float(v.mean()), float(v.mean())
    rng = np.random.default_rng(seed)
    means = rng.choice(v, size=(n_boot, len(v)), replace=True).mean(axis=1)
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))
