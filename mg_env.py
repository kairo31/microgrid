"""Environment Gymnasium microgrid hibrida PLTMH-PLTS-baterai-genset.

Desain (proposal revisi 2, Bagian 3):
  * Dt = 10 menit, T = 144, jendela episode 12:00 -> 12:00.
  * Aksi (3 variabel kontinu dalam [-1, 1]):
      a_bat  -> daya baterai +-bat_pmax_kw
      a_gen  -> <= 0 genset mati; > 0 menyala dengan P = P_min + a_gen*(P_rated - P_min)
      a_flex -> fraksi daya beban fleksibel, (a+1)/2 * flex_pmax_kw
  * Energi terbarukan diambil lebih dulu (dapat dicurtail). Kelebihan daya dibuang
    ke beban penampung (ELC) tanpa biaya. Pelepasan baterai mengikuti beban (dibatasi
    pada defisit yang ada). Jika terjadi defisit, prioritas pengurangan: pengisian
    baterai, lalu beban fleksibel, lalu beban tetap (energi tak terlayani).
  * Genset: waktu menyala/mati minimum, biaya start, kurva bahan bakar linear.
  * Reward = -(biaya_solar + start + aging + ENS + flex_tak_selesai + terminal) * scale.
  * Episode berakhir dengan ``terminated=True`` pada langkah ke-T (waktu-hari ada di
    observasi sehingga akhir horizon dapat dikenali dari state).
"""
from __future__ import annotations

from typing import Callable

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from mg_config import MicrogridConfig


# ----------------------------------------------------------------------
# Fisika murni (mudah diuji)
# ----------------------------------------------------------------------
def soc_delta(p_kw: float, cfg: MicrogridConfig) -> float:
    return ((cfg.eta_ch * max(p_kw, 0.0) - max(-p_kw, 0.0) / cfg.eta_dis)
            * cfg.dt_h / cfg.bat_capacity_kwh)


def project_battery(a_bat: float, soc: float, cfg: MicrogridConfig) -> float:
    p = float(np.clip(a_bat, -1.0, 1.0)) * cfg.bat_pmax_kw
    if p > 0.0:
        headroom = max(0.0, (cfg.soc_max - soc) * cfg.bat_capacity_kwh / (cfg.eta_ch * cfg.dt_h))
        p = min(p, headroom)
    elif p < 0.0:
        avail = max(0.0, (soc - cfg.soc_min) * cfg.bat_capacity_kwh * cfg.eta_dis / cfg.dt_h)
        p = max(p, -avail)
    return p


def project_genset(a_gen: float, gen_on: bool, gen_time: int,
                   cfg: MicrogridConfig) -> tuple[bool, float]:
    """Terapkan waktu menyala/mati minimum; kembalikan (status baru, daya kW)."""
    a = float(np.clip(a_gen, -1.0, 1.0))
    want_on = a > 0.0
    if gen_on and not want_on and gen_time < cfg.gen_min_up:
        new_on = True
    elif (not gen_on) and want_on and gen_time < cfg.gen_min_down:
        new_on = False
    else:
        new_on = want_on
    if not new_on:
        return False, 0.0
    return True, cfg.gen_min_kw + max(a, 0.0) * (cfg.gen_rated_kw - cfg.gen_min_kw)


def balance(p_load: float, p_ren: float, p_gen: float, p_bat: float, p_flex: float):
    """Neraca bus. Kembalikan (p_bat_aktual, p_flex_aktual, p_unmet, p_dump).

    Inverter baterai mengikuti beban: pelepasan dibatasi pada defisit yang ada setelah
    energi terbarukan dan genset (baterai tidak dapat membuang energi ke beban penampung).
    Kelebihan daya hanya berasal dari energi terbarukan atau genset (beban minimum).
    """
    p_ch = max(p_bat, 0.0)
    p_dis = min(max(-p_bat, 0.0), max(p_load + p_flex - p_ren - p_gen, 0.0))
    supply = p_ren + p_gen + p_dis
    need = p_load + p_flex + p_ch
    p_bat_act = p_ch if p_bat > 0 else -p_dis
    if supply >= need:
        return p_bat_act, p_flex, 0.0, supply - need
    short = need - supply
    d_ch = min(p_ch, short)
    short -= d_ch
    d_flex = min(p_flex, short)
    short -= d_flex
    p_bat_act = (p_ch - d_ch) if p_bat > 0 else -p_dis
    return p_bat_act, p_flex - d_flex, short, 0.0


# ----------------------------------------------------------------------
# Environment
# ----------------------------------------------------------------------
class MicrogridEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, dataset, config: MicrogridConfig | None = None,
                 day_sampling: str = "random", day_weights=None):
        super().__init__()
        self.cfg = config or MicrogridConfig()
        self.ds = dataset
        if day_sampling not in ("random", "sequential"):
            raise ValueError("day_sampling: 'random' atau 'sequential'")
        self.day_sampling = day_sampling
        self._next_day = 0
        self.day_p = None
        if day_weights is not None:      # bobot pengambilan hari untuk sampling acak (latihan)
            w = np.asarray(day_weights, dtype=float)
            if w.shape != (len(dataset),) or np.any(w < 0) or w.sum() <= 0:
                raise ValueError("day_weights harus non-negatif, panjang = jumlah hari")
            self.day_p = w / w.sum()
        n_obs = 10 + (3 * len(self.cfg.forecast_horizons) if self.cfg.use_forecast else 0)
        self.observation_space = spaces.Box(-1.0, 2.0, shape=(n_obs,), dtype=np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, shape=(3,), dtype=np.float32)

    def _obs(self) -> np.ndarray:
        cfg, T = self.cfg, self.cfg.steps
        k = min(self.k, T - 1)
        hour = (cfg.episode_start_hour + k * cfg.dt_h) % 24.0
        ang = 2.0 * np.pi * hour / 24.0
        obs = [np.sin(ang), np.cos(ang), self.soc,
               self._load[k] / cfg.p_load_ref_kw, self._pv[k] / cfg.pv_peak_kw,
               self._hy[k] / cfg.hydro_rated_kw, float(self.gen_on),
               min(self.gen_time, T) / T, self.flex_rem / cfg.flex_ref_kwh, (T - self.k) / T]
        if cfg.use_forecast:
            for hz in cfg.forecast_horizons:
                j = min(k + hz, T - 1)
                for arr, ref, sig in ((self._pv, cfg.pv_peak_kw, cfg.pv_forecast_noise),
                                      (self._hy, cfg.hydro_rated_kw, cfg.hydro_forecast_noise),
                                      (self._load, cfg.p_load_ref_kw, cfg.load_forecast_noise)):
                    f = arr[j] * (1.0 + sig * self.np_random.standard_normal())
                    obs.append(max(f, 0.0) / ref)
        return np.clip(np.asarray(obs, dtype=np.float32),
                       self.observation_space.low, self.observation_space.high)

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        options = options or {}
        n = len(self.ds)
        if "day" in options:
            day = int(options["day"])
        elif self.day_sampling == "sequential":
            day = self._next_day
            self._next_day = (self._next_day + 1) % n
        elif self.day_p is not None:
            day = int(self.np_random.choice(n, p=self.day_p))
        else:
            day = int(self.np_random.integers(n))
        if not 0 <= day < n:
            raise IndexError(f"day {day} di luar rentang [0, {n})")
        cfg = self.cfg
        self.day = day
        self._load, self._pv, self._hy = self.ds.p_load[day], self.ds.p_pv[day], self.ds.p_hydro[day]
        self.flex_total = float(self.ds.flex_kwh[day])
        self.flex_rem = self.flex_total
        self.soc = float(options.get("soc0", self.np_random.uniform(*cfg.soc0_range)))
        self.soc0 = self.soc
        self.gen_on = False
        self.gen_time = cfg.gen_min_down      # boleh langsung menyala di awal
        self.k = 0
        self._acc = dict(fuel=0.0, start=0.0, aging=0.0, ens=0.0, flex=0.0, term=0.0,
                         ens_kwh=0.0, fuel_l=0.0, gen_steps=0, starts=0,
                         thr=0.0, dump_kwh=0.0, ren_kwh=0.0)
        return self._obs(), {"day": day, "soc0": self.soc0}

    def step(self, action):
        cfg, T, dt = self.cfg, self.cfg.steps, self.cfg.dt_h
        k = self.k
        a = np.nan_to_num(np.asarray(action, dtype=np.float64).reshape(-1))
        p_load, p_pv, p_hy = float(self._load[k]), float(self._pv[k]), float(self._hy[k])

        new_on, p_gen = project_genset(a[1], self.gen_on, self.gen_time, cfg)
        started = new_on and not self.gen_on
        p_bat_req = project_battery(a[0], self.soc, cfg)
        f_frac = (float(np.clip(a[2], -1.0, 1.0)) + 1.0) / 2.0
        p_flex_req = min(f_frac * cfg.flex_pmax_kw, self.flex_rem / dt)

        p_bat, p_flex, p_unmet, p_dump = balance(p_load, p_pv + p_hy, p_gen, p_bat_req, p_flex_req)

        self.soc = float(np.clip(self.soc + soc_delta(p_bat, cfg), cfg.soc_min, cfg.soc_max))
        self.flex_rem = max(0.0, self.flex_rem - p_flex * dt)
        self.gen_time = 1 if new_on != self.gen_on else min(self.gen_time + 1, T)
        self.gen_on = new_on

        fuel_l = ((cfg.gen_fuel_a * p_gen + cfg.gen_fuel_b * cfg.gen_rated_kw) * dt) if new_on else 0.0
        c_fuel = cfg.fuel_price * fuel_l
        c_start = cfg.c_start if started else 0.0
        c_aging = cfg.c_bat * abs(p_bat) * dt
        c_ens = cfg.c_ens * p_unmet * dt

        self.k += 1
        terminated = self.k >= T
        c_flex = c_term = 0.0
        if terminated:
            c_flex = cfg.c_flex * self.flex_rem
            c_term = cfg.lambda_ref * cfg.bat_capacity_kwh * max(0.0, self.soc0 - self.soc)

        cost = c_fuel + c_start + c_aging + c_ens + c_flex + c_term
        acc = self._acc
        acc["fuel"] += c_fuel; acc["start"] += c_start; acc["aging"] += c_aging
        acc["ens"] += c_ens; acc["flex"] += c_flex; acc["term"] += c_term
        acc["ens_kwh"] += p_unmet * dt; acc["fuel_l"] += fuel_l
        acc["gen_steps"] += int(new_on); acc["starts"] += int(started)
        acc["thr"] += abs(p_bat) * dt; acc["dump_kwh"] += p_dump * dt
        acc["ren_kwh"] += (p_pv + p_hy) * dt

        info = {
            "p_load": p_load, "p_pv": p_pv, "p_hydro": p_hy, "p_gen": p_gen,
            "p_bat": p_bat, "p_flex": p_flex, "p_unmet": p_unmet, "p_dump": p_dump,
            "soc": self.soc, "gen_on": new_on, "flex_rem": self.flex_rem,
            "cost_fuel": c_fuel, "cost_start": c_start, "cost_aging": c_aging,
            "cost_ens": c_ens, "cost_flex": c_flex, "cost_term": c_term, "cost_total": cost,
        }
        if terminated:
            info["episode_summary"] = {
                "day": self.day,
                "daily_cost": acc["fuel"] + acc["start"] + acc["aging"] + acc["ens"] + acc["flex"] + acc["term"],
                "cost_fuel": acc["fuel"], "cost_start": acc["start"], "cost_aging": acc["aging"],
                "cost_ens": acc["ens"], "cost_flex": acc["flex"], "cost_term": acc["term"],
                "ens_kwh": acc["ens_kwh"], "fuel_l": acc["fuel_l"],
                "gen_hours": acc["gen_steps"] * dt, "gen_starts": acc["starts"],
                "efc_bat": acc["thr"] / (2.0 * cfg.bat_capacity_kwh),
                "flex_unfinished_kwh": self.flex_rem, "dump_kwh": acc["dump_kwh"],
                "ren_kwh": acc["ren_kwh"], "soc_end": self.soc,
            }
        return self._obs(), float(-cost * cfg.reward_scale), terminated, False, info


# ----------------------------------------------------------------------
# Kebijakan rujukan (dasar Fase 2) dan utilitas rollout
# ----------------------------------------------------------------------
class RuleBasedPolicy:
    """Energi terbarukan lebih dulu; genset cycle-charging (nyala bila SoC < 30%,
    mati bila SoC > 80%, daya penuh); beban fleksibel dijalankan saat surplus atau
    mendekati batas waktu."""

    def __init__(self, cfg: MicrogridConfig | None = None, soc_on=0.3, soc_off=0.8):
        self.cfg, self.soc_on, self.soc_off = cfg or MicrogridConfig(), soc_on, soc_off

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        c = self.cfg
        soc = obs[2]
        load = obs[3] * c.p_load_ref_kw
        ren = obs[4] * c.pv_peak_kw + obs[5] * c.hydro_rated_kw
        gen_on = obs[6] > 0.5
        flex_rem = obs[8] * c.flex_ref_kwh
        hours_left = obs[9] * c.steps * c.dt_h

        next_on = (soc < self.soc_on) if not gen_on else (soc <= self.soc_off)
        a_gen = 1.0 if next_on else -1.0
        p_gen = c.gen_rated_kw if next_on else 0.0

        need_h = flex_rem / c.flex_pmax_kw
        run_flex = flex_rem > 1e-6 and ((ren - load > 0.5) or hours_left <= 1.3 * need_h + 0.5)
        p_flex = c.flex_pmax_kw if run_flex else 0.0
        net = load + p_flex - ren - p_gen
        a_bat = float(np.clip(-net / c.bat_pmax_kw, -1.0, 1.0))
        return np.array([a_bat, a_gen, 1.0 if run_flex else -1.0], dtype=np.float32)


def without_renewables(ds):
    """Salinan dataset tanpa PLTS dan PLTMH (untuk baseline diesel-only)."""
    from mg_data import MGDataset
    return MGDataset(ds.p_load, np.zeros_like(ds.p_pv), np.zeros_like(ds.p_hydro),
                     ds.flex_kwh, {**ds.meta, "renewables": False})


class DieselOnlyPolicy:
    """Genset melayani seluruh beban mengikuti permintaan; flex dijalankan segera."""

    def __init__(self, cfg: MicrogridConfig | None = None):
        self.cfg = cfg or MicrogridConfig()

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        c = self.cfg
        load = obs[3] * c.p_load_ref_kw
        flex_rem = obs[8] * c.flex_ref_kwh
        run_flex = flex_rem > 1e-6
        target = load + (c.flex_pmax_kw if run_flex else 0.0)
        span = c.gen_rated_kw - c.gen_min_kw
        a_gen = float(np.clip((target - c.gen_min_kw) / span, 1e-6, 1.0))
        return np.array([0.0, a_gen, 1.0 if run_flex else -1.0], dtype=np.float32)


def rollout(env: MicrogridEnv, policy: Callable[[np.ndarray], np.ndarray], day: int,
            soc0: float = 0.6, seed: int = 0):
    """Jalankan satu episode; kembalikan (ringkasan, log per langkah)."""
    obs, _ = env.reset(seed=seed, options={"day": day, "soc0": soc0})
    keys = ("p_load", "p_pv", "p_hydro", "p_gen", "p_bat", "p_flex", "p_unmet", "p_dump",
            "soc", "gen_on", "flex_rem", "cost_fuel", "cost_start", "cost_aging",
            "cost_ens", "cost_flex", "cost_term", "cost_total")
    log = {k: [] for k in keys}
    done = False
    while not done:
        obs, _, term, trunc, info = env.step(policy(obs))
        for k in keys:
            log[k].append(info[k])
        done = term or trunc
    return info["episode_summary"], {k: np.asarray(v) for k, v in log.items()}
