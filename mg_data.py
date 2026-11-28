"""Generator data eksogen microgrid: beban desa, PLTS, PLTMH (debit sungai).

Seluruh data SINTETIS. Mekanisme inti: hujan (rantai Markov basah/kering yang
bergantung musim) menurunkan clearness PV dan menaikkan debit sungai dengan lag
(waduk linear), sehingga korelasi negatif PV-hidro terbentuk secara mekanistik.
Jendela episode 12:00 -> 12:00.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field

import numpy as np

from mg_config import MicrogridConfig


@dataclass
class MGDataset:
    p_load: np.ndarray    # (D, T) kW, beban tetap (non-fleksibel)
    p_pv: np.ndarray      # (D, T) kW
    p_hydro: np.ndarray   # (D, T) kW tersedia dari PLTMH
    flex_kwh: np.ndarray  # (D,) energi beban fleksibel yang harus selesai per episode
    meta: dict = field(default_factory=dict)

    @property
    def n_days(self) -> int:
        return int(self.p_load.shape[0])

    def __len__(self) -> int:
        return self.n_days

    def take(self, idx) -> "MGDataset":
        idx = np.asarray(idx)
        return MGDataset(self.p_load[idx], self.p_pv[idx], self.p_hydro[idx],
                         self.flex_kwh[idx], {**self.meta, "subset": "take"})

    def subset(self, start: int, stop: int) -> "MGDataset":
        return self.take(np.arange(start, stop))

    def save(self, path: str) -> None:
        np.savez_compressed(path, p_load=self.p_load, p_pv=self.p_pv, p_hydro=self.p_hydro,
                            flex_kwh=self.flex_kwh, meta=json.dumps(self.meta))

    @classmethod
    def load(cls, path: str) -> "MGDataset":
        z = np.load(path, allow_pickle=False)
        return cls(z["p_load"], z["p_pv"], z["p_hydro"], z["flex_kwh"],
                   json.loads(str(z["meta"])))

    def to_frames(self, cfg: MicrogridConfig | None = None):
        """(timeseries_df, daily_df) untuk ekspor Parquet (butuh pandas)."""
        import pandas as pd

        cfg = cfg or MicrogridConfig()
        d, t = self.p_load.shape
        step = np.tile(np.arange(t), d)
        ts = pd.DataFrame({
            "day": np.repeat(np.arange(d), t), "step": step,
            "hour": (cfg.episode_start_hour + step * cfg.dt_h) % 24.0,
            "p_load_kw": self.p_load.ravel(), "p_pv_kw": self.p_pv.ravel(),
            "p_hydro_kw": self.p_hydro.ravel(),
        })
        daily = pd.DataFrame({"day": np.arange(d), "flex_kwh": self.flex_kwh})
        return ts, daily


def _gauss(x, mu, sigma):
    return np.exp(-0.5 * ((x - mu) / sigma) ** 2)


def _ar1(rng, n, rho, sigma):
    eps = rng.normal(0.0, sigma * np.sqrt(1.0 - rho ** 2), n)
    x = np.empty(n)
    x[0] = rng.normal(0.0, sigma)
    for i in range(1, n):
        x[i] = rho * x[i - 1] + eps[i]
    return x


def generate_dataset(n_days: int = 360, seed: int = 0, with_hydro: bool = True,
                     wet_bias: float = 0.0, rain_scale: float = 1.0, q_scale: float = 1.0,
                     load_scale: float = 1.0, n_outage_blocks: int = 0,
                     start_doy: int = 0, wet_peak_doy: int = 0,
                     cfg: MicrogridConfig | None = None) -> MGDataset:
    """Bangkitkan ``n_days`` episode. ``with_hydro=False`` menghasilkan skenario S1."""
    cfg = cfg or MicrogridConfig()
    rng = np.random.default_rng(seed)
    T, dt = cfg.steps, cfg.dt_h
    n_cal = n_days + 2
    n = n_cal * T
    h = np.arange(T) * dt

    # --- musim & hujan ---
    doy = (start_doy + np.arange(n_cal)) % 365
    s = 0.5 * (1.0 + np.cos(2.0 * np.pi * (doy - wet_peak_doy) / 365.0))  # 1 = puncak hujan
    w = np.clip(0.25 + 0.55 * s + wet_bias, 0.05, 0.95)
    wet = np.zeros(n_cal, dtype=bool)
    wet[0] = rng.random() < w[0]
    for d in range(1, n_cal):
        p = np.clip(w[d] + (0.2 if wet[d - 1] else -0.2), 0.02, 0.98)
        wet[d] = rng.random() < p
    rain_d = np.where(wet, rng.gamma(1.5, 15.0, n_cal), 0.0) * rain_scale  # mm/hari
    rain_shape = _gauss(h, 16.0, 2.5)
    rain_shape /= rain_shape.sum()
    rain_step = (rain_d[:, None] * rain_shape[None, :]).reshape(-1)         # mm/langkah

    # --- debit sungai & daya hidro ---
    k = np.exp(-dt / cfg.hydro_tau_h)
    S = np.empty(n)
    acc = 0.0
    for i in range(n):
        acc = k * acc + cfg.hydro_rain_gain * rain_step[i]
        S[i] = acc
    q_day = cfg.q_dry + (cfg.q_wet - cfg.q_dry) * s
    q_base = np.repeat(q_day, T) * np.exp(_ar1(rng, n, 0.999, 0.08))
    Q = q_scale * (q_base + S)
    p_h = np.minimum(cfg.hydro_rated_kw, cfg.hydro_kw_per_q * Q)
    p_h[Q < cfg.hydro_q_min] = 0.0
    if not with_hydro:
        p_h[:] = 0.0
    for _ in range(n_outage_blocks):
        start = int(rng.integers(0, max(1, n_cal - 3)))
        length = int(rng.integers(1, 4))
        p_h[start * T:(start + length) * T] = 0.0

    # --- PV ---
    clear_sky = np.where((h > 6.0) & (h < 18.0),
                         np.clip(np.sin(np.pi * (h - 6.0) / 12.0), 0.0, None) ** 1.3, 0.0)
    kt_day = np.where(wet, rng.beta(2.0, 4.5, n_cal), rng.beta(5.0, 2.0, n_cal))
    kt = np.clip(np.repeat(kt_day, T) + _ar1(rng, n, 0.97, 0.12), 0.03, 1.0)
    p_pv = cfg.pv_peak_kw * np.tile(clear_sky, n_cal) * kt

    # --- beban desa ---
    shape = (0.30 + 0.5 * _gauss(h, 6.0, 1.2) + 1.0 * _gauss(h, 19.5, 2.0)
             + 0.25 * _gauss(h, 12.0, 2.5))
    noise = np.exp(_ar1(rng, n, 0.9, 0.2))
    prof = (np.tile(shape, n_cal) * noise).reshape(n_cal, T)
    target = np.clip(rng.normal(cfg.load_daily_kwh * load_scale, 0.08 * cfg.load_daily_kwh, n_cal),
                     0.6 * cfg.load_daily_kwh * load_scale, 1.4 * cfg.load_daily_kwh * load_scale)
    target = target * np.where(np.arange(n_cal) % 7 == 6, 1.12, 1.0)  # hari pasar
    fixed_target = (1.0 - cfg.flex_share) * target
    prof *= (fixed_target / (prof.sum(axis=1) * dt))[:, None]
    p_load = np.maximum(prof, 0.05).reshape(-1)

    idx = (np.arange(n_days) * T + cfg.start_step)[:, None] + np.arange(T)[None, :]
    flex_kwh = cfg.flex_share * 0.5 * (target[:n_days] + target[1:n_days + 1])
    meta = {"synthetic": True, "n_days": n_days, "seed": seed, "with_hydro": with_hydro,
            "wet_bias": wet_bias, "rain_scale": rain_scale, "q_scale": q_scale,
            "load_scale": load_scale, "n_outage_blocks": n_outage_blocks}
    return MGDataset(p_load[idx], p_pv[idx], p_h[idx], flex_kwh, meta)


# Pembagian blok 30 hari agar setiap split memuat musim kering dan basah.
BLOCKS = {"train": [0, 2, 5, 6, 8, 11], "val": [3, 9], "test": [1, 4, 7, 10]}


def make_splits(seed: int = 0, with_hydro: bool = True,
                cfg: MicrogridConfig | None = None) -> dict:
    """360 hari: train 180, validation 60, test 120 (blok 30 hari)."""
    ds = generate_dataset(360, seed=seed, with_hydro=with_hydro, cfg=cfg)
    return {name: ds.take(np.concatenate([np.arange(b * 30, (b + 1) * 30) for b in blocks]))
            for name, blocks in BLOCKS.items()}


def make_shift_sets(seed: int = 1000, n_days: int = 60, with_hydro: bool = True,
                    cfg: MicrogridConfig | None = None) -> dict:
    """Set uji distribution shift dan kegagalan komponen.

    Tiap set berada pada periode musim yang sesuai (puncak hujan di hari ke-0/365,
    puncak kemarau sekitar hari ke-182):
      kemarau_ekstrem : mulai hari ke-152 (musim kering), debit x0,6, lebih sedikit hujan
      hujan_lebat     : mulai hari ke-335 (musim hujan), hujan lebih sering dan lebih deras
      beban_naik      : mulai hari ke-60 (masa transisi), beban x1,2
      pltmh_padam     : mulai hari ke-60 (masa transisi), 4 blok padam PLTMH 1-3 hari
    """
    kw = dict(n_days=n_days, seed=seed, with_hydro=with_hydro, cfg=cfg)
    return {
        "kemarau_ekstrem": generate_dataset(q_scale=0.6, wet_bias=-0.2, start_doy=152, **kw),
        "hujan_lebat": generate_dataset(wet_bias=0.2, rain_scale=1.5, start_doy=335, **kw),
        "beban_naik": generate_dataset(load_scale=1.2, start_doy=60, **kw),
        "pltmh_padam": generate_dataset(n_outage_blocks=4, start_doy=60, **kw),
    }


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Bangkitkan dataset microgrid sintetis")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-hydro", action="store_true", help="skenario S1 (tanpa PLTMH)")
    ap.add_argument("--out", default="mg_{split}.npz")
    args = ap.parse_args()
    for name, part in make_splits(args.seed, with_hydro=not args.no_hydro).items():
        path = args.out.format(split=name)
        part.save(path)
        print(f"{name}: {part.n_days} hari -> {path}")
