"""Konfigurasi microgrid hibrida PLTMH-PLTS-baterai-genset (desa pedalaman).

Semua nilai adalah asumsi ilustratif; ubah dengan ``dataclasses.replace``.
Satuan: daya kW, energi kWh, waktu jam, debit m3/s, biaya kRp (ribu rupiah).
Konvensi: daya baterai > 0 = charge, < 0 = discharge.
"""
from __future__ import annotations

from dataclasses import dataclass

FUEL_PRICE_SCENARIOS = {"rendah": 12.0, "sedang": 18.0, "tinggi": 25.0}  # kRp/L, HIPOTETIS


@dataclass(frozen=True)
class MicrogridConfig:
    # --- Waktu ---
    dt_h: float = 1.0 / 6.0
    steps: int = 144
    episode_start_hour: float = 12.0

    # --- Beban ---
    load_daily_kwh: float = 90.0
    flex_share: float = 0.15          # porsi energi harian yang fleksibel
    flex_pmax_kw: float = 4.0

    # --- PLTMH ---
    hydro_rated_kw: float = 15.0
    hydro_head_m: float = 25.0
    hydro_eta: float = 0.65
    hydro_q_min: float = 0.008        # debit minimum agar turbin jalan (m3/s)
    q_dry: float = 0.009              # debit dasar musim kering
    q_wet: float = 0.030              # debit dasar puncak musim hujan
    hydro_rain_gain: float = 5e-4     # m3/s per mm hujan per langkah
    hydro_tau_h: float = 18.0         # konstanta waktu respons sungai (jam)

    # --- PLTS ---
    pv_peak_kw: float = 12.0

    # --- Baterai ---
    bat_capacity_kwh: float = 60.0
    bat_pmax_kw: float = 15.0
    soc_min: float = 0.2
    soc_max: float = 1.0
    eta_ch: float = 0.95
    eta_dis: float = 0.95
    soc0_range: tuple = (0.4, 0.9)

    # --- Genset ---
    gen_rated_kw: float = 15.0
    gen_min_frac: float = 0.3
    gen_fuel_a: float = 0.25          # L per kWh
    gen_fuel_b: float = 0.08          # L/jam per kW terpasang
    gen_min_up: int = 6               # langkah (1 jam)
    gen_min_down: int = 3

    # --- Biaya (kRp) ---
    fuel_price: float = 18.0          # kRp/L terkirim
    c_start: float = 20.0
    c_bat: float = 0.6                # per kWh throughput
    c_ens: float = 50.0               # VoLL per kWh beban tak terlayani
    c_flex: float = 40.0              # per kWh beban fleksibel tak selesai (< c_ens)
    term_price_factor: float = 0.4    # L/kWh (rata-rata genset pada beban sedang) untuk nilai terminal baterai
    reward_scale: float = 1.0 / 1100.0  # ~ 1 / biaya diesel-only harian (calibrate.py: 1096)

    # --- Observasi ---
    use_forecast: bool = False
    forecast_horizons: tuple = (6, 18)
    load_forecast_noise: float = 0.10
    pv_forecast_noise: float = 0.15
    hydro_forecast_noise: float = 0.10
    p_load_ref_kw: float = 12.0
    flex_ref_kwh: float = 20.0

    @property
    def gen_min_kw(self) -> float:
        return self.gen_min_frac * self.gen_rated_kw

    @property
    def lambda_ref(self) -> float:
        return self.fuel_price * self.term_price_factor

    @property
    def hydro_kw_per_q(self) -> float:
        return self.hydro_eta * 9.81 * self.hydro_head_m  # kW per (m3/s)

    @property
    def start_step(self) -> int:
        return int(round(self.episode_start_hour / self.dt_h))
