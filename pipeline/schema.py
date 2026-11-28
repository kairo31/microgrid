"""Skema pesan telemetri/kontrol, validasi kualitas data, dan pembangun observasi edge.

Telemetri (JSON) dikirim per slot 10 menit. Validasi mencakup tipe, rentang fisika,
kesejajaran ``ts`` dengan slot, dan konsistensi ``slot`` dengan ``ts``; pesan yang gagal
masuk dead-letter (DLQ), bukan dibuang diam-diam.
"""
from __future__ import annotations

import math
from datetime import datetime, timezone

import numpy as np

from mg_config import MicrogridConfig

SCHEMA_VERSION = 1
TOPIC_TELEMETRY = "hems.telemetry.raw"
TOPIC_CONTROL = "hems.control.actions"
TOPIC_DLQ = "hems.telemetry.dlq"

FLOAT_FIELDS = ("p_load_kw", "p_pv_kw", "p_hydro_kw", "soc", "flex_remaining_kwh", "flex_total_kwh")
INT_FIELDS = ("schema_version", "slot", "gen_time_steps")
ROW_FIELDS = ("device_id", "ts", "slot", "p_load_kw", "p_pv_kw", "p_hydro_kw", "soc", "gen_on",
              "gen_time_steps", "flex_remaining_kwh", "flex_total_kwh", "schema_version")


def parse_ts(s) -> datetime:
    """Parse ISO 8601 bersertifikat zona waktu menjadi datetime UTC."""
    if not isinstance(s, str):
        raise ValueError("ts harus string ISO 8601")
    d = datetime.fromisoformat(s.replace("Z", "+00:00"))
    if d.tzinfo is None:
        raise ValueError("ts harus memuat zona waktu")
    return d.astimezone(timezone.utc)


def iso(d: datetime) -> str:
    return d.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def step_minutes(cfg: MicrogridConfig) -> int:
    return int(round(cfg.dt_h * 60))


def slot_of(ts: datetime, cfg: MicrogridConfig) -> int:
    """Indeks slot (0..T-1) dalam jendela episode untuk ``ts``."""
    return ((ts.hour * 60 + ts.minute) // step_minutes(cfg) - cfg.start_step) % cfg.steps


def _is_num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def validate_telemetry(msg, cfg: MicrogridConfig | None = None) -> list[str]:
    """Daftar galat validasi (kosong = valid)."""
    cfg = cfg or MicrogridConfig()
    if not isinstance(msg, dict):
        return ["bukan objek JSON"]
    errs: list[str] = []
    for k in ("device_id", "ts"):
        if not isinstance(msg.get(k), str) or not msg.get(k):
            errs.append(f"{k} hilang atau bukan string")
    for k in INT_FIELDS:
        v = msg.get(k)
        if isinstance(v, bool) or not isinstance(v, int):
            errs.append(f"{k} hilang atau bukan int")
    for k in FLOAT_FIELDS:
        if not _is_num(msg.get(k)):
            errs.append(f"{k} hilang atau bukan angka berhingga")
    if not isinstance(msg.get("gen_on"), bool):
        errs.append("gen_on hilang atau bukan bool")
    if errs:
        return errs
    if msg["schema_version"] != SCHEMA_VERSION:
        return [f"schema_version {msg['schema_version']} tidak didukung"]
    try:
        ts = parse_ts(msg["ts"])
    except ValueError as e:
        return [f"ts tidak valid: {e}"]
    sm = step_minutes(cfg)
    if ts.second or ts.microsecond or ts.minute % sm:
        errs.append("ts tidak sejajar dengan slot")
    elif not 0 <= msg["slot"] < cfg.steps:
        errs.append("slot di luar rentang")
    elif msg["slot"] != slot_of(ts, cfg):
        errs.append("slot tidak konsisten dengan ts")
    if not 0.0 <= msg["p_load_kw"] <= 3.0 * cfg.p_load_ref_kw:
        errs.append("p_load_kw di luar rentang fisik")
    if not 0.0 <= msg["p_pv_kw"] <= 1.1 * cfg.pv_peak_kw:
        errs.append("p_pv_kw di luar rentang fisik")
    if not 0.0 <= msg["p_hydro_kw"] <= 1.1 * cfg.hydro_rated_kw:
        errs.append("p_hydro_kw di luar rentang fisik")
    if not cfg.soc_min - 0.01 <= msg["soc"] <= cfg.soc_max + 0.01:
        errs.append("soc di luar rentang operasional")
    if msg["gen_time_steps"] < 0:
        errs.append("gen_time_steps negatif")
    if msg["flex_remaining_kwh"] < 0 or msg["flex_total_kwh"] < 0 \
            or msg["flex_remaining_kwh"] > msg["flex_total_kwh"] + 1e-6:
        errs.append("energi fleksibel tidak konsisten")
    return errs


def telemetry_to_row(msg: dict) -> dict:
    return {k: msg[k] for k in ROW_FIELDS}


def obs_from_telemetry(tel: dict, cfg: MicrogridConfig) -> np.ndarray:
    """Observasi state A (10 dimensi); HARUS identik dengan ``MicrogridEnv._obs``."""
    if cfg.use_forecast:
        raise NotImplementedError("edge belum mendukung state B (forecast)")
    T = cfg.steps
    slot = tel["slot"]
    hour = (cfg.episode_start_hour + slot * cfg.dt_h) % 24.0
    ang = 2.0 * np.pi * hour / 24.0
    obs = [np.sin(ang), np.cos(ang), tel["soc"],
           tel["p_load_kw"] / cfg.p_load_ref_kw, tel["p_pv_kw"] / cfg.pv_peak_kw,
           tel["p_hydro_kw"] / cfg.hydro_rated_kw, float(tel["gen_on"]),
           min(tel["gen_time_steps"], T) / T, tel["flex_remaining_kwh"] / cfg.flex_ref_kwh,
           (T - slot) / T]
    return np.clip(np.asarray(obs, dtype=np.float32), -1.0, 2.0)
