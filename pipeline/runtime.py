"""Komponen runtime: plant simulator (menutup loop), edge controller, dan worker ingestion.

Dua jalur gangguan yang berbeda:
  * plant -> edge (lokal): sensor hilang, rusak, atau basi; edge memakai safety layer dan fallback.
  * edge -> cloud (uplink): putus atau tidak andal; edge memakai buffer store-and-forward,
    server memakai ingestion idempoten dan dead-letter queue.
"""
from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Callable

import numpy as np

from mg_config import MicrogridConfig
from mg_env import MicrogridEnv, RuleBasedPolicy
from pipeline.schema import (SCHEMA_VERSION, TOPIC_DLQ, TOPIC_TELEMETRY, iso, obs_from_telemetry,
                             parse_ts, step_minutes, telemetry_to_row, validate_telemetry)

UTC = timezone.utc


# ------------------------------------------------------------------ plant
class PlantSimulator:
    """Membungkus MicrogridEnv: memancarkan telemetri, menerima perintah, menerapkan fisika."""

    def __init__(self, ds, cfg: MicrogridConfig, device_id: str, base_date: datetime):
        self.cfg, self.device_id, self.base = cfg, device_id, base_date
        self.env = MicrogridEnv(ds, cfg)
        self.episode = 0

    def ts(self, episode: int, slot: int) -> datetime:
        return self.base + timedelta(days=episode, hours=self.cfg.episode_start_hour,
                                     minutes=slot * step_minutes(self.cfg))

    def start_episode(self, episode: int, day: int, soc0: float = 0.6, seed: int = 0) -> None:
        self.episode = episode
        self.env.reset(seed=seed, options={"day": int(day), "soc0": soc0})

    def telemetry(self) -> dict:
        e = self.env
        k = e.k
        return {"schema_version": SCHEMA_VERSION, "device_id": self.device_id,
                "ts": iso(self.ts(self.episode, k)), "slot": k,
                "p_load_kw": float(e._load[k]), "p_pv_kw": float(e._pv[k]),
                "p_hydro_kw": float(e._hy[k]), "soc": float(e.soc), "gen_on": bool(e.gen_on),
                "gen_time_steps": int(e.gen_time), "flex_remaining_kwh": float(e.flex_rem),
                "flex_total_kwh": float(e.flex_total)}

    def apply(self, ctrl: dict) -> dict:
        action = np.array([ctrl["a_bat"], ctrl["a_gen"], ctrl["a_flex"]], dtype=np.float64)
        _, _, _, _, info = self.env.step(action)
        return info


class LocalFaults:
    """Gangguan jalur plant -> edge: data hilang, rusak (di luar rentang), atau basi."""

    def __init__(self, seed: int = 0, drop_prob: float = 0.0, corrupt_prob: float = 0.0,
                 stale_prob: float = 0.0, stale_lag_steps: int = 3):
        self.rng = np.random.default_rng(seed)
        self.p = (drop_prob, corrupt_prob, stale_prob)
        self.lag, self.history = stale_lag_steps, []
        self.counters = Counter()

    def __call__(self, tel: dict) -> dict | None:
        self.history.append(tel)
        r = self.rng.random()
        drop, corrupt, stale = self.p
        if r < drop:
            self.counters["drop"] += 1
            return None
        if r < drop + corrupt:
            self.counters["corrupt"] += 1
            bad = dict(tel)
            bad["soc"] = 7.5
            return bad
        if r < drop + corrupt + stale and len(self.history) > self.lag:
            self.counters["stale"] += 1
            return self.history[-1 - self.lag]
        return tel


# ------------------------------------------------------------------- edge
@dataclass
class EdgeConfig:
    max_age_steps: int = 1          # telemetri lebih tua dari ini dianggap basi
    low_soc_guard: float | None = None   # opsional: paksa genset menyala bila SoC <= nilai ini
    safe_default: tuple = (0.0, -1.0, -1.0)  # baterai idle, genset mati, flex mati


class EdgeController:
    """Inferensi lokal + safety layer + fallback.

    Urutan keputusan:
      telemetri hilang/rusak/basi -> tahan perintah terakhir (atau default aman)
      model gagal / tidak ada      -> fallback rule-based
      aksi tidak berhingga         -> fallback rule-based
      (opsional) low_soc_guard     -> paksa genset menyala saat SoC rendah
    Setiap keputusan mencatat ``source`` dan ``reason`` untuk audit.
    """

    def __init__(self, predict: Callable[[np.ndarray], np.ndarray] | None, cfg: MicrogridConfig,
                 edge_cfg: EdgeConfig | None = None, model_version: str | None = None,
                 fallback: Callable[[np.ndarray], np.ndarray] | None = None):
        self.predict, self.cfg = predict, cfg
        self.ec = edge_cfg or EdgeConfig()
        self.model_version = model_version
        self.fallback = fallback or RuleBasedPolicy(cfg)
        self.last_action: np.ndarray | None = None
        self.sources, self.reasons = Counter(), Counter()

    def _emit(self, ts: str, a, source: str, reason: str | None, now: datetime) -> dict:
        a = np.clip(np.asarray(a, dtype=np.float64).reshape(3), -1.0, 1.0)
        self.last_action = a
        self.sources[source] += 1
        if reason:
            self.reasons[reason] += 1
        return {"schema_version": SCHEMA_VERSION, "ts": ts, "a_bat": float(a[0]),
                "a_gen": float(a[1]), "a_flex": float(a[2]), "source": source, "reason": reason,
                "model_version": self.model_version, "decided_at": iso(now)}

    def set_model(self, predict, version: str | None) -> None:
        self.predict, self.model_version = predict, version

    def decide(self, tel: dict | None, now: datetime) -> dict:
        ts_str = iso(now)
        reason, usable = None, None
        if tel is None:
            reason = "missing"
        else:
            errs = validate_telemetry(tel, self.cfg)
            if errs:
                reason = "invalid"
            else:
                ts_str = tel["ts"]
                age = (now - parse_ts(tel["ts"])).total_seconds() / (step_minutes(self.cfg) * 60)
                if age > self.ec.max_age_steps:
                    reason = "stale"
                else:
                    usable = tel
        if usable is None:
            if self.last_action is not None:
                return self._emit(ts_str, self.last_action, "hold", reason, now)
            return self._emit(ts_str, self.ec.safe_default, "safe_default", reason, now)

        obs = obs_from_telemetry(usable, self.cfg)
        source, reason = "rl", None
        a = None
        if self.predict is not None:
            try:
                a = np.asarray(self.predict(obs), dtype=np.float64).reshape(-1)
                if a.shape != (3,) or not np.all(np.isfinite(a)):
                    raise ValueError("aksi tidak valid")
            except Exception:
                a, reason = None, "model_error"
        else:
            reason = "no_model"
        if a is None:
            a, source = np.asarray(self.fallback(obs), dtype=np.float64), "fallback"
        guard = self.ec.low_soc_guard
        if guard is not None and usable["soc"] <= guard and not usable["gen_on"] and a[1] <= 0.0:
            a = np.array([a[0], 1.0, a[2]])
            source, reason = "guard", "low_soc"
        return self._emit(ts_str, a, source, reason, now)


# --------------------------------------------------------------- ingestion
class IngestionWorker:
    """Konsumen telemetri: Bronze (arsip) -> validasi -> Silver (upsert idempoten) atau DLQ.

    Offset di-commit SETELAH transaksi DB selesai (at-least-once); upsert idempoten
    membuat pemrosesan ulang aman.
    """

    def __init__(self, bus, store, cfg: MicrogridConfig, clock, topic: str = TOPIC_TELEMETRY,
                 dlq_topic: str = TOPIC_DLQ, group: str = "silver-loader", late_window_steps: int = 6):
        self.bus, self.store, self.cfg, self.clock = bus, store, cfg, clock
        self.topic, self.dlq_topic, self.group = topic, dlq_topic, group
        self.late_window_steps = late_window_steps
        self.totals: Counter = Counter()
        self.lags_s: list[float] = []

    def run_once(self, max_messages: int = 1000) -> Counter:
        now = self.clock.now()
        msgs = self.bus.poll(self.topic, self.group, max_messages)
        stats: Counter = Counter()
        for m in msgs:
            stats["received"] += 1
            try:
                payload = json.loads(m.value)
                payload_json = m.value
            except ValueError:
                payload, payload_json = None, None
            self.store.insert_bronze(m.topic, m.partition, m.offset, iso(now), m.value, payload_json)
            errs = validate_telemetry(payload, self.cfg) if payload is not None else ["JSON tidak valid"]
            if errs:
                reason = "; ".join(errs[:3])
                self.store.insert_dead_letter(m.topic, iso(now), m.value, reason)
                try:
                    self.bus.publish(self.dlq_topic, m.key, json.dumps({"reason": reason, "raw": m.value}))
                except ConnectionError:
                    pass
                stats["dlq"] += 1
                continue
            res = self.store.upsert_silver(telemetry_to_row(payload), iso(now), self.late_window_steps,
                                           step_minutes(self.cfg))
            stats[res] += 1
            self.lags_s.append((now - parse_ts(payload["ts"])).total_seconds())
        if msgs:
            self.store.commit()
            self.bus.commit(self.group, self.topic, msgs[-1].offset + 1)
        self.totals.update(stats)
        return stats
