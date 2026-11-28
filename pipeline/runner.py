"""Runner loop tertutup dengan waktu simulasi: plant -> edge -> uplink -> bus -> ingestion -> store.

Dipakai untuk uji (injeksi gangguan, paritas biaya) dan demonstrasi. Tidak memerlukan
Docker: bus in-memory dan store SQLite/PostgreSQL.
"""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import numpy as np

from mg_config import MicrogridConfig
from pipeline.bus import FaultyBus, InMemoryBus, SimClock, UplinkBuffer
from pipeline.quality import episode_start_of
from pipeline.runtime import (EdgeConfig, EdgeController, IngestionWorker, LocalFaults,
                              PlantSimulator)
from pipeline.schema import TOPIC_CONTROL, TOPIC_TELEMETRY, step_minutes

UTC = timezone.utc
DEFAULT_BASE = datetime(2026, 1, 1, tzinfo=UTC)


def run_closed_loop(ds, episodes, predict, cfg: MicrogridConfig, store, *, device_id: str = "desa-01",
                    base_date: datetime = DEFAULT_BASE, soc0: float = 0.6, seed: int = 0,
                    edge_cfg: EdgeConfig | None = None, uplink_faults: dict | None = None,
                    local_faults: dict | None = None, model_version: str | None = None,
                    drain_steps: int = 5000, buffer: UplinkBuffer | None = None) -> dict:
    """Jalankan ``episodes`` (daftar indeks hari dataset) berurutan dalam satu loop tertutup."""
    step = timedelta(minutes=step_minutes(cfg))
    plant = PlantSimulator(ds, cfg, device_id, base_date)
    clock = SimClock(plant.ts(0, 0))
    inner = InMemoryBus(clock)
    uplink = FaultyBus(inner, clock, seed=seed, **uplink_faults) if uplink_faults else inner
    buffer = buffer or UplinkBuffer()
    edge = EdgeController(predict, cfg, edge_cfg, model_version)
    worker = IngestionWorker(inner, store, cfg, clock)
    lf = LocalFaults(seed, **local_faults) if local_faults else None
    summaries, max_pending = [], 0

    for e, day in enumerate(episodes):
        plant.start_episode(e, day, soc0, seed=seed)
        for _ in range(cfg.steps):
            tel = plant.telemetry()
            view = lf(tel) if lf else tel
            clock.set(plant.ts(e, tel["slot"]))
            ctrl = edge.decide(view, clock.now())
            info = plant.apply(ctrl)
            if view is not None:
                buffer.enqueue(TOPIC_TELEMETRY, device_id, json.dumps(view))
            buffer.enqueue(TOPIC_CONTROL, device_id, json.dumps(ctrl))
            buffer.flush(uplink)
            max_pending = max(max_pending, buffer.pending())
            worker.run_once()
            clock.advance(step)
        summaries.append(info["episode_summary"])

    drained_steps = 0
    for _ in range(drain_steps):
        pend_bus = uplink.pending_count() if isinstance(uplink, FaultyBus) else 0
        if buffer.pending() == 0 and pend_bus == 0 and inner.unread(TOPIC_TELEMETRY, worker.group) == 0:
            break
        clock.advance(step)
        drained_steps += 1
        buffer.flush(uplink)
        worker.run_once()
    worker.run_once()
    return {"summaries": summaries, "edge": edge, "worker": worker, "clock": clock, "bus": inner,
            "uplink": uplink, "buffer": buffer, "local_faults": lf, "max_buffer_pending": max_pending,
            "drain_steps": drained_steps}


def pipeline_metrics(store, device_id: str, cfg: MicrogridConfig, now: datetime) -> dict:
    """End-to-end lag (p50/p95), data freshness, dan kelengkapan Silver per episode."""
    rows = store.silver_rows(device_id)
    if not rows:
        return {"n_rows": 0}
    lags = np.array([(r["ingested_at"] - r["ts"]).total_seconds() for r in rows])
    eps: dict = {}
    for r in rows:
        eps.setdefault(episode_start_of(r["ts"], cfg), set()).add(r["slot"])
    comp = [len(s) / cfg.steps for s in eps.values()]
    return {"n_rows": len(rows), "lag_p50_s": float(np.percentile(lags, 50)),
            "lag_p95_s": float(np.percentile(lags, 95)), "lag_max_s": float(lags.max()),
            "freshness_s": float((now - max(r["ts"] for r in rows)).total_seconds()),
            "n_late": int(sum(r["is_late"] for r in rows)),
            "completeness_min": float(min(comp)), "completeness_mean": float(np.mean(comp)),
            "n_episodes": len(eps)}
