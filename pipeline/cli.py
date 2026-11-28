"""CLI pipeline.  Contoh:

  python -m pipeline.cli demo --out out/demo                     # tanpa Docker: bus in-memory + SQLite
  python -m pipeline.cli init-db --store "host=localhost dbname=mg user=mg password=mg"
  python -m pipeline.cli quality --store <url> --device desa-01
  python -m pipeline.cli export  --store <url> --device desa-01 --version 20260101 --out data/datasets
  python -m pipeline.cli promote --registry-dir registry --name mg-sac --version 3
  python -m pipeline.cli ingest   --store <url> --bootstrap localhost:19092     # butuh Redpanda/Kafka
  python -m pipeline.cli edge-sim --bootstrap localhost:19092 --episodes 2      # butuh Redpanda/Kafka

``--store``: "sqlite://" (memori), "sqlite:///folder" (berkas), atau DSN PostgreSQL.
Perintah ``ingest`` dan ``edge-sim`` memakai KafkaBus dan BELUM diuji terhadap broker hidup.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from datetime import datetime, timezone

from mg_config import MicrogridConfig
from pipeline.store import Store

UTC = timezone.utc


class WallClock:
    """Jam dinding (produksi); antarmuka sama dengan SimClock."""

    def now(self) -> datetime:
        return datetime.now(UTC)

    def advance(self, td) -> None:
        pass

    def set(self, t) -> None:
        pass


def make_store(url: str) -> Store:
    if url.startswith("sqlite://"):
        path = url[len("sqlite://"):].lstrip("/") if url != "sqlite://" else ""
        if path:
            os.makedirs(path, exist_ok=True)
        return Store.sqlite(path or None)
    return Store.postgres(url)


def _cfg() -> MicrogridConfig:
    return MicrogridConfig()


def cmd_init_db(a):
    s = make_store(a.store)
    s.init_schema()
    print("skema Bronze/Silver/Gold siap")


def cmd_demo(a):
    from mg_data import generate_dataset
    from mg_env import RuleBasedPolicy
    from pipeline.quality import export_parquet, load_dataset, run_quality
    from pipeline.runner import pipeline_metrics, run_closed_loop

    cfg = _cfg()
    ds = generate_dataset(n_days=max(a.episodes + 5, 10), seed=a.seed)
    store = make_store(a.store)
    store.init_schema()
    faults = None
    if a.faults == "outage":
        from datetime import timedelta
        from pipeline.runner import DEFAULT_BASE
        t0 = DEFAULT_BASE + timedelta(hours=12 + 6)
        faults = {"outages": [(t0, t0 + timedelta(hours=3))]}
    elif a.faults == "mixed":
        faults = {"silent_loss_prob": 0.03, "dup_prob": 0.05, "max_delay_steps": 3,
                  "visible_fail_prob": 0.05}
    res = run_closed_loop(ds, list(range(a.episodes)), RuleBasedPolicy(cfg), cfg, store,
                          seed=a.seed, uplink_faults=faults)
    metrics = pipeline_metrics(store, "desa-01", cfg, res["clock"].now())
    quality = run_quality(store, "desa-01", cfg)
    manifest = export_parquet(store, a.out, "desa-01", "demo", cfg, res["clock"].now())
    back = load_dataset(os.path.join(a.out, manifest["file"]), cfg)
    print(json.dumps({"episode_costs_kRp": [round(s["daily_cost"], 2) for s in res["summaries"]],
                      "edge_sources": dict(res["edge"].sources),
                      "uplink_counters": getattr(res["uplink"], "counters", None),
                      "pipeline": {k: round(v, 3) if isinstance(v, float) else v for k, v in metrics.items()},
                      "quality": [{k: r[k] for k in ("episode_start", "completeness", "n_imputed", "status")}
                                  for r in quality],
                      "exported": {"file": manifest["file"], "rows": manifest["rows"],
                                   "episodes": back.n_days}}, indent=2, default=str))


def cmd_quality(a):
    recs = __import__("pipeline.quality", fromlist=["run_quality"]).run_quality(
        make_store(a.store), a.device, _cfg(), max_gap=a.max_gap)
    print(json.dumps(recs, indent=2, default=str))


def cmd_export(a):
    from pipeline.quality import export_parquet
    m = export_parquet(make_store(a.store), a.out, a.device, a.version, _cfg(), datetime.now(UTC))
    print(json.dumps({k: m[k] for k in ("file", "rows", "sha256", "episodes_rejected")}, indent=2))


def sb3_loader(path: str):
    """Muat model SB3 (PPO atau SAC) dan kembalikan fungsi prediksi deterministik."""
    from stable_baselines3 import PPO, SAC
    try:
        model = PPO.load(path, device="cpu")
    except Exception:
        model = SAC.load(path, device="cpu")
    return lambda obs: model.predict(obs, deterministic=True)[0]


def cmd_promote(a):
    from pipeline.registry import FileModelRegistry, StressSet, promote_if_better
    from rl_common import SCENARIOS, load_data, make_config, pick_days

    cfg = make_config(a.fuel)
    splits, shifts = load_data(a.scenario, cfg)
    ds = splits["val"]
    stress = [StressSet(k, shifts[k], pick_days(shifts[k], a.days))
              for k in ("kemarau_ekstrem", "pltmh_padam")] if a.stress else []
    d = promote_if_better(FileModelRegistry(a.registry_dir), a.name, a.version, sb3_loader, ds, cfg,
                          pick_days(ds, a.days), stress_sets=stress)
    print(json.dumps(d, indent=2, default=str))


def cmd_ingest(a):
    from pipeline.bus import KafkaBus
    from pipeline.runtime import IngestionWorker
    cfg, store = _cfg(), make_store(a.store)
    store.init_schema()
    worker = IngestionWorker(KafkaBus(a.bootstrap, "ingest"), store, cfg, WallClock())
    while True:
        stats = worker.run_once()
        if stats:
            print(dict(stats), flush=True)
        time.sleep(a.interval)


def cmd_edge_sim(a):
    from mg_data import generate_dataset
    from pipeline.bus import KafkaBus, UplinkBuffer
    from pipeline.registry import FileModelRegistry, ModelManager
    from pipeline.runtime import EdgeController, PlantSimulator
    from pipeline.schema import TOPIC_CONTROL, TOPIC_TELEMETRY
    from mg_env import RuleBasedPolicy

    cfg = _cfg()
    ds = generate_dataset(n_days=max(a.episodes + 5, 10), seed=a.seed)
    bus, buf = KafkaBus(a.bootstrap, "edge"), UplinkBuffer(a.buffer)
    base = datetime.now(UTC).replace(hour=0, minute=0, second=0, microsecond=0)
    plant = PlantSimulator(ds, cfg, a.device, base)
    edge = EdgeController(None, cfg, fallback=RuleBasedPolicy(cfg))
    mgr = ModelManager(FileModelRegistry(a.registry_dir), a.name, sb3_loader) if a.registry_dir else None
    for e in range(a.episodes):
        plant.start_episode(e, e, 0.6, seed=a.seed)
        for _ in range(cfg.steps):
            if mgr and mgr.refresh().startswith("updated"):
                edge.set_model(mgr.predict, f"v{mgr.version}")
            tel = plant.telemetry()
            from pipeline.schema import parse_ts
            ctrl = edge.decide(tel, parse_ts(tel["ts"]))
            plant.apply(ctrl)
            buf.enqueue(TOPIC_TELEMETRY, a.device, json.dumps(tel))
            buf.enqueue(TOPIC_CONTROL, a.device, json.dumps(ctrl))
            buf.flush(bus)
            time.sleep(a.interval)
    print("selesai;", buf.pending(), "pesan menunggu di buffer")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def add(name, fn, **kw):
        p = sub.add_parser(name, help=kw.pop("help", None))
        p.set_defaults(fn=fn)
        return p

    p = add("init-db", cmd_init_db, help="buat skema Bronze/Silver/Gold")
    p.add_argument("--store", required=True)
    p = add("demo", cmd_demo, help="demo end-to-end tanpa Docker")
    p.add_argument("--store", default="sqlite://")
    p.add_argument("--episodes", type=int, default=3)
    p.add_argument("--faults", choices=["none", "outage", "mixed"], default="none")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="out/demo")
    p = add("quality", cmd_quality, help="audit, imputasi, tulis Gold")
    p.add_argument("--store", required=True)
    p.add_argument("--device", default="desa-01")
    p.add_argument("--max-gap", type=int, default=3)
    p = add("export", cmd_export, help="ekspor Parquet versioned")
    p.add_argument("--store", required=True)
    p.add_argument("--device", default="desa-01")
    p.add_argument("--version", required=True)
    p.add_argument("--out", default="data/datasets")
    p = add("promote", cmd_promote, help="gerbang promosi champion/challenger")
    p.add_argument("--registry-dir", required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--version", type=int, required=True)
    p.add_argument("--scenario", default="S2")
    p.add_argument("--fuel", default="sedang")
    p.add_argument("--days", type=int, default=20)
    p.add_argument("--stress", action="store_true",
                   help="wajibkan non-regresi pada set kemarau ekstrem dan PLTMH padam")
    p = add("ingest", cmd_ingest, help="konsumen Kafka -> Bronze/Silver (butuh broker)")
    p.add_argument("--store", required=True)
    p.add_argument("--bootstrap", default="localhost:19092")
    p.add_argument("--interval", type=float, default=1.0)
    p = add("edge-sim", cmd_edge_sim, help="plant + edge -> Kafka (butuh broker)")
    p.add_argument("--bootstrap", default="localhost:19092")
    p.add_argument("--device", default="desa-01")
    p.add_argument("--episodes", type=int, default=1)
    p.add_argument("--interval", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--buffer", default="edge_outbox.db")
    p.add_argument("--registry-dir", default=None)
    p.add_argument("--name", default="mg")
    a = ap.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
