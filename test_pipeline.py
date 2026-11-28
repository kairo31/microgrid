"""Uji pipeline data engineering dan MLOps.

PostgreSQL: set MG_TEST_PG_DSN (mis. "host=127.0.0.1 port=5433 user=postgres dbname=mgtest");
tanpa itu, uji PostgreSQL dilewati dan hanya SQLite yang dijalankan.
"""
import json
import os
import random
from datetime import timedelta

import numpy as np
import pytest

from mg_config import MicrogridConfig
from mg_data import generate_dataset
from mg_env import MicrogridEnv, RuleBasedPolicy, rollout
from pipeline.bus import FaultyBus, InMemoryBus, SimClock, UplinkBuffer
from pipeline.quality import export_parquet, load_dataset, run_quality
from pipeline.registry import (FileModelRegistry, GateCriteria, MlflowRegistry, ModelManager,
                               StressSet, promote_if_better)
from pipeline.runner import DEFAULT_BASE, pipeline_metrics, run_closed_loop
from pipeline.runtime import (EdgeConfig, EdgeController, IngestionWorker, PlantSimulator)
from pipeline.schema import TOPIC_DLQ, TOPIC_TELEMETRY, iso, obs_from_telemetry, validate_telemetry
from pipeline.store import Store, write_postgres_schema

CFG = MicrogridConfig()
PG_DSN = os.environ.get("MG_TEST_PG_DSN")
ROOT = os.path.dirname(os.path.abspath(__file__))
RULE = RuleBasedPolicy(CFG)


@pytest.fixture(scope="module")
def ds():
    return generate_dataset(n_days=40, seed=21)


@pytest.fixture(params=["sqlite", "postgres"])
def store(request):
    if request.param == "postgres":
        if not PG_DSN:
            pytest.skip("MG_TEST_PG_DSN tidak diset")
        s = Store.postgres(PG_DSN)
        s.drop_all()
    else:
        s = Store.sqlite()
    s.init_schema()
    yield s
    s.conn.close()


def episode_messages(ds, day, episode=0, policy=RULE):
    """Telemetri satu episode dari plant (dikendalikan edge sehat)."""
    plant = PlantSimulator(ds, CFG, "desa-01", DEFAULT_BASE)
    edge = EdgeController(policy, CFG)
    plant.start_episode(episode, day, 0.6)
    out = []
    for _ in range(CFG.steps):
        tel = plant.telemetry()
        out.append(tel)
        plant.apply(edge.decide(tel, parse(tel["ts"])))
    return out


def parse(ts):
    from pipeline.schema import parse_ts
    return parse_ts(ts)


def ingest(store, msgs, clock=None, shuffle_seed=None):
    clock = clock or SimClock(DEFAULT_BASE + timedelta(days=30))
    bus = InMemoryBus(clock)
    seq = list(msgs)
    if shuffle_seed is not None:
        random.Random(shuffle_seed).shuffle(seq)
    for m in seq:
        bus.publish(TOPIC_TELEMETRY, "desa-01", m if isinstance(m, str) else json.dumps(m))
    worker = IngestionWorker(bus, store, CFG, clock)
    stats = worker.run_once(max_messages=100_000)
    return bus, worker, stats


# ----------------------------------------------------------------- skema dan obs
def test_edge_observation_equals_environment_observation(ds):
    plant = PlantSimulator(ds, CFG, "desa-01", DEFAULT_BASE)
    rng = np.random.default_rng(0)
    for episode, day in enumerate((2, 9)):
        plant.start_episode(episode, day, 0.55)
        for _ in range(CFG.steps):
            assert np.array_equal(obs_from_telemetry(plant.telemetry(), CFG), plant.env._obs())
            plant.apply({"a_bat": rng.uniform(-1, 1), "a_gen": rng.uniform(-1, 1),
                         "a_flex": rng.uniform(-1, 1)})


@pytest.mark.parametrize("field,value", [
    ("soc", 7.5), ("soc", float("nan")), ("p_pv_kw", -1.0), ("p_hydro_kw", 99.0),
    ("ts", "bukan-tanggal"), ("ts", "2026-01-01T12:05:00Z"), ("slot", 5), ("slot", 999),
    ("gen_on", 1), ("schema_version", 2), ("device_id", ""), ("flex_remaining_kwh", 1e6),
])
def test_validation_rejects_bad_telemetry(ds, field, value):
    good = episode_messages(ds, 1)[0]
    assert validate_telemetry(good, CFG) == []
    bad = dict(good)
    bad[field] = value
    assert validate_telemetry(bad, CFG) != []


def test_validation_rejects_missing_field_and_non_object(ds):
    good = episode_messages(ds, 1)[0]
    bad = {k: v for k, v in good.items() if k != "soc"}
    assert validate_telemetry(bad, CFG) and validate_telemetry([1, 2], CFG)


# ------------------------------------------------------------------ paritas
def test_closed_loop_cost_equals_direct_rollout(ds):
    store = Store.sqlite()
    store.init_schema()
    days = [3, 11]
    res = run_closed_loop(ds, days, RULE, CFG, store)
    env = MicrogridEnv(ds, CFG)
    for day, summary in zip(days, res["summaries"]):
        direct, _ = rollout(env, RULE, day, soc0=0.6)
        assert summary["daily_cost"] == pytest.approx(direct["daily_cost"], rel=1e-9, abs=1e-9)
    assert res["edge"].sources == {"rl": 2 * CFG.steps}
    assert store.count("silver.fact_energy_10min") == 2 * CFG.steps


# --------------------------------------------------------------- ingestion
def test_ingestion_idempotent_duplicates_and_out_of_order(store, ds):
    msgs = episode_messages(ds, 4)
    _, _, clean_stats = ingest(store, msgs)
    ref = store.silver_rows("desa-01")
    assert len(ref) == CFG.steps and clean_stats["inserted"] == CFG.steps

    if store.dialect == "postgres":
        store.drop_all()
        store.init_schema()
        other = store
    else:
        other = Store.sqlite()
        other.init_schema()
    noisy = msgs + msgs                       # setiap pesan terkirim dua kali
    _, worker, stats = ingest(other, noisy, shuffle_seed=7)
    rows = other.silver_rows("desa-01")
    assert len(rows) == CFG.steps
    assert stats["duplicate"] == CFG.steps and stats["inserted"] + stats["inserted_late"] == CFG.steps
    assert stats["inserted_late"] > 0         # kedatangan acak menandai data terlambat
    assert other.count("bronze.raw_telemetry") == 2 * CFG.steps   # arsip mentah memuat semuanya
    for a, b in zip(ref, rows):
        assert a["ts"] == b["ts"] and a["soc"] == b["soc"] and a["p_pv_kw"] == b["p_pv_kw"]


def test_reprocessing_same_offsets_is_safe(store, ds):
    msgs = episode_messages(ds, 4)[:20]
    clock = SimClock(DEFAULT_BASE + timedelta(days=30))
    bus = InMemoryBus(clock)
    for m in msgs:
        bus.publish(TOPIC_TELEMETRY, "desa-01", json.dumps(m))
    worker = IngestionWorker(bus, store, CFG, clock)
    worker.run_once()
    bus.commit(worker.group, TOPIC_TELEMETRY, 0)          # simulasi crash sebelum commit offset
    stats = worker.run_once()
    assert stats["duplicate"] == 20
    assert store.count("silver.fact_energy_10min") == 20 and store.count("bronze.raw_telemetry") == 20


def test_invalid_messages_go_to_dead_letter(store, ds):
    msgs = episode_messages(ds, 4)[:6]
    bad_range = dict(msgs[0], soc=7.5, ts=msgs[1]["ts"], slot=msgs[1]["slot"])
    raw = [json.dumps(m) for m in msgs] + ["{bukan json", json.dumps(bad_range), json.dumps([1, 2])]
    bus, worker, stats = ingest(store, raw)
    assert stats["dlq"] == 3 and store.count("silver.fact_energy_10min") == 6
    reasons = " | ".join(d["reason"] for d in store.dead_letters())
    assert "JSON tidak valid" in reasons and "soc di luar rentang" in reasons
    assert len(bus.messages(TOPIC_DLQ)) == 3
    assert worker.run_once()["received"] == 0               # offset sudah di-commit


def test_conflicting_value_is_recorded_as_correction(store, ds):
    m = episode_messages(ds, 4)[0]
    ingest(store, [m])
    fixed = dict(m, p_pv_kw=m["p_pv_kw"] + 0.5)
    _, _, stats = ingest(store, [fixed])
    rows = store.silver_rows("desa-01")
    assert stats["corrected"] == 1 and len(rows) == 1 and rows[0]["p_pv_kw"] == fixed["p_pv_kw"]


# ------------------------------------------------------------------ kualitas
def test_quality_imputes_short_gaps_and_rejects_long_gaps(store, ds):
    short = [m for m in episode_messages(ds, 5, episode=0) if m["slot"] not in (50, 51, 52)]
    long_ = [m for m in episode_messages(ds, 6, episode=1) if m["slot"] not in range(60, 68)]
    ingest(store, short + long_)
    recs = {r["episode_start"]: r for r in run_quality(store, "desa-01", CFG, max_gap=3)}
    ok, rejected = recs[iso(DEFAULT_BASE + timedelta(hours=12))], \
        recs[iso(DEFAULT_BASE + timedelta(days=1, hours=12))]
    assert ok["status"] == "ok" and ok["n_imputed"] == 3 and ok["slots_present"] == CFG.steps - 3
    assert ok["completeness"] == pytest.approx((CFG.steps - 3) / CFG.steps)
    assert rejected["status"] == "rejected" and "celah" in rejected["reason"]
    gold = store.gold_clean_rows("desa-01")
    assert len(gold) == CFG.steps and sum(r["imputed"] for r in gold) == 3
    pv = {r["slot"]: r["p_pv_kw"] for r in gold}
    lo, hi = sorted((pv[49], pv[53]))
    assert all(lo - 1e-9 <= pv[s] <= hi + 1e-9 for s in (50, 51, 52))   # interpolasi di antara tetangga


def test_export_roundtrip_reproduces_training_dataset(store, ds, tmp_path):
    days = [7, 8, 9]
    msgs = []
    for e, day in enumerate(days):
        msgs += episode_messages(ds, day, episode=e)
    ingest(store, msgs)
    run_quality(store, "desa-01", CFG)
    manifest = export_parquet(store, str(tmp_path), "desa-01", "v1", CFG)
    back = load_dataset(os.path.join(str(tmp_path), manifest["file"]), CFG)
    assert manifest["rows"] == 3 * CFG.steps and not manifest["episodes_rejected"]
    for k in ("p_load", "p_pv", "p_hydro"):
        assert np.allclose(getattr(back, k), getattr(ds, k)[days], rtol=0, atol=1e-12)
    assert np.allclose(back.flex_kwh, ds.flex_kwh[days], rtol=0, atol=1e-12)
    import hashlib
    with open(os.path.join(str(tmp_path), manifest["file"]), "rb") as f:
        assert hashlib.sha256(f.read()).hexdigest() == manifest["sha256"]
    # dataset hasil ekspor langsung dipakai environment
    s, _ = rollout(MicrogridEnv(back, CFG), RULE, 0)
    assert np.isfinite(s["daily_cost"])


def test_export_excludes_rejected_episodes(store, ds, tmp_path):
    good = episode_messages(ds, 7, episode=0)
    broken = [m for m in episode_messages(ds, 8, episode=1) if m["slot"] not in range(60, 70)]
    ingest(store, good + broken)
    run_quality(store, "desa-01", CFG)
    manifest = export_parquet(store, str(tmp_path), "desa-01", "v2", CFG)
    assert len(manifest["episodes_included"]) == 1 and len(manifest["episodes_rejected"]) == 1
    assert load_dataset(os.path.join(str(tmp_path), manifest["file"]), CFG).n_days == 1


# -------------------------------------------------------- gangguan dan uplink
def _outage(start_slot, hours):
    t0 = DEFAULT_BASE + timedelta(hours=12, minutes=10 * start_slot)
    return [(t0, t0 + timedelta(hours=hours))]


def test_uplink_outage_is_buffered_and_fully_recovered(ds):
    base_store = Store.sqlite(); base_store.init_schema()
    base = run_closed_loop(ds, [5], RULE, CFG, base_store)

    store = Store.sqlite(); store.init_schema()
    res = run_closed_loop(ds, [5], RULE, CFG, store, uplink_faults={"outages": _outage(40, 3)})
    m = pipeline_metrics(store, "desa-01", CFG, res["clock"].now())
    assert res["uplink"].counters["outage_reject"] > 0
    assert res["max_buffer_pending"] >= 30                    # 3 jam x 6 slot x 2 topik
    assert store.count("silver.fact_energy_10min") == CFG.steps and m["completeness_min"] == 1.0
    assert m["lag_max_s"] >= 2.5 * 3600 and m["lag_p50_s"] == 0.0
    assert res["buffer"].pending() == 0
    # kontrol lokal tidak terpengaruh outage uplink
    assert res["summaries"][0]["daily_cost"] == pytest.approx(base["summaries"][0]["daily_cost"], rel=1e-12)
    # tidak ada data ganda di silver walau pesan dikirim ulang
    ts = [r["ts"] for r in store.silver_rows("desa-01")]
    assert len(ts) == len(set(ts))


def test_silent_loss_duplicates_and_delay_are_handled_and_detected(ds):
    store = Store.sqlite(); store.init_schema()
    res = run_closed_loop(ds, [2, 3], RULE, CFG, store, seed=3,
                          uplink_faults={"silent_loss_prob": 0.08, "dup_prob": 0.1, "max_delay_steps": 4})
    c = res["uplink"].counters
    assert c["silent_loss"] > 0 and c["dup"] > 0 and c["delayed"] > 0
    delivered = {json.loads(m.value)["ts"] for m in res["bus"].messages(TOPIC_TELEMETRY)}
    rows = store.silver_rows("desa-01")
    assert len(rows) == len(delivered) < 2 * CFG.steps         # hilang terdeteksi, ganda tidak menambah baris
    recs = run_quality(store, "desa-01", CFG, max_gap=3)
    assert any(r["completeness"] < 1.0 for r in recs)
    assert all(r["status"] in ("ok", "rejected") for r in recs)
    assert sum(r["n_imputed"] for r in recs) > 0


def test_local_sensor_faults_use_safe_paths_and_dlq(ds):
    store = Store.sqlite(); store.init_schema()
    res = run_closed_loop(ds, [4], RULE, CFG, store, seed=5,
                          local_faults={"drop_prob": 0.08, "corrupt_prob": 0.06, "stale_prob": 0.08})
    lf, edge = res["local_faults"], res["edge"]
    assert lf.counters["drop"] and lf.counters["corrupt"] and lf.counters["stale"]
    assert edge.reasons["missing"] == lf.counters["drop"]
    assert edge.reasons["invalid"] == lf.counters["corrupt"]
    assert edge.reasons["stale"] == lf.counters["stale"]
    assert edge.sources["hold"] + edge.sources["safe_default"] == sum(lf.counters.values())
    assert len(store.dead_letters()) == lf.counters["corrupt"]    # data rusak tidak masuk silver
    assert np.isfinite(res["summaries"][0]["daily_cost"])


def test_uplink_buffer_persists_across_restart(tmp_path):
    path = str(tmp_path / "outbox.db")
    clock = SimClock(DEFAULT_BASE)
    buf = UplinkBuffer(path)
    for i in range(3):
        buf.enqueue("t", "k", f"msg{i}")
    del buf
    buf2 = UplinkBuffer(path)
    assert buf2.pending() == 3
    down = FaultyBus(InMemoryBus(clock), clock, outages=[(DEFAULT_BASE, DEFAULT_BASE + timedelta(hours=1))])
    assert buf2.flush(down) == 0 and buf2.pending() == 3
    clock.advance(timedelta(hours=2))
    assert buf2.flush(down) == 3 and buf2.pending() == 0
    assert [m.value for m in down.inner.messages("t")] == ["msg0", "msg1", "msg2"]


# --------------------------------------------------------------------- edge
def _tel(ds, **over):
    t = episode_messages(ds, 1)[10]
    t.update(over)
    return t


def test_edge_fallback_and_safety_paths(ds):
    tel = _tel(ds)
    now = parse(tel["ts"])
    ok = EdgeController(lambda o: np.array([0.1, 0.2, 0.3]), CFG)
    assert ok.decide(None, now)["source"] == "safe_default"          # belum pernah ada aksi
    assert ok.decide(tel, now)["source"] == "rl"
    assert ok.decide(None, now)["source"] == "hold"
    assert ok.decide(dict(tel, soc=9.0), now)["reason"] == "invalid"
    assert ok.decide(tel, now + timedelta(minutes=30))["reason"] == "stale"
    assert ok.sources["rl"] == 1

    for bad in (lambda o: (_ for _ in ()).throw(RuntimeError("boom")),
                lambda o: np.array([np.nan, 0, 0]), lambda o: np.array([0.0, 0.0])):
        e = EdgeController(bad, CFG)
        msg = e.decide(tel, now)
        assert msg["source"] == "fallback" and msg["reason"] == "model_error"
        assert all(-1 <= msg[k] <= 1 for k in ("a_bat", "a_gen", "a_flex"))
    assert EdgeController(None, CFG).decide(tel, now)["reason"] == "no_model"
    huge = EdgeController(lambda o: np.array([5.0, -5.0, 9.0]), CFG).decide(tel, now)
    assert (huge["a_bat"], huge["a_gen"], huge["a_flex"]) == (1.0, -1.0, 1.0)


def test_low_soc_guard_is_optional_and_reported(ds):
    tel = _tel(ds, soc=0.2, gen_on=False)
    now = parse(tel["ts"])
    off = lambda o: np.array([0.0, -1.0, 0.0])
    assert EdgeController(off, CFG).decide(tel, now)["a_gen"] == -1.0          # default: tanpa guard
    g = EdgeController(off, CFG, EdgeConfig(low_soc_guard=0.22)).decide(tel, now)
    assert g["a_gen"] == 1.0 and g["source"] == "guard" and g["reason"] == "low_soc"


# ------------------------------------------------------------ registry/MLOps
class _Pol:
    def __init__(self, kind):
        self.kind = kind

    def __call__(self, obs):
        if self.kind == "nogen":          # seperti rule-based tetapi tidak pernah menyalakan genset
            a = RULE(obs).copy()
            a[1] = -1.0
            return a
        return RULE(obs) if self.kind == "rule" else np.zeros(3, dtype=np.float32)


def _loader(path):
    return _Pol(open(path).read().strip())


def _artifact(tmp_path, kind):
    p = tmp_path / f"{kind}.txt"
    p.write_text(kind)
    return str(p)


def test_registry_aliases_checksum_and_tamper_detection(tmp_path):
    reg = FileModelRegistry(str(tmp_path / "reg"))
    v1 = reg.register("mg", _artifact(tmp_path, "rule"), {"algo": "ppo", "val_cost": 27.0})
    v2 = reg.register("mg", _artifact(tmp_path, "idle"))
    assert (v1, v2) == (1, 2) and reg.get_alias("mg", "champion") is None
    reg.set_alias("mg", "champion", v1)
    assert reg.get_alias("mg", "champion") == 1 and reg.metadata("mg", 1)["val_cost"] == 27.0
    with pytest.raises(ValueError):
        reg.set_alias("mg", "champion", 99)
    with open(reg.artifact("mg", 1), "w") as f:
        f.write("diubah")
    with pytest.raises(IOError):
        reg.artifact("mg", 1)


def test_model_manager_keeps_old_model_on_any_failure(tmp_path):
    reg = FileModelRegistry(str(tmp_path / "reg"))
    mgr = ModelManager(reg, "mg", _loader)
    assert mgr.refresh() == "no_alias"
    v1 = reg.register("mg", _artifact(tmp_path, "rule")); reg.set_alias("mg", "champion", v1)
    assert mgr.refresh() == "updated_to_v1" and mgr.refresh() == "unchanged"
    v2 = reg.register("mg", _artifact(tmp_path, "idle")); reg.set_alias("mg", "champion", v2)
    with open(os.path.join(reg.root, "mg", "v2", "idle.txt"), "w") as f:
        f.write("rusak")
    assert mgr.refresh() == "failed_kept_old" and mgr.version == 1 and mgr.predict is not None

    class Down:
        def get_alias(self, *a): raise ConnectionError("registry tidak terjangkau")
    mgr.registry = Down()
    assert mgr.refresh() == "failed_kept_old" and mgr.version == 1


def test_promotion_gate_blocks_worse_and_promotes_better(tmp_path, ds):
    reg = FileModelRegistry(str(tmp_path / "reg"))
    days = list(range(0, 12))
    v_rule = reg.register("mg", _artifact(tmp_path, "rule"))
    v_idle = reg.register("mg", _artifact(tmp_path, "idle"))
    d0 = promote_if_better(reg, "mg", v_rule, _loader, ds, CFG, days)
    assert d0["promoted"] and reg.get_alias("mg", "champion") == v_rule        # champion pertama
    d1 = promote_if_better(reg, "mg", v_idle, _loader, ds, CFG, days)
    assert not d1["promoted"] and reg.get_alias("mg", "champion") == v_rule    # challenger lebih buruk
    assert not d1["detail"]["cost_improved"] and reg.get_alias("mg", "challenger") == v_idle
    reg.set_alias("mg", "champion", v_idle)
    d2 = promote_if_better(reg, "mg", v_rule, _loader, ds, CFG, days)
    assert d2["promoted"] and reg.get_alias("mg", "champion") == v_rule        # challenger lebih baik
    d3 = promote_if_better(reg, "mg", v_rule, _loader, ds, CFG, days,
                           GateCriteria(min_rel_improvement=0.5))              # tidak cukup lebih baik
    assert not d3["promoted"]


def test_mlflow_registry_adapter_roundtrip(tmp_path):
    pytest.importorskip("mlflow")
    reg = MlflowRegistry(f"sqlite:///{tmp_path}/mlflow.db")
    art = _artifact(tmp_path, "rule")
    v = reg.register("mg-test", art, {"algo": "ppo", "val_cost": 27.5})
    assert reg.get_alias("mg-test", "champion") is None
    reg.set_alias("mg-test", "champion", v)
    assert reg.get_alias("mg-test", "champion") == v
    path = reg.artifact("mg-test", v)
    assert open(path).read() == "rule"


# ------------------------------------------------------------- infrastruktur
def test_committed_postgres_schema_matches_code(tmp_path):
    generated = tmp_path / "gen.sql"
    write_postgres_schema(str(generated))
    committed = os.path.join(ROOT, "sql", "postgres_schema.sql")
    assert open(committed).read() == generated.read_text()


def test_airflow_dag_file_is_structurally_valid():
    """Pemeriksaan statis (Airflow tidak terpasang): sintaks, dekorator, dan impor yang dirujuk ada."""
    import ast
    import importlib
    path = os.path.join(ROOT, "infra", "airflow", "dags", "microgrid_daily.py")
    tree = ast.parse(open(path).read())
    assert any(isinstance(n, ast.FunctionDef) and n.name == "microgrid_daily_etl" for n in tree.body)
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith(("pipeline", "mg_")):
            mod = importlib.import_module(node.module)
            for alias in node.names:
                assert hasattr(mod, alias.name), f"{node.module}.{alias.name} tidak ada"


def test_docker_compose_structure():
    yaml = pytest.importorskip("yaml")
    cfg = yaml.safe_load(open(os.path.join(ROOT, "infra", "docker-compose.yml")))
    assert {"redpanda", "redpanda-init", "postgres", "mlflow", "airflow-init", "airflow-webserver",
            "airflow-scheduler"} <= set(cfg["services"])
    topics = " ".join(cfg["services"]["redpanda-init"]["command"])
    for t in ("hems.telemetry.raw", "hems.control.actions", "hems.telemetry.dlq"):
        assert t in topics
    for vol in cfg["services"]["postgres"]["volumes"]:
        src = vol.split(":")[0]
        if src.startswith(".."):
            assert os.path.exists(os.path.normpath(os.path.join(ROOT, "infra", src))), src
    assert cfg["services"]["airflow-init"]["environment"]["AIRFLOW__CORE__EXECUTOR"] == "LocalExecutor"


def test_cli_demo_runs_end_to_end_and_is_deterministic(tmp_path, capsys):
    from pipeline import cli
    outs = []
    for i in range(2):
        cli.main(["demo", "--episodes", "2", "--faults", "mixed", "--seed", "4", "--out", str(tmp_path / f"o{i}")])
        outs.append(json.loads(capsys.readouterr().out))
    assert outs[0] == outs[1]
    assert outs[0]["exported"]["episodes"] >= 1 and outs[0]["pipeline"]["n_rows"] > 0


def test_stress_sets_block_policy_that_only_looks_good_on_easy_days(tmp_path, ds):
    """Model yang tidak pernah memakai genset tidak lolos set kemarau meski tampak baik di hari biasa."""
    dry = generate_dataset(n_days=12, seed=9, q_scale=0.6, wet_bias=-0.2, start_doy=152)
    stress = [StressSet("kemarau", dry, list(range(12)))]
    easy_days = list(range(0, 6))
    crit = GateCriteria(min_rel_improvement=0.0)        # hari mudah: cukup tidak lebih buruk

    reg = FileModelRegistry(str(tmp_path / "reg"))
    v_rule = reg.register("mg", _artifact(tmp_path, "rule"))
    v_nogen = reg.register("mg", _artifact(tmp_path, "nogen"))
    reg.set_alias("mg", "champion", v_rule)

    plain = promote_if_better(reg, "mg", v_nogen, _loader, ds, CFG, easy_days, crit)
    assert plain["promoted"], "tanpa set stres, model nogen lolos di hari mudah (inilah celahnya)"
    reg.set_alias("mg", "champion", v_rule)

    guarded = promote_if_better(reg, "mg", v_nogen, _loader, ds, CFG, easy_days, crit, stress_sets=stress)
    assert not guarded["promoted"] and reg.get_alias("mg", "champion") == v_rule
    assert guarded["detail"]["blocked_by_stress"] == ["kemarau"]
    assert guarded["stress"]["kemarau"]["challenger"]["ens_kwh"] > guarded["stress"]["kemarau"]["champion"]["ens_kwh"]

    same = promote_if_better(reg, "mg", v_rule, _loader, ds, CFG, easy_days, crit, stress_sets=stress)
    assert same["promoted"] and same["stress"]["kemarau"]["ok"]
