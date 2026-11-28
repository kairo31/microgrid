"""Kualitas data (Silver -> Gold) dan ekspor dataset untuk training.

Alur harian (dipanggil DAG Airflow):
  audit per episode (12:00 -> 12:00): kelengkapan 144 slot, daftar slot hilang, data terlambat
  -> imputasi celah pendek (interpolasi linear) -> episode dengan celah panjang DITOLAK
  -> tulis Gold (``fact_energy_10min_clean``, ``daily_quality``)
  -> ekspor Parquet VERSIONED: hanya variabel eksogen (beban, PV, hidro, energi fleksibel).

SoC dan status genset TIDAK diekspor: keduanya disimulasikan oleh environment saat training.
"""
from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timedelta

import numpy as np

from mg_config import MicrogridConfig
from mg_data import MGDataset
from pipeline.schema import iso, step_minutes

EXOGENOUS = ("p_load_kw", "p_pv_kw", "p_hydro_kw")


def episode_start_of(ts: datetime, cfg: MicrogridConfig) -> datetime:
    start = ts.replace(hour=int(cfg.episode_start_hour), minute=0, second=0, microsecond=0)
    return start - timedelta(days=1) if start > ts else start


def _slot_in_window(ts: datetime, start: datetime, cfg: MicrogridConfig) -> int:
    return int((ts - start).total_seconds() // (step_minutes(cfg) * 60))


def _fill(values: np.ndarray, max_gap: int) -> tuple[np.ndarray | None, int]:
    """Interpolasi linear celah <= max_gap; celah di tepi diisi nilai terdekat. None bila celah lebih panjang."""
    v = values.copy()
    missing = np.isnan(v)
    n_missing = int(missing.sum())
    if n_missing == 0:
        return v, 0
    if missing.all():
        return None, n_missing
    idx = np.arange(len(v))
    run = 0
    for m in missing:
        run = run + 1 if m else 0
        if run > max_gap:
            return None, n_missing
    v[missing] = np.interp(idx[missing], idx[~missing], v[~missing])
    return v, n_missing


def run_quality(store, device_id: str, cfg: MicrogridConfig, max_gap: int = 3) -> list[dict]:
    """Audit + imputasi + tulis Gold untuk semua episode device. Mengembalikan catatan per episode."""
    rows = store.silver_rows(device_id)
    by_ep: dict[datetime, list[dict]] = {}
    for r in rows:
        by_ep.setdefault(episode_start_of(r["ts"], cfg), []).append(r)
    T, sm = cfg.steps, step_minutes(cfg)
    records = []
    for start, eps in sorted(by_ep.items()):
        arrs = {k: np.full(T, np.nan) for k in (*EXOGENOUS, "flex_total_kwh")}
        present = np.zeros(T, dtype=bool)
        n_late = 0
        for r in eps:
            s = _slot_in_window(r["ts"], start, cfg)
            if 0 <= s < T:
                present[s] = True
                n_late += int(r["is_late"])
                for k in arrs:
                    arrs[k][s] = r[k]
        rec = {"device_id": device_id, "episode_start": iso(start), "slots_present": int(present.sum()),
               "slots_expected": T, "completeness": float(present.sum()) / T, "n_late": n_late,
               "n_imputed": 0, "status": "ok", "reason": None}
        filled, n_imp = {}, 0
        for k in EXOGENOUS:
            f, n_imp = _fill(arrs[k], max_gap)
            if f is None:
                rec.update(status="rejected", reason=f"celah > {max_gap} slot pada {k}")
                break
            filled[k] = f
        if rec["status"] == "ok":
            flex_vals = arrs["flex_total_kwh"][present]
            if flex_vals.size == 0:
                rec.update(status="rejected", reason="flex_total_kwh tidak tersedia")
            else:
                rec["n_imputed"] = n_imp
                flex = float(np.median(flex_vals))
                clean = [{"ts": iso(start + timedelta(minutes=sm * s)), "slot": s,
                          **{k: float(filled[k][s]) for k in EXOGENOUS},
                          "flex_total_kwh": flex, "imputed": bool(not present[s])} for s in range(T)]
                store.replace_gold_clean(device_id, iso(start), iso(start + timedelta(days=1)), clean)
        if rec["status"] == "rejected":
            store.replace_gold_clean(device_id, iso(start), iso(start + timedelta(days=1)), [])
        store.save_daily_quality(rec)
        records.append(rec)
    store.commit()
    return records


def export_parquet(store, out_dir: str, device_id: str, version: str, cfg: MicrogridConfig,
                   created_at: datetime | None = None) -> dict:
    """Tulis Parquet versioned + manifest JSON dari tabel Gold (episode berstatus ok saja)."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    os.makedirs(out_dir, exist_ok=True)
    gold = store.gold_clean_rows(device_id)
    quality = store.daily_quality(device_id)
    rows = []
    for r in gold:
        rows.append({"episode_start": iso(episode_start_of(r["ts"], cfg)), "slot": r["slot"],
                     "ts": iso(r["ts"]), "p_load_kw": r["p_load_kw"], "p_pv_kw": r["p_pv_kw"],
                     "p_hydro_kw": r["p_hydro_kw"], "flex_total_kwh": r["flex_total_kwh"],
                     "imputed": r["imputed"]})
    path = os.path.join(out_dir, f"exogenous_{device_id}_{version}.parquet")
    pq.write_table(pa.Table.from_pylist(rows), path)
    with open(path, "rb") as f:
        digest = hashlib.sha256(f.read()).hexdigest()
    manifest = {
        "version": version, "device_id": device_id, "file": os.path.basename(path), "sha256": digest,
        "rows": len(rows), "episodes_included": sorted({r["episode_start"] for r in rows}),
        "episodes_rejected": [{"episode_start": iso(q["episode_start"]), "reason": q["reason"]}
                              for q in quality if q["status"] != "ok"],
        "n_imputed_slots": int(sum(r["imputed"] for r in rows)),
        "columns": ["episode_start", "slot", "ts", *EXOGENOUS, "flex_total_kwh", "imputed"],
        "note": "hanya variabel eksogen; SoC dan status genset disimulasikan environment",
        "created_at": iso(created_at) if created_at else None,
    }
    with open(os.path.join(out_dir, f"manifest_{device_id}_{version}.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    return manifest


def load_dataset(parquet_path: str, cfg: MicrogridConfig) -> MGDataset:
    """Muat Parquet hasil ekspor menjadi MGDataset (siap dipakai MicrogridEnv)."""
    import pyarrow.parquet as pq

    tbl = pq.read_table(parquet_path).to_pylist()
    eps = sorted({r["episode_start"] for r in tbl})
    T = cfg.steps
    out = {k: np.zeros((len(eps), T)) for k in EXOGENOUS}
    flex = np.zeros(len(eps))
    seen = np.zeros((len(eps), T), dtype=bool)
    pos = {e: i for i, e in enumerate(eps)}
    for r in tbl:
        i, s = pos[r["episode_start"]], r["slot"]
        for k in EXOGENOUS:
            out[k][i, s] = r[k]
        flex[i] = r["flex_total_kwh"]
        seen[i, s] = True
    if not seen.all():
        raise ValueError("dataset Parquet tidak lengkap (ada slot hilang pada episode yang diekspor)")
    return MGDataset(out["p_load_kw"], out["p_pv_kw"], out["p_hydro_kw"], flex,
                     {"source": os.path.basename(parquet_path), "episodes": eps})
