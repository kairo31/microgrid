"""DAG harian microgrid: audit kualitas -> gerbang kualitas -> ekspor dataset Parquet versioned.

Tugas hanya memanggil fungsi di ``pipeline`` (logika diuji terpisah dengan pytest).
CATATAN: berkas DAG ini belum dijalankan di Airflow sungguhan pada pengembangan ini;
hanya struktur dan impornya yang diperiksa secara statis.

Variabel lingkungan: MG_PG_DSN, MG_PROJECT_DIR, MG_EXPORT_DIR, MG_DEVICE_ID, MG_MIN_COMPLETENESS.
Pelatihan ulang (Kaggle) sengaja TIDAK dipicu otomatis di sini: unggah dataset hasil ekspor,
latih di Kaggle, daftarkan model, lalu jalankan gerbang promosi (``python -m pipeline.cli promote``).
"""
from __future__ import annotations

import os
import sys
from datetime import datetime, timedelta

from airflow.decorators import dag, task
from airflow.exceptions import AirflowFailException

PROJECT = os.environ.get("MG_PROJECT_DIR", "/opt/airflow/project")
if PROJECT not in sys.path:
    sys.path.insert(0, PROJECT)

DEVICE = os.environ.get("MG_DEVICE_ID", "desa-01")
EXPORT_DIR = os.environ.get("MG_EXPORT_DIR", "/opt/airflow/data/datasets")
MIN_COMPLETENESS = float(os.environ.get("MG_MIN_COMPLETENESS", "0.9"))


@dag(dag_id="microgrid_daily_etl", schedule="@daily", start_date=datetime(2026, 1, 1), catchup=False,
     default_args={"retries": 1, "retry_delay": timedelta(minutes=5)}, tags=["microgrid", "mlops"])
def microgrid_daily_etl():
    @task
    def audit_and_clean() -> dict:
        from mg_config import MicrogridConfig
        from pipeline.cli import make_store
        from pipeline.quality import run_quality

        recs = run_quality(make_store(os.environ["MG_PG_DSN"]), DEVICE, MicrogridConfig())
        ok = [r for r in recs if r["status"] == "ok"]
        return {"episodes": len(recs), "ok": len(ok), "rejected": len(recs) - len(ok),
                "mean_completeness": sum(r["completeness"] for r in recs) / max(len(recs), 1),
                "imputed_slots": sum(r["n_imputed"] for r in recs)}

    @task
    def quality_gate(summary: dict) -> dict:
        if summary["episodes"] == 0 or summary["mean_completeness"] < MIN_COMPLETENESS:
            raise AirflowFailException(
                f"kelengkapan data {summary['mean_completeness']:.2%} < {MIN_COMPLETENESS:.0%}: ekspor dibatalkan")
        return summary

    @task
    def export_dataset(summary: dict, ds_nodash: str | None = None) -> dict:
        from mg_config import MicrogridConfig
        from pipeline.cli import make_store
        from pipeline.quality import export_parquet

        manifest = export_parquet(make_store(os.environ["MG_PG_DSN"]), EXPORT_DIR, DEVICE,
                                  ds_nodash or datetime.utcnow().strftime("%Y%m%d"), MicrogridConfig(),
                                  datetime.utcnow())
        return {"file": manifest["file"], "rows": manifest["rows"], "sha256": manifest["sha256"],
                "episodes_rejected": len(manifest["episodes_rejected"])}

    export_dataset(quality_gate(audit_and_clean()))


microgrid_daily_etl()
