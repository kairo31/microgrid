"""Penyimpanan Medallion: Bronze (arsip mentah) -> Silver (terstruktur, tervalidasi) -> Gold.

Satu antarmuka untuk PostgreSQL (produksi) dan SQLite (uji dan edge). SQLite memakai
ATTACH untuk meniru skema ``bronze``, ``silver``, ``gold``. SQL ditulis dengan placeholder
``?`` dan diterjemahkan otomatis ke ``%s`` untuk psycopg2.

Idempotensi: silver berkunci (device_id, ts); pesan ganda tidak menambah baris, pesan
bernilai berbeda untuk kunci yang sama diperlakukan sebagai koreksi.
"""
from __future__ import annotations

import os
import sqlite3
from datetime import datetime, timedelta

from pipeline.schema import iso, parse_ts

_PG_DDL = [
    "CREATE SCHEMA IF NOT EXISTS bronze",
    "CREATE SCHEMA IF NOT EXISTS silver",
    "CREATE SCHEMA IF NOT EXISTS gold",
    """CREATE TABLE IF NOT EXISTS bronze.raw_telemetry (
        id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
        topic TEXT NOT NULL, partition INTEGER NOT NULL, msg_offset BIGINT NOT NULL,
        received_at TIMESTAMPTZ NOT NULL, raw_text TEXT NOT NULL, payload JSONB,
        UNIQUE (topic, partition, msg_offset))""",
    """CREATE TABLE IF NOT EXISTS bronze.dead_letter (
        id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
        topic TEXT, received_at TIMESTAMPTZ NOT NULL, raw_text TEXT NOT NULL, reason TEXT NOT NULL)""",
    """CREATE TABLE IF NOT EXISTS silver.fact_energy_10min (
        device_id TEXT NOT NULL, ts TIMESTAMPTZ NOT NULL, slot INTEGER NOT NULL,
        p_load_kw DOUBLE PRECISION NOT NULL, p_pv_kw DOUBLE PRECISION NOT NULL,
        p_hydro_kw DOUBLE PRECISION NOT NULL, soc DOUBLE PRECISION NOT NULL,
        gen_on BOOLEAN NOT NULL, gen_time_steps INTEGER NOT NULL,
        flex_remaining_kwh DOUBLE PRECISION NOT NULL, flex_total_kwh DOUBLE PRECISION NOT NULL,
        schema_version INTEGER NOT NULL, ingested_at TIMESTAMPTZ NOT NULL,
        is_late BOOLEAN NOT NULL DEFAULT FALSE, PRIMARY KEY (device_id, ts))""",
    """CREATE TABLE IF NOT EXISTS gold.fact_energy_10min_clean (
        device_id TEXT NOT NULL, ts TIMESTAMPTZ NOT NULL, slot INTEGER NOT NULL,
        p_load_kw DOUBLE PRECISION NOT NULL, p_pv_kw DOUBLE PRECISION NOT NULL,
        p_hydro_kw DOUBLE PRECISION NOT NULL, flex_total_kwh DOUBLE PRECISION NOT NULL,
        imputed BOOLEAN NOT NULL, PRIMARY KEY (device_id, ts))""",
    """CREATE TABLE IF NOT EXISTS gold.daily_quality (
        device_id TEXT NOT NULL, episode_start TIMESTAMPTZ NOT NULL,
        slots_present INTEGER NOT NULL, slots_expected INTEGER NOT NULL,
        completeness DOUBLE PRECISION NOT NULL, n_imputed INTEGER NOT NULL,
        n_late INTEGER NOT NULL, status TEXT NOT NULL, reason TEXT,
        PRIMARY KEY (device_id, episode_start))""",
]

_SQLITE_DDL = [
    """CREATE TABLE IF NOT EXISTS bronze.raw_telemetry (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        topic TEXT NOT NULL, partition INTEGER NOT NULL, msg_offset INTEGER NOT NULL,
        received_at TEXT NOT NULL, raw_text TEXT NOT NULL, payload TEXT,
        UNIQUE (topic, partition, msg_offset))""",
    """CREATE TABLE IF NOT EXISTS bronze.dead_letter (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        topic TEXT, received_at TEXT NOT NULL, raw_text TEXT NOT NULL, reason TEXT NOT NULL)""",
    """CREATE TABLE IF NOT EXISTS silver.fact_energy_10min (
        device_id TEXT NOT NULL, ts TEXT NOT NULL, slot INTEGER NOT NULL,
        p_load_kw REAL NOT NULL, p_pv_kw REAL NOT NULL, p_hydro_kw REAL NOT NULL, soc REAL NOT NULL,
        gen_on INTEGER NOT NULL, gen_time_steps INTEGER NOT NULL,
        flex_remaining_kwh REAL NOT NULL, flex_total_kwh REAL NOT NULL,
        schema_version INTEGER NOT NULL, ingested_at TEXT NOT NULL,
        is_late INTEGER NOT NULL DEFAULT 0, PRIMARY KEY (device_id, ts))""",
    """CREATE TABLE IF NOT EXISTS gold.fact_energy_10min_clean (
        device_id TEXT NOT NULL, ts TEXT NOT NULL, slot INTEGER NOT NULL,
        p_load_kw REAL NOT NULL, p_pv_kw REAL NOT NULL, p_hydro_kw REAL NOT NULL,
        flex_total_kwh REAL NOT NULL, imputed INTEGER NOT NULL, PRIMARY KEY (device_id, ts))""",
    """CREATE TABLE IF NOT EXISTS gold.daily_quality (
        device_id TEXT NOT NULL, episode_start TEXT NOT NULL,
        slots_present INTEGER NOT NULL, slots_expected INTEGER NOT NULL,
        completeness REAL NOT NULL, n_imputed INTEGER NOT NULL,
        n_late INTEGER NOT NULL, status TEXT NOT NULL, reason TEXT,
        PRIMARY KEY (device_id, episode_start))""",
]

DDL = {"postgres": _PG_DDL, "sqlite": _SQLITE_DDL}
SILVER_COLS = ("slot", "p_load_kw", "p_pv_kw", "p_hydro_kw", "soc", "gen_on", "gen_time_steps",
               "flex_remaining_kwh", "flex_total_kwh")


def _dt(v) -> datetime:
    return parse_ts(v) if isinstance(v, str) else v


class Store:
    def __init__(self, conn, dialect: str):
        self.conn, self.dialect = conn, dialect

    @classmethod
    def sqlite(cls, directory: str | None = None) -> "Store":
        """SQLite dengan skema ter-attach; ``directory=None`` berarti in-memory."""
        conn = sqlite3.connect(":memory:" if directory is None else os.path.join(directory, "main.db"))
        for schema in ("bronze", "silver", "gold"):
            target = ":memory:" if directory is None else os.path.join(directory, f"{schema}.db")
            conn.execute(f"ATTACH DATABASE '{target}' AS {schema}")
        return cls(conn, "sqlite")

    @classmethod
    def postgres(cls, dsn: str) -> "Store":
        import psycopg2
        return cls(psycopg2.connect(dsn), "postgres")

    # ------------------------------------------------------------------ dasar
    def _q(self, sql: str) -> str:
        return sql.replace("?", "%s") if self.dialect == "postgres" else sql

    def _exec(self, sql: str, params=()):
        cur = self.conn.cursor()
        cur.execute(self._q(sql), params)
        return cur

    def _rows(self, sql: str, params=()) -> list[dict]:
        cur = self._exec(sql, params)
        cols = [d[0] for d in cur.description]
        return [dict(zip(cols, r)) for r in cur.fetchall()]

    def commit(self) -> None:
        self.conn.commit()

    def rollback(self) -> None:
        self.conn.rollback()

    def init_schema(self) -> None:
        for stmt in DDL[self.dialect]:
            self._exec(stmt)
        self.conn.commit()

    def drop_all(self) -> None:
        """Hapus semua data (hanya untuk uji)."""
        if self.dialect == "postgres":
            for s in ("bronze", "silver", "gold"):
                self._exec(f"DROP SCHEMA IF EXISTS {s} CASCADE")
            self.conn.commit()

    def count(self, table: str) -> int:
        return self._exec(f"SELECT COUNT(*) FROM {table}").fetchone()[0]

    # ----------------------------------------------------------------- bronze
    def insert_bronze(self, topic: str, partition: int, offset: int, received_at: str,
                      raw_text: str, payload_json: str | None) -> bool:
        cur = self._exec(
            "INSERT INTO bronze.raw_telemetry (topic, partition, msg_offset, received_at, raw_text, payload)"
            " VALUES (?,?,?,?,?,?) ON CONFLICT (topic, partition, msg_offset) DO NOTHING",
            (topic, partition, offset, received_at, raw_text, payload_json))
        return cur.rowcount == 1

    def insert_dead_letter(self, topic: str, received_at: str, raw_text: str, reason: str) -> None:
        self._exec("INSERT INTO bronze.dead_letter (topic, received_at, raw_text, reason) VALUES (?,?,?,?)",
                   (topic, received_at, raw_text, reason))

    def dead_letters(self) -> list[dict]:
        return self._rows("SELECT topic, raw_text, reason FROM bronze.dead_letter ORDER BY id")

    # ----------------------------------------------------------------- silver
    def upsert_silver(self, row: dict, ingested_at: str, late_window_steps: int = 6,
                      step_minutes: int = 10) -> str:
        """Hasil: 'inserted', 'inserted_late', 'duplicate', atau 'corrected'."""
        key = (row["device_id"], row["ts"])
        cols = ", ".join(SILVER_COLS)
        existing = self._exec(
            f"SELECT {cols} FROM silver.fact_energy_10min WHERE device_id = ? AND ts = ?", key).fetchone()
        new_vals = tuple(bool(row[c]) if c == "gen_on" else row[c] for c in SILVER_COLS)
        if existing is not None:
            old_vals = tuple(bool(v) if c == "gen_on" else v for c, v in zip(SILVER_COLS, existing))
            if old_vals == new_vals:
                return "duplicate"
            sets = ", ".join(f"{c} = ?" for c in SILVER_COLS)
            self._exec(f"UPDATE silver.fact_energy_10min SET {sets}, ingested_at = ?, schema_version = ?"
                       " WHERE device_id = ? AND ts = ?",
                       (*new_vals, ingested_at, row["schema_version"], *key))
            return "corrected"
        max_ts = self._exec("SELECT MAX(ts) FROM silver.fact_energy_10min WHERE device_id = ?",
                            (row["device_id"],)).fetchone()[0]
        is_late = max_ts is not None and \
            parse_ts(row["ts"]) < _dt(max_ts) - timedelta(minutes=late_window_steps * step_minutes)
        self._exec(
            f"INSERT INTO silver.fact_energy_10min (device_id, ts, {cols}, schema_version, ingested_at, is_late)"
            f" VALUES (?, ?, {', '.join('?' for _ in SILVER_COLS)}, ?, ?, ?)",
            (*key, *new_vals, row["schema_version"], ingested_at, bool(is_late)))
        return "inserted_late" if is_late else "inserted"

    def silver_rows(self, device_id: str, start: str | None = None, end: str | None = None) -> list[dict]:
        sql = "SELECT * FROM silver.fact_energy_10min WHERE device_id = ?"
        params: list = [device_id]
        if start:
            sql += " AND ts >= ?"; params.append(start)
        if end:
            sql += " AND ts < ?"; params.append(end)
        out = self._rows(sql + " ORDER BY ts", params)
        for r in out:
            r["ts"], r["ingested_at"] = _dt(r["ts"]), _dt(r["ingested_at"])
            r["gen_on"], r["is_late"] = bool(r["gen_on"]), bool(r["is_late"])
        return out

    def devices(self) -> list[str]:
        return [r[0] for r in self._exec("SELECT DISTINCT device_id FROM silver.fact_energy_10min "
                                         "ORDER BY device_id").fetchall()]

    # ------------------------------------------------------------------- gold
    def replace_gold_clean(self, device_id: str, start: str, end: str, rows: list[dict]) -> None:
        self._exec("DELETE FROM gold.fact_energy_10min_clean WHERE device_id = ? AND ts >= ? AND ts < ?",
                   (device_id, start, end))
        for r in rows:
            self._exec("INSERT INTO gold.fact_energy_10min_clean (device_id, ts, slot, p_load_kw, p_pv_kw,"
                       " p_hydro_kw, flex_total_kwh, imputed) VALUES (?,?,?,?,?,?,?,?)",
                       (device_id, r["ts"], r["slot"], r["p_load_kw"], r["p_pv_kw"], r["p_hydro_kw"],
                        r["flex_total_kwh"], bool(r["imputed"])))

    def gold_clean_rows(self, device_id: str) -> list[dict]:
        out = self._rows("SELECT * FROM gold.fact_energy_10min_clean WHERE device_id = ? ORDER BY ts",
                         (device_id,))
        for r in out:
            r["ts"], r["imputed"] = _dt(r["ts"]), bool(r["imputed"])
        return out

    def save_daily_quality(self, rec: dict) -> None:
        self._exec(
            "INSERT INTO gold.daily_quality (device_id, episode_start, slots_present, slots_expected,"
            " completeness, n_imputed, n_late, status, reason) VALUES (?,?,?,?,?,?,?,?,?)"
            " ON CONFLICT (device_id, episode_start) DO UPDATE SET slots_present = excluded.slots_present,"
            " slots_expected = excluded.slots_expected, completeness = excluded.completeness,"
            " n_imputed = excluded.n_imputed, n_late = excluded.n_late, status = excluded.status,"
            " reason = excluded.reason",
            (rec["device_id"], rec["episode_start"], rec["slots_present"], rec["slots_expected"],
             rec["completeness"], rec["n_imputed"], rec["n_late"], rec["status"], rec.get("reason")))

    def daily_quality(self, device_id: str) -> list[dict]:
        out = self._rows("SELECT * FROM gold.daily_quality WHERE device_id = ? ORDER BY episode_start",
                         (device_id,))
        for r in out:
            r["episode_start"] = _dt(r["episode_start"])
        return out


def write_postgres_schema(path: str) -> None:
    """Tulis DDL PostgreSQL ke berkas .sql (dipakai docker-compose)."""
    with open(path, "w") as f:
        f.write("-- Dihasilkan dari pipeline/store.py (write_postgres_schema). Jangan edit manual.\n")
        for stmt in _PG_DDL:
            f.write(stmt.strip() + ";\n\n")


__all__ = ["Store", "DDL", "write_postgres_schema", "iso"]
