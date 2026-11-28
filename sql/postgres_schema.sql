-- Dihasilkan dari pipeline/store.py (write_postgres_schema). Jangan edit manual.
CREATE SCHEMA IF NOT EXISTS bronze;

CREATE SCHEMA IF NOT EXISTS silver;

CREATE SCHEMA IF NOT EXISTS gold;

CREATE TABLE IF NOT EXISTS bronze.raw_telemetry (
        id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
        topic TEXT NOT NULL, partition INTEGER NOT NULL, msg_offset BIGINT NOT NULL,
        received_at TIMESTAMPTZ NOT NULL, raw_text TEXT NOT NULL, payload JSONB,
        UNIQUE (topic, partition, msg_offset));

CREATE TABLE IF NOT EXISTS bronze.dead_letter (
        id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
        topic TEXT, received_at TIMESTAMPTZ NOT NULL, raw_text TEXT NOT NULL, reason TEXT NOT NULL);

CREATE TABLE IF NOT EXISTS silver.fact_energy_10min (
        device_id TEXT NOT NULL, ts TIMESTAMPTZ NOT NULL, slot INTEGER NOT NULL,
        p_load_kw DOUBLE PRECISION NOT NULL, p_pv_kw DOUBLE PRECISION NOT NULL,
        p_hydro_kw DOUBLE PRECISION NOT NULL, soc DOUBLE PRECISION NOT NULL,
        gen_on BOOLEAN NOT NULL, gen_time_steps INTEGER NOT NULL,
        flex_remaining_kwh DOUBLE PRECISION NOT NULL, flex_total_kwh DOUBLE PRECISION NOT NULL,
        schema_version INTEGER NOT NULL, ingested_at TIMESTAMPTZ NOT NULL,
        is_late BOOLEAN NOT NULL DEFAULT FALSE, PRIMARY KEY (device_id, ts));

CREATE TABLE IF NOT EXISTS gold.fact_energy_10min_clean (
        device_id TEXT NOT NULL, ts TIMESTAMPTZ NOT NULL, slot INTEGER NOT NULL,
        p_load_kw DOUBLE PRECISION NOT NULL, p_pv_kw DOUBLE PRECISION NOT NULL,
        p_hydro_kw DOUBLE PRECISION NOT NULL, flex_total_kwh DOUBLE PRECISION NOT NULL,
        imputed BOOLEAN NOT NULL, PRIMARY KEY (device_id, ts));

CREATE TABLE IF NOT EXISTS gold.daily_quality (
        device_id TEXT NOT NULL, episode_start TIMESTAMPTZ NOT NULL,
        slots_present INTEGER NOT NULL, slots_expected INTEGER NOT NULL,
        completeness DOUBLE PRECISION NOT NULL, n_imputed INTEGER NOT NULL,
        n_late INTEGER NOT NULL, status TEXT NOT NULL, reason TEXT,
        PRIMARY KEY (device_id, episode_start));

