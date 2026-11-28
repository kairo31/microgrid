-- Dijalankan otomatis oleh image postgres (docker-entrypoint-initdb.d) sebelum 10_schema.sql.
-- Database metadata Airflow dipisah dari database data microgrid.
CREATE DATABASE airflow;
