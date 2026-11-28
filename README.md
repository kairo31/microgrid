# Microgrid Energy Dispatch Optimization & 3D Digital Twin

End-to-end rural microgrid energy management system combining a **Bronze/Silver/Gold telemetry data pipeline**, **Deep Reinforcement Learning (SAC & PPO)** benchmarked against **MILP** and **Rule-Based** control, and an interactive **React + Three.js 3D Digital Twin**.

- **Live 3D Digital Twin:** [https://mikrogrid.annasafyah.dev](https://mikrogrid.annasafyah.dev)

## System Architecture
1. **Data Engineering (`pipeline/`, `sql/`, `infra/`):** Containerized (Docker) ingestion of MQTT edge telemetry (with SQLite outbox buffering) and gridded meteorological datasets (`xarray`) into PostgreSQL/TimescaleDB medallion schemas.
2. **RL Dispatch Optimization (`mg_env.py`, `train_optuna.py`, `train_final.py`):** Custom Gymnasium environment modeling Solar PV, Micro-Hydro (PLTMH), Battery Energy Storage System (BESS), Diesel Genset, and flexible community loads, tuned via Optuna and evaluated across 5 random seeds (500k timesteps) with 95% bootstrap confidence intervals.
3. **3D Digital Twin (`microgrid-3d/`):** Isometric CAD-style 3D visualization built with React, Vite, and Three.js (`@react-three/fiber`) for 24-hour energy flow replay across nominal and distribution-shift stress scenarios.

## Benchmark Summary (Scenario S2 — Medium Fuel Price, 5 Seeds)

| Scenario | MILP (Oracle) | Rule-Based | PPO (Mean ± Std) | SAC (Mean ± Std) |
| :--- | :---: | :---: | :---: | :---: |
| **Test Normal** | 28.92 kRp/d | 78.74 kRp/d | 87.67 ± 10.14 | **82.87 ± 10.85** |
| **Heavy Rain (Hujan Lebat)** | 1.78 kRp/d | 17.08 kRp/d | 20.66 ± 20.69 | **11.36 ± 6.05** |
| **Hydro Outage (PLTMH Padam)** | 51.85 kRp/d | 89.09 kRp/d | 232.95 ± 12.76 | **147.92 ± 33.89** |
| **Extreme Drought (Kemarau Ekstrem)** | 268.16 kRp/d | 354.31 kRp/d | 1294.44 ± 50.67 | **928.86 ± 243.46** |
