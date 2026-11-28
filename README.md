# Microgrid Energy Dispatch Optimization and 3D Digital Twin

An end-to-end rural microgrid project combining a telemetry data pipeline, energy dispatch optimization, and an interactive 3D digital twin.

- **Live 3D digital twin:** [mikrogrid.annasafyah.dev](https://mikrogrid.annasafyah.dev)

## 3D digital twin

![Microgrid 3D digital twin simulation](docs/microgrid-3d-simulation.png)

## Project overview

- **Data pipeline** (`pipeline/`, `sql/`, `infra/`): Docker-based ingestion of MQTT edge telemetry, buffered locally with SQLite, and gridded weather data into PostgreSQL/TimescaleDB medallion layers.
- **Dispatch optimization** (`mg_env.py`, `train_optuna.py`, `train_final.py`): A custom Gymnasium environment for solar PV, micro-hydro (PLTMH), battery storage (BESS), diesel generation, and flexible community loads. SAC and PPO are benchmarked against MILP and rule-based controllers.
- **3D digital twin** (`microgrid-3d/`): An isometric React, Vite, and Three.js visualization for replaying 24-hour energy flows under nominal and distribution-shift scenarios.

## Benchmark results

Scenario S2 (medium fuel price), evaluated over five seeds. Lower daily cost is better. Values are mean ± standard deviation in thousand Indonesian rupiah per day (kRp/day).

| Evaluation scenario | MILP (oracle) | Rule-based | PPO | SAC |
| :--- | ---: | ---: | ---: | ---: |
| Normal test set | 28.92 | 78.74 | 87.67 ± 10.14 | **82.87 ± 10.85** |
| Heavy rain | 1.78 | 17.08 | 20.66 ± 20.69 | **11.36 ± 6.05** |
| Hydro outage | 51.85 | 89.09 | 232.95 ± 12.76 | **147.92 ± 33.89** |
| Extreme drought | 268.16 | 354.31 | 1,294.44 ± 50.67 | **928.86 ± 243.46** |

The training and evaluation scripts also report 95% bootstrap confidence intervals across seeds.

## Run locally

### 3D digital twin

From the repository root:

```sh
cd microgrid-3d
npm install
npm run dev
```

### Dispatch optimization

Install the Python dependencies from the repository root, then tune a model:

```sh
python -m pip install -r requirements.txt
python train_optuna.py --algo sac --scenario S2
```

To train and evaluate using the tuning results:

```sh
python train_final.py --params out/best_sac_S2_small_sedang.json --seeds 5 --timesteps 500000
```

## Data and assumptions

The dispatch environment uses synthetic load, solar, and hydro data. System parameters and economic values are illustrative assumptions, not field-validated measurements; see `mg_config.py` before using or adapting the model.

## License

This project is licensed under the [MIT License](LICENSE).
