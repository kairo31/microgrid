"""Registry model, manajer model edge, dan gerbang promosi champion/challenger.

* ``FileModelRegistry``: registry berbasis berkas (versi, alias, checksum SHA-256, metadata).
* ``MlflowRegistry``: adapter dengan antarmuka sama di atas MLflow Model Registry.
* ``ModelManager``: edge menarik model champion hanya bila registry tersedia; gagal -> tetap
  memakai model lama (tidak pernah berhenti mengontrol karena registry tidak terjangkau).
* ``promote_if_better``: model baru (challenger) di-backtest terhadap champion pada hari-hari
  terakhir dan dipromosikan HANYA bila biaya lebih rendah dan keandalan tidak memburuk.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Callable

from mg_config import MicrogridConfig
from rl_common import evaluate, mean_summary


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _atomic_write_json(path: str, obj) -> None:
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path), suffix=".tmp")
    with os.fdopen(fd, "w") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)


class FileModelRegistry:
    def __init__(self, root: str):
        self.root = root
        os.makedirs(root, exist_ok=True)

    def _dir(self, name: str) -> str:
        d = os.path.join(self.root, name)
        os.makedirs(d, exist_ok=True)
        return d

    def versions(self, name: str) -> list[int]:
        d = self._dir(name)
        return sorted(int(x[1:]) for x in os.listdir(d) if x.startswith("v") and x[1:].isdigit())

    def register(self, name: str, artifact_path: str, metadata: dict | None = None) -> int:
        version = (self.versions(name) or [0])[-1] + 1
        vdir = os.path.join(self._dir(name), f"v{version}")
        os.makedirs(vdir)
        dest = os.path.join(vdir, os.path.basename(artifact_path))
        shutil.copy2(artifact_path, dest)
        meta = {**(metadata or {}), "version": version, "file": os.path.basename(dest),
                "sha256": sha256_file(dest),
                "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
        _atomic_write_json(os.path.join(vdir, "meta.json"), meta)
        return version

    def metadata(self, name: str, version: int) -> dict:
        with open(os.path.join(self._dir(name), f"v{version}", "meta.json")) as f:
            return json.load(f)

    def _aliases_path(self, name: str) -> str:
        return os.path.join(self._dir(name), "aliases.json")

    def set_alias(self, name: str, alias: str, version: int) -> None:
        if version not in self.versions(name):
            raise ValueError(f"versi {version} tidak ada")
        p = self._aliases_path(name)
        aliases = json.load(open(p)) if os.path.exists(p) else {}
        aliases[alias] = version
        _atomic_write_json(p, aliases)

    def get_alias(self, name: str, alias: str) -> int | None:
        p = self._aliases_path(name)
        return json.load(open(p)).get(alias) if os.path.exists(p) else None

    def artifact(self, name: str, version: int) -> str:
        meta = self.metadata(name, version)
        path = os.path.join(self._dir(name), f"v{version}", meta["file"])
        if sha256_file(path) != meta["sha256"]:
            raise IOError(f"checksum model {name} v{version} tidak cocok (berkas rusak)")
        return path


class MlflowRegistry:
    """Adapter MLflow Model Registry (backend SQL, mis. sqlite:///mlflow.db)."""

    def __init__(self, tracking_uri: str, experiment: str = "microgrid"):
        import mlflow
        from mlflow import MlflowClient
        self.mlflow = mlflow
        mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_registry_uri(tracking_uri)
        mlflow.set_experiment(experiment)
        self.client = MlflowClient(tracking_uri=tracking_uri, registry_uri=tracking_uri)

    def register(self, name: str, artifact_path: str, metadata: dict | None = None) -> int:
        from mlflow.exceptions import MlflowException
        metadata = metadata or {}
        digest = sha256_file(artifact_path)
        with self.mlflow.start_run() as run:
            self.mlflow.log_artifact(artifact_path, artifact_path="model")
            self.mlflow.log_params({k: str(v)[:250] for k, v in metadata.items()
                                    if not isinstance(v, (int, float))})
            self.mlflow.log_metrics({k: float(v) for k, v in metadata.items()
                                     if isinstance(v, (int, float)) and not isinstance(v, bool)})
        try:
            self.client.create_registered_model(name)
        except MlflowException:
            pass
        mv = self.client.create_model_version(name, source=f"{run.info.artifact_uri}/model",
                                              run_id=run.info.run_id)
        self.client.set_model_version_tag(name, mv.version, "sha256", digest)
        self.client.set_model_version_tag(name, mv.version, "file", os.path.basename(artifact_path))
        return int(mv.version)

    def set_alias(self, name: str, alias: str, version: int) -> None:
        self.client.set_registered_model_alias(name, alias, str(version))

    def get_alias(self, name: str, alias: str) -> int | None:
        from mlflow.exceptions import MlflowException
        try:
            return int(self.client.get_model_version_by_alias(name, alias).version)
        except MlflowException:
            return None

    def artifact(self, name: str, version: int) -> str:
        mv = self.client.get_model_version(name, str(version))
        local = self.mlflow.artifacts.download_artifacts(artifact_uri=mv.source)
        fname = mv.tags.get("file")
        path = os.path.join(local, fname) if fname and os.path.isdir(local) else local
        if sha256_file(path) != mv.tags.get("sha256"):
            raise IOError(f"checksum model {name} v{version} tidak cocok")
        return path


class ModelManager:
    """Edge menarik model champion dari registry; kegagalan apa pun mempertahankan model lama."""

    def __init__(self, registry, name: str, loader: Callable[[str], Callable], alias: str = "champion"):
        self.registry, self.name, self.loader, self.alias = registry, name, loader, alias
        self.version: int | None = None
        self.predict: Callable | None = None

    def refresh(self) -> str:
        try:
            v = self.registry.get_alias(self.name, self.alias)
            if v is None:
                return "no_alias"
            if v == self.version:
                return "unchanged"
            predict = self.loader(self.registry.artifact(self.name, v))   # verifikasi checksum
        except Exception:
            return "failed_kept_old"
        self.predict, self.version = predict, v
        return f"updated_to_v{v}"


@dataclass
class GateCriteria:
    min_rel_improvement: float = 0.01      # biaya challenger harus >= 1% lebih rendah
    max_ens_increase_kwh: float = 0.1      # energi tak terlayani tidak boleh naik lebih dari ini
    max_flex_unfinished_increase_kwh: float = 0.1
    max_stress_cost_regression: float = 0.05   # pada set stres biaya tidak boleh naik > 5%


@dataclass
class StressSet:
    """Set uji stres (mis. kemarau ekstrem, PLTMH padam): challenger tidak boleh memburuk di sini."""
    name: str
    ds: object
    days: object


def backtest(predict, ds, cfg: MicrogridConfig, days) -> dict:
    return mean_summary(evaluate(predict, ds, cfg, days))


def evaluate_gate(champion: dict, challenger: dict, crit: GateCriteria) -> tuple[bool, dict]:
    c0, c1 = champion["daily_cost"], challenger["daily_cost"]
    rel = (c0 - c1) / c0 if c0 > 0 else 0.0
    checks = {
        "cost_improved": rel >= crit.min_rel_improvement,
        "ens_not_worse": challenger["ens_kwh"] <= champion["ens_kwh"] + crit.max_ens_increase_kwh,
        "flex_not_worse": challenger["flex_unfinished_kwh"]
        <= champion["flex_unfinished_kwh"] + crit.max_flex_unfinished_increase_kwh,
    }
    return all(checks.values()), {"rel_improvement": rel, **checks}


def promote_if_better(registry, name: str, challenger_version: int,
                      loader: Callable[[str], Callable], ds, cfg: MicrogridConfig, days,
                      crit: GateCriteria | None = None, stress_sets=()) -> dict:
    """Backtest champion vs challenger; set alias champion bila lolos. Selalu mencatat keputusan.

    Syarat: (1) pada hari-hari backtest biaya membaik dan keandalan tidak memburuk, dan
    (2) pada SETIAP set stres tidak ada regresi (ENS tidak naik, biaya naik <= batas).
    Backtest hari biasa saja tidak cukup: model yang tidak pernah memakai genset tampak baik
    pada hari mudah tetapi gagal pada hari kering.
    """
    crit = crit or GateCriteria()
    champ_v = registry.get_alias(name, "champion")
    registry.set_alias(name, "challenger", challenger_version)
    new_pred = loader(registry.artifact(name, challenger_version))
    ch_sum = backtest(new_pred, ds, cfg, days)
    champ_pred = loader(registry.artifact(name, champ_v)) if champ_v is not None else None
    stress: dict = {}
    if champ_pred is None:
        promoted, detail, champ_sum = True, {"reason": "belum ada champion"}, None
    else:
        champ_sum = backtest(champ_pred, ds, cfg, days)
        promoted, detail = evaluate_gate(champ_sum, ch_sum, crit)
        if promoted:
            for s in stress_sets:
                cs, ns = backtest(champ_pred, s.ds, cfg, s.days), backtest(new_pred, s.ds, cfg, s.days)
                regress = (ns["daily_cost"] - cs["daily_cost"]) / max(cs["daily_cost"], 1e-9)
                ok = (ns["ens_kwh"] <= cs["ens_kwh"] + crit.max_ens_increase_kwh
                      and regress <= crit.max_stress_cost_regression)
                stress[s.name] = {"ok": ok, "cost_regression": regress, "champion": cs, "challenger": ns}
            if not all(v["ok"] for v in stress.values()):
                promoted = False
                detail = {**detail, "blocked_by_stress": [k for k, v in stress.items() if not v["ok"]]}
    if promoted:
        registry.set_alias(name, "champion", challenger_version)
    return {"promoted": promoted, "challenger": challenger_version, "champion_before": champ_v,
            "champion_summary": champ_sum, "challenger_summary": ch_sum, "detail": detail,
            "stress": stress}
