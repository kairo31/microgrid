"""Uji asap (smoke) alur RL: baseline, tuning Optuna, resume, dan pelatihan akhir.

Memakai budget sangat kecil; yang diuji adalah alurnya, bukan kualitas kebijakan.
Dilewati otomatis bila stable-baselines3 atau optuna belum terpasang.
"""
import json
import os

import numpy as np
import pytest

pytest.importorskip("stable_baselines3")
pytest.importorskip("optuna")

import evaluate_baselines
import train_final
import train_optuna

TINY = ["--scenario", "S2", "--timesteps", "2048", "--n-checks", "2", "--seeds", "1", "--val-days", "2"]


def _tune(algo, out, n_trials):
    return train_optuna.main(["--algo", algo, "--n-trials", str(n_trials), "--out", str(out), *TINY])


def test_search_spaces_are_valid_and_complete():
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    expected = {
        "sac": {"learning_rate", "gamma", "buffer_size", "tau", "ent_coef", "batch_size",
                "gradient_steps"},
        "ppo": {"learning_rate", "gamma", "clip_range", "n_steps", "gae_lambda", "ent_coef"},
    }
    for algo, keys in expected.items():
        for _ in range(10):   # beberapa sampel agar cabang ent_mode SAC ikut teruji
            trial = optuna.create_study().ask()
            assert set(train_optuna.suggest_params(trial, algo)) == keys


def test_baselines_json_structure(tmp_path):
    out = evaluate_baselines.main(["--scenario", "S2", "--max-days", "2", "--out", str(tmp_path)])
    assert {"val", "test", "shift_kemarau_ekstrem", "shift_pltmh_padam"} <= set(out)
    for name, d in out.items():
        assert len(d["milp"]) == len(d["rule_based"]) == len(d["diesel_only"]) == len(d["days"])
        # MILP adalah batas bawah; diesel-only batas atas
        assert np.all(np.array(d["milp"]) <= np.array(d["rule_based"]) + 1e-3)
        assert np.all(np.array(d["rule_based"]) <= np.array(d["diesel_only"]))
    assert (tmp_path / "baselines_S2_sedang.json").exists()


def test_tuning_budget_is_identical_and_resumable(tmp_path):
    r1 = _tune("sac", tmp_path, 2)
    assert r1["finished"] == 2 and r1["complete"] == 2
    r2 = _tune("sac", tmp_path, 3)                 # target total 3 -> hanya tambah 1
    assert r2["finished"] == 3
    r3 = _tune("ppo", tmp_path, 2)
    b_sac = json.load(open(tmp_path / "best_sac_S2_small_sedang.json"))
    b_ppo = json.load(open(tmp_path / "best_ppo_S2_small_sedang.json"))
    assert b_sac["budget"]["timesteps"] == b_ppo["budget"]["timesteps"]
    assert b_sac["budget"]["seeds"] == b_ppo["budget"]["seeds"]
    assert b_sac["budget"]["val_days"] == b_ppo["budget"]["val_days"]
    assert r3["finished"] == 2


@pytest.mark.parametrize("algo", ["sac", "ppo"])
def test_final_training_end_to_end(tmp_path, algo):
    evaluate_baselines.main(["--scenario", "S2", "--max-days", "2", "--out", str(tmp_path)])
    _tune(algo, tmp_path, 2)
    out = train_final.main([
        "--params", str(tmp_path / f"best_{algo}_S2_small_sedang.json"),
        "--seeds", "2", "--timesteps", "2048", "--eval-every", "1024", "--val-days", "2",
        "--max-eval-days", "2", "--baselines", str(tmp_path / "baselines_S2_sedang.json"),
        "--out", str(tmp_path)])
    assert set(out["per_seed"]) == {100, 101}
    agg = out["aggregate"]["test"]
    assert agg["n_seeds"] == 2 and agg["ci95"][0] <= agg["mean"] <= agg["ci95"][1]
    s100 = out["per_seed"][100]
    assert "gap_abs_vs_milp" in s100["test"] and s100["test"]["gap_abs_vs_milp"] > -1e-6
    assert any(f.startswith("curve_") for f in os.listdir(tmp_path))
    assert any(f.endswith(".zip") for f in os.listdir(tmp_path))


@pytest.mark.parametrize("algo", ["sac", "ppo"])
def test_sde_and_oversample_options_are_persisted_and_used(tmp_path, algo):
    r = train_optuna.main(["--algo", algo, "--n-trials", "2", "--out", str(tmp_path),
                           "--sde-freq", "8", "--oversample-hard", "3", *TINY])
    assert r["model_params"]["use_sde"] is True and r["model_params"]["sde_sample_freq"] == 8
    assert r["budget"]["sde_freq"] == 8 and r["budget"]["oversample_hard"] == 3.0
    out = train_final.main(["--params", str(tmp_path / f"best_{algo}_S2_small_sedang.json"),
                            "--seeds", "1", "--timesteps", "2048", "--eval-every", "1024",
                            "--val-days", "2", "--max-eval-days", "2", "--out", str(tmp_path)])
    assert out["params"]["use_sde"] is True
