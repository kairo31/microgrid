"""Unit test Fase 1 microgrid: fisika, genset, reward, data, dan replay MILP."""
from dataclasses import replace

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from mg_config import MicrogridConfig
from mg_data import (BLOCKS, MGDataset, generate_dataset, make_shift_sets, make_splits)
from mg_env import (DieselOnlyPolicy, MicrogridEnv, RuleBasedPolicy, balance,
                    project_battery, project_genset, rollout, soc_delta,
                    without_renewables)
from mg_milp import solve_day_milp

CFG = MicrogridConfig()


@pytest.fixture(scope="module")
def ds():
    return generate_dataset(n_days=360, seed=7)


def _replay(env, sol, day, soc0):
    env.reset(seed=0, options={"day": day, "soc0": soc0})
    for k in range(CFG.steps):
        _, _, _, _, info = env.step(np.array([sol["a_bat"][k], sol["a_gen"][k], sol["a_flex"][k]]))
    return info["episode_summary"]


# ---------------------------------------------------------------- fisika
def test_soc_delta_includes_efficiency():
    assert soc_delta(15.0, CFG) == pytest.approx(0.95 * 15.0 / 6.0 / 60.0)
    assert soc_delta(-15.0, CFG) == pytest.approx(-15.0 / 0.95 / 6.0 / 60.0)


def test_battery_projection_limits():
    rng = np.random.default_rng(0)
    for _ in range(2000):
        soc, a = rng.uniform(0.2, 1.0), rng.uniform(-1.5, 1.5)
        p = project_battery(a, soc, CFG)
        assert abs(p) <= CFG.bat_pmax_kw + 1e-9
        new = soc + soc_delta(p, CFG)
        assert CFG.soc_min - 1e-9 <= new <= CFG.soc_max + 1e-9


def test_genset_min_load_and_range():
    on, p = project_genset(0.0001, False, CFG.gen_min_down, CFG)
    assert on and p == pytest.approx(CFG.gen_min_kw, abs=1e-2)
    on, p = project_genset(1.0, False, CFG.gen_min_down, CFG)
    assert on and p == pytest.approx(CFG.gen_rated_kw)
    assert project_genset(-0.5, False, CFG.gen_min_down, CFG) == (False, 0.0)


def test_genset_min_up_and_min_down_enforced():
    on, p = project_genset(-1.0, True, CFG.gen_min_up - 1, CFG)   # belum boleh mati
    assert on and p == pytest.approx(CFG.gen_min_kw)
    assert project_genset(-1.0, True, CFG.gen_min_up, CFG) == (False, 0.0)
    assert project_genset(1.0, False, CFG.gen_min_down - 1, CFG) == (False, 0.0)  # belum boleh nyala


@pytest.mark.parametrize("load,ren,gen,bat,flex", [
    (5.0, 8.0, 0.0, 3.0, 2.0),      # surplus
    (10.0, 2.0, 0.0, 0.0, 4.0),     # defisit: flex dikorbankan lebih dulu
    (10.0, 2.0, 0.0, 6.0, 0.0),     # defisit: pengisian dikurangi
    (12.0, 1.0, 0.0, -3.0, 0.0),    # defisit tersisa -> ENS
    (3.0, 0.0, 15.0, -5.0, 0.0),    # genset berlebih -> dump
])
def test_balance_identity_and_priority(load, ren, gen, bat, flex):
    b, f, unmet, dump = balance(load, ren, gen, bat, flex)
    assert unmet >= 0 and dump >= 0 and f <= flex + 1e-12
    assert unmet * dump == 0.0
    lhs = ren + gen + max(-b, 0.0)
    rhs = (load - unmet) + f + max(b, 0.0) + dump
    assert lhs == pytest.approx(rhs)
    if unmet > 0:
        assert f == 0.0 and b <= 0.0   # flex dan pengisian habis lebih dulu


def test_battery_discharge_follows_load_not_setpoint():
    b, f, unmet, dump = balance(6.0, 2.0, 0.0, -15.0, 0.0)   # defisit 4 kW, diminta 15 kW
    assert b == pytest.approx(-4.0) and unmet == 0.0 and dump == 0.0
    b, f, unmet, dump = balance(3.0, 8.0, 0.0, -10.0, 0.0)   # tanpa defisit -> tidak melepas
    assert b == 0.0 and dump == pytest.approx(5.0)


def test_balance_priority_flex_before_fixed_load():
    b, f, unmet, dump = balance(6.0, 8.0, 0.0, 0.0, 4.0)
    assert unmet == 0.0 and f == pytest.approx(2.0)


# ---------------------------------------------------------------- environment
def test_gymnasium_check_env(ds):
    check_env(MicrogridEnv(ds.subset(0, 20)), skip_render_check=True)


def test_episode_length_and_termination(ds):
    env = MicrogridEnv(ds)
    env.reset(seed=0)
    for i in range(CFG.steps):
        _, _, term, trunc, _ = env.step(np.zeros(3))
        assert not trunc and term == (i == CFG.steps - 1)


@pytest.mark.parametrize("use_forecast,dim", [(False, 10), (True, 16)])
def test_observation_dimension(ds, use_forecast, dim):
    env = MicrogridEnv(ds, replace(CFG, use_forecast=use_forecast))
    obs, _ = env.reset(seed=0)
    assert obs.shape == (dim,) and env.observation_space.contains(obs)


def test_reset_reproducible(ds):
    o1, i1 = MicrogridEnv(ds).reset(seed=3)
    o2, i2 = MicrogridEnv(ds).reset(seed=3)
    assert np.array_equal(o1, o2) and i1 == i2


def test_invariants_under_random_policy(ds):
    env = MicrogridEnv(ds)
    rng = np.random.default_rng(1)
    for day in (0, 100, 200):
        env.reset(seed=day, options={"day": day})
        gen_seq, flex_done, done = [], 0.0, False
        while not done:
            _, r, term, trunc, i = env.step(rng.uniform(-1, 1, 3))
            lhs = i["p_pv"] + i["p_hydro"] + i["p_gen"] + max(-i["p_bat"], 0.0)
            rhs = (i["p_load"] - i["p_unmet"]) + i["p_flex"] + max(i["p_bat"], 0.0) + i["p_dump"]
            assert lhs == pytest.approx(rhs)
            assert CFG.soc_min - 1e-9 <= i["soc"] <= CFG.soc_max + 1e-9
            assert r == pytest.approx(-i["cost_total"] * CFG.reward_scale)
            gen_seq.append(i["gen_on"])
            flex_done += i["p_flex"] * CFG.dt_h
            done = term or trunc
        assert flex_done <= ds.flex_kwh[day] + 1e-6
        runs, cur, n = [], gen_seq[0], 0
        for g in gen_seq:
            if g == cur:
                n += 1
            else:
                runs.append((cur, n)); cur, n = g, 1
        for idx, (state, length) in enumerate(runs):   # run terakhir terpotong akhir episode
            if state:
                assert length >= CFG.gen_min_up
            elif idx > 0:
                assert length >= CFG.gen_min_down


def test_genset_fuel_and_start_cost():
    ds1 = generate_dataset(3, seed=0, with_hydro=False)
    env = MicrogridEnv(ds1)
    env.reset(seed=0, options={"day": 0, "soc0": 0.6})
    _, _, _, _, i = env.step(np.array([0.0, 1.0, -1.0]))     # genset daya penuh
    fuel = (CFG.gen_fuel_a * CFG.gen_rated_kw + CFG.gen_fuel_b * CFG.gen_rated_kw) * CFG.dt_h
    assert i["cost_fuel"] == pytest.approx(CFG.fuel_price * fuel)
    assert i["cost_start"] == CFG.c_start
    _, _, _, _, i2 = env.step(np.array([0.0, 1.0, -1.0]))
    assert i2["cost_start"] == 0.0


def test_terminal_costs():
    ds1 = generate_dataset(3, seed=0)
    env = MicrogridEnv(ds1)
    s_drain, _ = rollout(env, lambda o: np.array([-1.0, -1.0, 1.0], dtype=np.float32), 0, soc0=0.9)
    assert s_drain["cost_term"] > 0.0
    s_idle, _ = rollout(env, lambda o: np.array([0.0, -1.0, -1.0], dtype=np.float32), 0, soc0=0.6)
    assert s_idle["cost_flex"] == pytest.approx(CFG.c_flex * ds1.flex_kwh[0])
    assert s_idle["cost_term"] == 0.0


def test_day_weights_bias_sampling_and_validation(ds):
    w = np.zeros(len(ds))
    w[7] = 1.0
    env = MicrogridEnv(ds, day_weights=w)
    assert all(env.reset(seed=i)[1]["day"] == 7 for i in range(5))
    env.reset(seed=0, options={"day": 3})            # options tetap menimpa bobot
    assert env.day == 3
    with pytest.raises(ValueError):
        MicrogridEnv(ds, day_weights=np.ones(3))


def test_reference_policies_run(ds):
    env, env_d = MicrogridEnv(ds), MicrogridEnv(without_renewables(ds))
    for day in (0, 120, 250):
        s, _ = rollout(env, RuleBasedPolicy(CFG), day)
        assert s["flex_unfinished_kwh"] < 1e-6 and s["ens_kwh"] < 1e-6
        sd, _ = rollout(env_d, DieselOnlyPolicy(CFG), day)
        assert sd["daily_cost"] > s["daily_cost"]


# ---------------------------------------------------------------- data
def test_dataset_statistics(ds):
    total = ds.p_load.sum(axis=1) * CFG.dt_h + ds.flex_kwh
    assert total.mean() == pytest.approx(CFG.load_daily_kwh, rel=0.06)
    assert ds.p_pv.min() >= 0 and ds.p_pv.max() <= CFG.pv_peak_kw + 1e-9
    assert np.all(ds.p_pv[:, 37:107] == 0.0)
    assert ds.p_hydro.min() >= 0 and ds.p_hydro.max() <= CFG.hydro_rated_kw + 1e-9
    assert np.all(ds.flex_kwh > 0)


def test_dry_season_has_less_hydro_than_wet():
    d = generate_dataset(360, seed=3)
    e = d.p_hydro.sum(axis=1) * CFG.dt_h
    assert e[150:215].mean() < e[0:30].mean()


def test_pv_and_hydro_negatively_correlated():
    d = generate_dataset(360, seed=3)
    pv, hy = d.p_pv.sum(axis=1), d.p_hydro.sum(axis=1)
    assert np.corrcoef(pv, hy)[0, 1] < -0.1


def test_s1_has_no_hydro():
    assert generate_dataset(10, seed=0, with_hydro=False).p_hydro.max() == 0.0


def test_splits_sizes_disjoint_and_seasonally_mixed():
    sp = make_splits(seed=0)
    assert (len(sp["train"]), len(sp["val"]), len(sp["test"])) == (180, 60, 120)
    all_blocks = sorted(b for v in BLOCKS.values() for b in v)
    assert all_blocks == list(range(12))
    for blocks in BLOCKS.values():     # tiap split memuat paruh pertama dan kedua tahun
        assert min(blocks) < 6 <= max(blocks)


def test_shift_sets_behave_as_described():
    sets = make_shift_sets(seed=1000)
    # pembanding: periode musim yang sama tanpa perubahan
    dry_base = generate_dataset(60, seed=1000, start_doy=152)
    wet_base = generate_dataset(60, seed=1000, start_doy=335)
    mid_base = generate_dataset(60, seed=1000, start_doy=60)
    assert sets["kemarau_ekstrem"].p_hydro.mean() < dry_base.p_hydro.mean()
    assert sets["hujan_lebat"].p_pv.mean() < wet_base.p_pv.mean()
    assert sets["beban_naik"].p_load.sum() > 1.1 * mid_base.p_load.sum()
    assert (sets["pltmh_padam"].p_hydro.max(axis=1) == 0).sum() >= 1
    # kemarau ekstrem memang kering: debit jauh di bawah rata-rata musim hujan
    assert sets["kemarau_ekstrem"].p_hydro.mean() < 0.6 * wet_base.p_hydro.mean()


def test_reproducible_and_save_load(tmp_path):
    a, b = generate_dataset(30, seed=5), generate_dataset(30, seed=5)
    assert np.array_equal(a.p_hydro, b.p_hydro)
    path = str(tmp_path / "d.npz")
    a.save(path)
    back = MGDataset.load(path)
    assert np.array_equal(back.p_pv, a.p_pv) and back.meta["seed"] == 5


def test_to_frames(ds):
    pytest.importorskip("pandas")
    ts, daily = ds.to_frames()
    assert len(ts) == len(ds) * CFG.steps and len(daily) == len(ds)


# ---------------------------------------------------------------- MILP
@pytest.mark.parametrize("with_hydro", [True, False])
def test_milp_replay_matches_env_and_beats_rule_based(with_hydro):
    d = generate_dataset(360, seed=11, with_hydro=with_hydro)
    env = MicrogridEnv(d)
    for day in (10, 100, 170, 260):
        sol = solve_day_milp(d, day, soc0=0.6)
        e = _replay(env, sol, day, 0.6)
        assert e["daily_cost"] == pytest.approx(sol["cost"], abs=1e-3)
        rule, _ = rollout(env, RuleBasedPolicy(CFG), day, soc0=0.6)
        assert sol["cost"] <= rule["daily_cost"] + 1e-3


def test_milp_respects_genset_constraints_and_serves_load():
    d = generate_dataset(30, seed=2, with_hydro=False)
    sol = solve_day_milp(d, 5, soc0=0.6)
    u, g = sol["u"], sol["g"]
    assert np.all(g[u == 0] < 1e-6) and np.all(g[u == 1] >= CFG.gen_min_kw - 1e-6)
    assert sol["unmet"].sum() < 1e-6
    assert sol["soc"][-1] >= 0.6 - 0.05   # penalti terminal lunak, bukan batas keras
