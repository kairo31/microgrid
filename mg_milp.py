"""MILP perfect-foresight satu episode: batas bawah biaya untuk microgrid.

Memodelkan biaya yang sama dengan ``MicrogridEnv`` (solar, start genset, aging
baterai, ENS, beban fleksibel tak selesai, nilai terminal baterai), lengkap dengan
beban minimum genset serta waktu menyala dan mati minimum. Replay aksi MILP di
environment menghasilkan biaya yang sama (dipakai untuk validasi environment).

Prasyarat kesetaraan: c_ens > c_flex > nilai terminal, sehingga solusi optimal tidak
menahan energi tak terlayani sambil mengisi baterai atau menjalankan beban fleksibel.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import lil_matrix

from mg_config import MicrogridConfig


def solve_day_milp(ds, day: int, soc0: float = 0.6, cfg: MicrogridConfig | None = None,
                   time_limit: float = 120.0, mip_rel_gap: float = 1e-6) -> dict:
    cfg = cfg or MicrogridConfig()
    T, dt = cfg.steps, cfg.dt_h
    load, ren = ds.p_load[day], ds.p_pv[day] + ds.p_hydro[day]
    flex_kwh = float(ds.flex_kwh[day])

    CH, DIS, G, U, Y, F, M, W = (np.arange(i * T, (i + 1) * T) for i in range(8))
    SOC = np.arange(8 * T, 9 * T + 1)
    FU, UT = 9 * T + 1, 9 * T + 2
    n = 9 * T + 3

    c = np.zeros(n)
    c[CH] = c[DIS] = cfg.c_bat * dt
    c[G] = cfg.fuel_price * cfg.gen_fuel_a * dt
    c[U] = cfg.fuel_price * cfg.gen_fuel_b * cfg.gen_rated_kw * dt
    c[Y] = cfg.c_start
    c[M] = cfg.c_ens * dt
    c[FU] = cfg.c_flex
    c[UT] = cfg.lambda_ref * cfg.bat_capacity_kwh

    lb, ub = np.zeros(n), np.full(n, np.inf)
    ub[CH] = ub[DIS] = cfg.bat_pmax_kw
    ub[G] = cfg.gen_rated_kw
    ub[U] = ub[Y] = 1.0
    ub[F] = cfg.flex_pmax_kw
    ub[M] = load
    lb[SOC], ub[SOC] = cfg.soc_min, cfg.soc_max
    lb[SOC[0]] = ub[SOC[0]] = soc0
    integrality = np.zeros(n)
    integrality[U] = integrality[Y] = 1

    # Kesetaraan: neraca bus (T), dinamika SoC (T), energi fleksibel (1)
    A_eq = lil_matrix((2 * T + 1, n))
    b_eq = np.zeros(2 * T + 1)
    for k in range(T):
        A_eq[k, G[k]] = 1.0; A_eq[k, DIS[k]] = 1.0; A_eq[k, M[k]] = 1.0
        A_eq[k, F[k]] = -1.0; A_eq[k, CH[k]] = -1.0; A_eq[k, W[k]] = -1.0
        b_eq[k] = load[k] - ren[k]
        r = T + k
        A_eq[r, SOC[k + 1]] = 1.0; A_eq[r, SOC[k]] = -1.0
        A_eq[r, CH[k]] = -cfg.eta_ch * dt / cfg.bat_capacity_kwh
        A_eq[r, DIS[k]] = dt / (cfg.eta_dis * cfg.bat_capacity_kwh)
    for k in range(T):
        A_eq[2 * T, F[k]] = dt
    A_eq[2 * T, FU] = 1.0
    b_eq[2 * T] = flex_kwh

    # Ketidaksetaraan (A_ub x <= b_ub)
    rows, rhs = [], []

    def add(coefs, bound):
        rows.append(coefs)
        rhs.append(bound)

    for k in range(T):
        add({G[k]: 1.0, U[k]: -cfg.gen_rated_kw}, 0.0)
        add({U[k]: cfg.gen_min_kw, G[k]: -1.0}, 0.0)
        # start: y_k >= u_k - u_(k-1)  (u_(-1) = 0)
        d = {Y[k]: -1.0, U[k]: 1.0}
        if k > 0:
            d[U[k - 1]] = -1.0
        add(d, 0.0)
        # waktu menyala minimum
        for j in range(1, cfg.gen_min_up):
            if k + j < T:
                d = {U[k]: 1.0, U[k + j]: -1.0}
                if k > 0:
                    d[U[k - 1]] = -1.0
                add(d, 0.0)
        # waktu mati minimum
        if k > 0:
            for j in range(1, cfg.gen_min_down):
                if k + j < T:
                    add({U[k + j]: 1.0, U[k - 1]: 1.0, U[k]: -1.0}, 1.0)
    add({SOC[T]: -1.0, UT: -1.0}, -soc0)

    A_ub = lil_matrix((len(rows), n))
    for i, d in enumerate(rows):
        for j, v in d.items():
            A_ub[i, j] += v
    b_ub = np.asarray(rhs)

    res = milp(c, integrality=integrality, bounds=Bounds(lb, ub),
               constraints=[LinearConstraint(A_eq.tocsr(), b_eq, b_eq),
                            LinearConstraint(A_ub.tocsr(), -np.inf, b_ub)],
               options={"time_limit": time_limit, "mip_rel_gap": mip_rel_gap})
    if res.x is None:
        raise RuntimeError(f"MILP hari {day} gagal: {res.message}")

    x = res.x
    u = np.round(x[U]).astype(int)
    g = x[G]
    span = cfg.gen_rated_kw - cfg.gen_min_kw
    a_gen = np.where(u == 1, np.maximum((g - cfg.gen_min_kw) / span, 1e-9), -1.0)
    return {
        "cost": float(res.fun),
        "status": int(res.status),
        "a_bat": (x[CH] - x[DIS]) / cfg.bat_pmax_kw,
        "a_gen": a_gen,
        "a_flex": 2.0 * x[F] / cfg.flex_pmax_kw - 1.0,
        "u": u, "g": g, "soc": x[SOC], "unmet": x[M], "dump": x[W],
    }
