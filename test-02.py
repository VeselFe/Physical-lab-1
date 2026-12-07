import numpy as np
from model.interpolation import NaturalCubicSpline, MonotonePCHIP
from model.solvers import solve_moc, solve_moc_composite, solve_lax_friedrichs, solve_maccormack
from model.optimization import optimize_closure_law, find_min_air_vessel

params = {
    "L": 500.0, "D": 0.2, "e": 0.008, "E": 2.0e11,
    "K": 2.1e9, "rho": 1000.0, "lam": 0.02,
    "P0": 6.0e5, "P_out": 0.0, "P_atm": 101325.0,
    "V0": 1.0, "Vg0": 0.0, "T_sim": 4.0, "Nx": 100,
}

tau_spline = NaturalCubicSpline(
    [0.0, 15.0, 30.0, 45.0, 60.0, 75.0, 90.0],
    [1.0, 0.92, 0.72, 0.45, 0.20, 0.05, 0.0],
)
theta_lin = MonotonePCHIP([0.0, 0.5, 1.0, 1.5, 2.0], [0.0, 22.5, 45.0, 67.5, 90.0])

# 1. Проверка схем при Cu = 0.5
r_lf = solve_lax_friedrichs(params, theta_lin, tau_spline, Cu=0.5)
r_mc = solve_maccormack(params, theta_lin, tau_spline, Cu=0.5)
print("Лакс-Фридрихс:", r_lf["stopped_reason"], "P_max =", np.max(r_lf["P"][:, -1]) / 1e5, "бар")
print("Мак-Кормак:    ", r_mc["stopped_reason"], "P_max =", np.max(r_mc["P"][:, -1]) / 1e5, "бар")

# 2. Оптимизация закона закрытия за T_close = 2.0 с
opt = optimize_closure_law(params, tau_spline, T_close=2.0, n_cycles=3, tol=0.5, n_coarse=9)
print("Оптимальные узлы theta:", np.round(opt["theta_opt"], 2), "P_max =", opt["P_max"] / 1e5, "бар")

# 3. Подбор минимального объёма воздушного колпака (P_max <= 1.5 * P0)
ves = find_min_air_vessel(params, theta_lin, tau_spline, Vg_min=0.001, Vg_max=0.5, n_scan=10, tol=1e-3)
print("Мин. объём колпака Vg0 =", round(ves["Vg0_opt"], 4), "м^3, P_max =", ves["P_max"] / 1e5, "бар")