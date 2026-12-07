import numpy as np
from model.interpolation import NaturalCubicSpline, MonotonePCHIP
from model.system import compute_perturbation_energy
from model.solvers import solve_moc

# Пример параметров (не зашиты в солвер, передаются снаружи)
params = {
    "L": 500.0,          # Длина трубы, м
    "D": 0.2,            # Диаметр, м
    "e": 0.008,          # Толщина стенки, м
    "E": 2.0e11,         # Модуль Юнга (сталь), Па
    "K": 2.1e9,          # Модуль упругости воды, Па
    "rho": 1000.0,       # Плотность воды, кг/м^3
    "lam": 0.0,          # Без трения для точной проверки формулы Жуковского
    "P0": 4.0e5,         # Давление в резервуаре (избыточное), Па
    "P_out": 0.0,        # Атмосферное давление за краном (избыточное), Па
    "P_atm": 101325.0,   # Атмосферное давление для пересчёта в абсолютное, Па
    "V0": 1.0,           # Начальная скорость потока, м/с
    "Vg0": 0.0,          # Без воздушного колпака
    "T_sim": 3.0,        # Время моделирования, с
    "Nx": 200,           # Число ячеек по длине
}

# Табличная характеристика шарового крана (угол в градусах -> степень открытия tau)
theta_tab = [0.0, 15.0, 30.0, 45.0, 60.0, 75.0, 90.0]
tau_tab   = [1.0, 0.92, 0.72, 0.45, 0.20, 0.05, 0.0]
tau_spline = NaturalCubicSpline(theta_tab, tau_tab)

# Мгновенное закрытие крана (T_close < dt)
theta_law = MonotonePCHIP([0.0, 1e-6, 0.25, 0.5, 1.0], [0.0, 90.0, 90.0, 90.0, 90.0])

res = solve_moc(params, theta_law, tau_spline)

# 1. Проверка скачка давления Жуковского: dP = rho * c * V0
dP_num = np.max(res["P"][:, -1]) - params["P0"]
dP_exact = params["rho"] * res["c"] * params["V0"]
print(f"Статус расчёта:      {res['stopped_reason']}")
print(f"Ошибка Жуковского:   {abs(dP_num - dP_exact):.3e} Па (требуется < 1e-10)")

# 2. Проверка сохранения полной энергии возмущений при lambda = 0 (после закрытия крана)
E_tot, _, _ = compute_perturbation_energy(res["x"], res["P"], res["V"], res["Vg"], params)
# Сравниваем энергию на всех шагах после полного закрытия (n >= 2)
E_drift = np.max(np.abs(E_tot[2:] - E_tot[2]))
print(f"Дрейф энергии:       {E_drift:.3e} Дж")