import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

from model.interpolation import NaturalCubicSpline, MonotonePCHIP
from model.system import wave_speed, compute_perturbation_energy
from model.solvers import (
    solve_moc,
    solve_moc_composite,
    solve_lax_friedrichs,
    solve_maccormack,
)
from visualisation.visual import (
    animate_water_hammer,
    plot_characteristics_diagram,
    plot_steel_vs_plastic,
    plot_peak_pressure_vs_tclose,
)

OUT_DIR = "results"
os.makedirs(OUT_DIR, exist_ok=True)


def get_base_params():
    """Базовый словарь параметров (передаётся в решатели явно, без зашитых констант)."""
    return {
        "L": 500.0,          # Длина трубы, м
        "D": 0.2,            # Внутренний диаметр, м
        "e": 0.008,          # Толщина стенки, м
        "E": 2.0e11,         # Модуль Юнга стали, Па
        "K": 2.1e9,          # Модуль упругости воды, Па
        "rho": 1000.0,       # Плотность воды, кг/м^3
        "lam": 0.02,         # Коэффициент трения Дарси
        "P0": 6.0e5,         # Давление в резервуаре (изб.), Па
        "P_out": 0.0,        # Давление за краном (изб.), Па
        "P_atm": 101325.0,   # Атмосферное давление, Па
        "P_vap": 2300.0,     # Давление насыщенного пара, Па
        "V0": 1.0,           # Начальная скорость потока, м/с
        "Vg0": 0.0,          # Начальный объём воздуха в колпаке, м^3
        "gamma": 1.4,        # Показатель адиабаты воздуха
        "T_sim": 4.0,        # Время моделирования, с
        "Nx": 120,           # Число пространственных ячеек
    }


def get_valve_spline():
    """Табличная характеристика шарового крана tau(theta)."""
    theta_tab = [0.0, 15.0, 30.0, 45.0, 60.0, 75.0, 90.0]
    tau_tab = [1.0, 0.92, 0.72, 0.45, 0.20, 0.05, 0.0]
    return NaturalCubicSpline(theta_tab, tau_tab)


def make_linear_closure(T_close, theta_max=90.0):
    """Монотонный закон закрытия крана theta(t) по 5 узлам."""
    t_nodes = np.linspace(0.0, max(T_close, 1e-6), 5)
    th_nodes = np.linspace(0.0, theta_max, 5)
    return MonotonePCHIP(t_nodes, th_nodes)


# =====================================================================
# 1. ОБЯЗАТЕЛЬНЫЕ ПРОВЕРКИ: СХОДИМОСТЬ (log-log), ЖУКОВСКИЙ, 4L/c, ЭНЕРГИЯ
# =====================================================================
def run_verifications():
    print("\n=== 1. ОБЯЗАТЕЛЬНЫЕ ПРОВЕРКИ ===")
    tau_fn = get_valve_spline()

    # 1А. Экспериментальный порядок сходимости (Лакс-Фридрихс и Мак-Кормак)
    p_conv = get_base_params()
    p_conv["lam"] = 0.0
    p_conv["P0"] = 15.0e5
    p_conv["T_sim"] = 1.0
    theta_smooth = make_linear_closure(0.8)

    Nx_ref = 1280
    res_ref = solve_moc(dict(p_conv, Nx=Nx_ref), theta_smooth, tau_fn)
    P_ref_end = res_ref["P"][-1]

    Nx_list = [40, 80, 160, 320]
    dx_list = [p_conv["L"] / nx for nx in Nx_list]
    err_lf, err_mc = [], []

    for nx in Nx_list:
        stride = Nx_ref // nx
        p_run = dict(p_conv, Nx=nx)
        r_lf = solve_lax_friedrichs(p_run, theta_smooth, tau_fn, Cu=0.5)
        r_mc = solve_maccormack(p_run, theta_smooth, tau_fn, Cu=0.5)
        err_lf.append(np.linalg.norm(r_lf["P"][-1] - P_ref_end[::stride]) / np.sqrt(nx + 1))
        err_mc.append(np.linalg.norm(r_mc["P"][-1] - P_ref_end[::stride]) / np.sqrt(nx + 1))

    slope_lf = np.polyfit(np.log(dx_list), np.log(err_lf), 1)[0]
    slope_mc = np.polyfit(np.log(dx_list), np.log(err_mc), 1)[0]
    print(f"Порядок сходимости Лакса-Фридрихса: {slope_lf:.2f} (ожидается ~1.0)")
    print(f"Порядок сходимости Мак-Кормака:     {slope_mc:.2f} (ожидается ~2.0)")

    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    ax.loglog(dx_list, err_lf, "ro-", lw=2, label=f"Лакс–Фридрихс (наклон = {slope_lf:.2f})")
    ax.loglog(dx_list, err_mc, "bs-", lw=2, label=f"Мак-Кормак (наклон = {slope_mc:.2f})")

    x0_tri, x1_tri = dx_list[1], dx_list[2]
    y0_tri = err_mc[1] * 0.65
    y1_tri = y0_tri * (x1_tri / x0_tri) ** 2
    ax.plot([x0_tri, x1_tri, x1_tri, x0_tri], [y0_tri, y0_tri, y1_tri, y0_tri], "k-", lw=1.2)
    ax.text(x1_tri * 1.05, np.sqrt(y0_tri * y1_tri), "наклон 2", fontsize=10)

    ax.set_xlabel(r"Шаг сетки $\Delta x$, м")
    ax.set_ylabel(r"Среднеквадратичная ошибка давления $L_2$, Па")
    ax.set_title("Экспериментальный порядок сходимости схем (Cu = 0.5)")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/01_convergence_loglog.png", dpi=200)
    plt.close()

    # 1Б. Скачок Жуковского, период 4L/c и сохранение энергии возмущений (с колпаком и без)
    p_en = get_base_params()
    p_en["lam"] = 0.0
    p_en["P0"] = 18.0e5
    p_en["T_sim"] = 3.5
    p_en["Nx"] = 200
    theta_inst = make_linear_closure(1e-6)

    res_no_ves = solve_moc(p_en, theta_inst, tau_fn)
    p_en_ves = dict(p_en, Vg0=0.15)
    res_ves = solve_moc(p_en_ves, theta_inst, tau_fn)

    dP_num = np.max(res_no_ves["P"][:, -1]) - p_en["P0"]
    dP_exact = p_en["rho"] * res_no_ves["c"] * p_en["V0"]
    rel_err_j = abs(dP_num - dP_exact) / dP_exact

    E1, _, _ = compute_perturbation_energy(res_no_ves["x"], res_no_ves["P"], res_no_ves["V"], res_no_ves["Vg"], p_en)
    E2, Ep2, Eg2 = compute_perturbation_energy(res_ves["x"], res_ves["P"], res_ves["V"], res_ves["Vg"], p_en_ves)

    T_per = 4.0 * p_en["L"] / res_no_ves["c"]
    print(f"Отн. ошибка скачка Жуковского:     {rel_err_j:.3e} (допуск < 1e-10)")
    print(f"Теоретический период 4L/c:         {T_per:.4f} с")
    print(f"Отн. дрейф энергии без колпака:    {np.max(np.abs(E1[2:] - E1[2])) / E1[2]:.3e}")
    print(f"Отн. дрейф энергии с колпаком:      {np.max(np.abs(E2[2:] - E2[2])) / E2[2]:.3e}")

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 7))
    ax1.plot(res_no_ves["t"], res_no_ves["P"][:, -1] / 1e5, "b-", lw=1.8, label="Без колпака (период 4L/c)")
    ax1.plot(res_ves["t"], res_ves["P"][:, -1] / 1e5, "g--", lw=1.8, label="С воздушным колпаком (Vg0 = 0.15 м³)")
    for k in range(1, 3):
        ax1.axvline(k * T_per, color="gray", ls=":", label="Кратные 4L/c" if k == 1 else "")
    ax1.set_ylabel("Давление у крана P(L, t), бар")
    ax1.set_title("Проверка периода колебаний 4L/c и демпфирования колпаком (λ = 0)")
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    ax2.plot(res_ves["t"][2:], E2[2:] / 1e3, "k-", lw=2, label="Полная энергия возмущений E_pipe + E_gas")
    ax2.plot(res_ves["t"][2:], Ep2[2:] / 1e3, "b--", lw=1.5, label="Энергия в трубе E_pipe")
    ax2.plot(res_ves["t"][2:], Eg2[2:] / 1e3, "r:", lw=1.8, label="Энергия сжатого газа в колпаке E_gas")
    ax2.set_xlabel("Время t, с")
    ax2.set_ylabel("Энергия возмущений, кДж")
    ax2.set_title("Обмен энергией между трубой и колпаком и сохранение полной энергии (λ = 0)")
    ax2.grid(True, alpha=0.3)
    ax2.legend()
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/02_period_and_energy.png", dpi=200)
    plt.close()


# =====================================================================
# 2. МЕТОДЫ 1-2 И ИССЛЕДОВАНИЕ СОСТАВНОЙ ТРУБЫ (РАЗНЫЕ МАТЕРИАЛЫ)
# =====================================================================
def run_schemes_and_composite_pipe():
    print("\n=== 2. СРАВНЕНИЕ СХЕМ И СОСТАВНАЯ ТРУБА ===")
    tau_fn = get_valve_spline()

    # 2А. Сравнение МОХ, Лакса-Фридрихса и Мак-Кормака при Cu = 1.0 и Cu = 0.5
    p_sh = get_base_params()
    p_sh["lam"] = 0.0
    p_sh["P0"] = 18.0e5
    p_sh["T_sim"] = 0.32
    p_sh["Nx"] = 150
    theta_sharp = make_linear_closure(0.03)

    moc_1 = solve_moc(p_sh, theta_sharp, tau_fn)
    lf_1 = solve_lax_friedrichs(p_sh, theta_sharp, tau_fn, Cu=1.0)
    mc_1 = solve_maccormack(p_sh, theta_sharp, tau_fn, Cu=1.0)

    lf_05 = solve_lax_friedrichs(p_sh, theta_sharp, tau_fn, Cu=0.5)
    mc_05 = solve_maccormack(p_sh, theta_sharp, tau_fn, Cu=0.5)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
    ax1.plot(moc_1["x"], moc_1["P"][-1] / 1e5, "k-", lw=2.2, label="МОХ (Cu = 1)")
    ax1.plot(lf_1["x"], lf_1["P"][-1] / 1e5, "r--", lw=1.6, label="Лакс–Фридрихс (Cu = 1)")
    ax1.plot(mc_1["x"], mc_1["P"][-1] / 1e5, "b:", lw=1.8, label="Мак-Кормак (Cu = 1)")
    ax1.set_title("Профиль давления при Cu = 1.0 (t = 0.32 с)")
    ax1.set_xlabel("Координата x, м")
    ax1.set_ylabel("Давление P(x), бар")
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    ax2.plot(moc_1["x"], moc_1["P"][-1] / 1e5, "k-", lw=2.2, label="Эталон МОХ (Cu = 1)")
    ax2.plot(lf_05["x"], lf_05["P"][-1] / 1e5, "r--", lw=1.8, label="Лакс–Фридрихс (Cu = 0.5: диффузия)")
    ax2.plot(mc_05["x"], mc_05["P"][-1] / 1e5, "b-", lw=1.4, label="Мак-Кормак (Cu = 0.5: осцилляции)")
    ax2.set_title("Профиль давления при Cu = 0.5 (t = 0.32 с)")
    ax2.set_xlabel("Координата x, м")
    ax2.grid(True, alpha=0.3)
    ax2.legend()
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/03_schemes_comparison.png", dpi=200)
    plt.close()

    # 2Б. Составная труба (Сталь + ПНД): линейная vs кубическая интерполяция и шаг сетки
    p_comp = get_base_params()
    p_comp["lam"] = 0.0
    p_comp["P0"] = 15.0e5
    p_comp["T_sim"] = 0.75
    segments = [
        {"L": 250.0, "D": 0.2, "e": 0.008, "E": 2.0e11, "lam": 0.0},  # Сталь
        {"L": 250.0, "D": 0.2, "e": 0.012, "E": 1.0e9,  "lam": 0.0},  # ПНД (Cu < 1)
    ]
    theta_pulse = make_linear_closure(0.08)

    r_lin_100 = solve_moc_composite(dict(p_comp, Nx=100), theta_pulse, tau_fn, segments=segments, interp="linear")
    r_cub_100 = solve_moc_composite(dict(p_comp, Nx=100), theta_pulse, tau_fn, segments=segments, interp="cubic")
    r_lin_400 = solve_moc_composite(dict(p_comp, Nx=400), theta_pulse, tau_fn, segments=segments, interp="linear")
    r_cub_400 = solve_moc_composite(dict(p_comp, Nx=400), theta_pulse, tau_fn, segments=segments, interp="cubic")

    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    ax.plot(r_lin_100["x"], r_lin_100["P"][-1] / 1e5, "r--", lw=1.8, label="Линейная интерп. (Nx = 100)")
    ax.plot(r_cub_100["x"], r_cub_100["P"][-1] / 1e5, "b-", lw=1.8, label="Кубическая интерп. (Nx = 100)")
    ax.plot(r_lin_400["x"], r_lin_400["P"][-1] / 1e5, "m-.", lw=1.5, label="Линейная интерп. (Nx = 400)")
    ax.plot(r_cub_400["x"], r_cub_400["P"][-1] / 1e5, "k:", lw=2.0, label="Кубическая интерп. (Nx = 400)")
    ax.axvline(250.0, color="darkgreen", ls="--", lw=1.4, label="Стык материалов (Сталь | ПНД)")
    ax.set_xlabel("Координата вдоль составной трубы x, м")
    ax.set_ylabel("Давление P(x), бар")
    ax.set_title("Составная труба: влияние степени интерполяции на характеристиках и шага сетки")
    ax.grid(True, alpha=0.3)
    ax.legend()
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/04_composite_pipe_interp.png", dpi=200)

    # Вывод количественных метрик для пункта 2А
    err_lf_1 = np.max(np.abs(lf_1["P"][-1] - moc_1["P"][-1]))
    err_mc_1 = np.max(np.abs(mc_1["P"][-1] - moc_1["P"][-1]))
    l2_lf_05 = np.linalg.norm(lf_05["P"][-1] - moc_1["P"][-1]) / np.sqrt(len(moc_1["x"]))
    l2_mc_05 = np.linalg.norm(mc_05["P"][-1] - moc_1["P"][-1]) / np.sqrt(len(moc_1["x"]))
    overshoot_mc = (np.max(mc_05["P"][-1]) - np.max(moc_1["P"][-1])) / 1e5

    print(f"Макс. расхождение с МОХ при Cu=1.0: ЛФ = {err_lf_1:.2e} Па, МК = {err_mc_1:.2e} Па")
    print(f"Ошибка L2 при Cu=0.5:               ЛФ = {l2_lf_05 / 1e5:.3f} бар, МК = {l2_mc_05 / 1e5:.3f} бар")
    print(f"Перерегулирование (осцилляции) МК при Cu=0.5: +{overshoot_mc:.2f} бар")

    # Вывод количественных метрик для пункта 2Б (относительно мелкой сетки Nx=400)
    P_ref_comp = r_cub_400["P"][-1][::4]
    l2_comp_lin = np.linalg.norm(r_lin_100["P"][-1] - P_ref_comp) / np.sqrt(len(P_ref_comp))
    l2_comp_cub = np.linalg.norm(r_cub_100["P"][-1] - P_ref_comp) / np.sqrt(len(P_ref_comp))
    print(f"Составная труба (Nx=100 vs Nx=400): L2 лин. = {l2_comp_lin / 1e5:.3f} бар, L2 куб. = {l2_comp_cub / 1e5:.3f} бар")

    plt.close()


# =====================================================================
# 3. ВИЗУАЛИЗАЦИЯ
# =====================================================================
def run_visualizations():
    print("\n=== 3. ВИЗУАЛИЗАЦИЯ ===")
    tau_fn = get_valve_spline()

    # 3А. Показания манометра у крана для стальной и пластиковой трубы
    p_steel = get_base_params()
    p_steel["T_sim"] = 5.0
    p_plastic = dict(p_steel, E=1.0e9, e=0.012)

    theta_1s = make_linear_closure(1.0)
    r_st = solve_moc(p_steel, theta_1s, tau_fn)
    r_pl = solve_moc(p_plastic, theta_1s, tau_fn)
    print(f"Сталь (c={r_st['c']:.0f} м/с):   P_max = {np.max(r_st['P'][:, -1]) / 1e5:.2f} бар")
    print(f"Пластик (c={r_pl['c']:.0f} м/с): P_max = {np.max(r_pl['P'][:, -1]) / 1e5:.2f} бар")

    plot_steel_vs_plastic(
        r_st["t"], r_st["P"][:, -1],
        r_pl["t"], r_pl["P"][:, -1],
        save_path=f"{OUT_DIR}/05_steel_vs_plastic.png",
    )

    # 3Б. Пиковое давление в зависимости от T_close / (2L/c)
    p_tc = get_base_params()
    p_tc["P0"] = 16.0e5
    p_tc["lam"] = 0.01
    c_st = wave_speed(p_tc["K"], p_tc["rho"], p_tc["D"], p_tc["E"], p_tc["e"])
    Tw = 2.0 * p_tc["L"] / c_st

    ratios = np.linspace(0.15, 4.5, 28)
    P_max_list = []
    for r in ratios:
        tc = r * Tw
        p_run = dict(p_tc, T_sim=tc + 2.5 * Tw)
        res = solve_moc(p_run, make_linear_closure(tc), tau_fn)
        P_max_list.append(np.max(res["P"][:, -1]))

    plot_peak_pressure_vs_tclose(
        ratios, P_max_list,
        p_tc["P0"], p_tc["rho"], c_st, p_tc["V0"],
        save_path=f"{OUT_DIR}/06_peak_pressure_vs_tclose.png",
    )

    # 3В. Диаграмма характеристик на плоскости (x, t)
    p_diag = get_base_params()
    p_diag["P0"] = 16.0e5
    p_diag["lam"] = 0.0
    p_diag["T_sim"] = 2.4
    p_diag["Nx"] = 120
    T_cl = 0.25
    res_d = solve_moc(p_diag, make_linear_closure(T_cl), tau_fn)

    plot_characteristics_diagram(
        res_d["x"], res_d["t"], res_d["P"], res_d["c"], T_close=T_cl,
        save_path=f"{OUT_DIR}/07_characteristics_xt.png",
    )

    # 3Г. Анимация волны давления, скорости, деформации стенок и колпака
    p_anim = get_base_params()
    p_anim["Vg0"] = 0.25
    p_anim["T_sim"] = 3.0
    p_anim["Nx"] = 100
    res_a = solve_moc(p_anim, make_linear_closure(0.6), tau_fn)

    gif_path = f"{OUT_DIR}/08_water_hammer_animation.gif"
    animate_water_hammer(
        res_a["x"], res_a["t"], res_a["P"], res_a["V"], res_a["Vg"],
        p_anim, save_path=gif_path,
    )
    print(f"Анимация сохранена: {gif_path}")


if __name__ == "__main__":
    run_verifications()
    run_schemes_and_composite_pipe()
    run_visualizations()
    print(f"\nГотово! Все 7 графиков и анимация сохранены в папку '{OUT_DIR}/'.")