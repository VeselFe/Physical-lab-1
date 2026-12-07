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
from model.optimization import optimize_closure_law

OUT_DIR = "results"
os.makedirs(OUT_DIR, exist_ok=True)


def get_base_params():
    """Базовый набор входных параметров (передаётся явно, без зашивания констант в код)."""
    return {
        "L": 500.0,          # Длина трубы, м
        "D": 0.2,            # Внутренний диаметр, м
        "e": 0.008,          # Толщина стенки, м
        "E": 2.0e11,         # Модуль Юнга стали, Па
        "K": 2.1e9,          # Модуль объёмной упругости воды, Па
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
    """Сплайн-интерполяция табличной характеристики шарового крана tau(theta)."""
    theta_tab = [0.0, 15.0, 30.0, 45.0, 60.0, 75.0, 90.0]
    tau_tab = [1.0, 0.92, 0.72, 0.45, 0.20, 0.05, 0.0]
    return NaturalCubicSpline(theta_tab, tau_tab)


def make_linear_closure(T_close, theta_max=90.0):
    t_nodes = np.linspace(0.0, max(T_close, 1e-6), 5)
    th_nodes = np.linspace(0.0, theta_max, 5)
    return MonotonePCHIP(t_nodes, th_nodes)


# =====================================================================
# 1. ОБЯЗАТЕЛЬНЫЕ ПРОВЕРКИ (ВЕРИФИКАЦИЯ С ДОПУСКАМИ)
# =====================================================================
def run_verifications():
    print("\n=== 1. ОБЯЗАТЕЛЬНЫЕ ПРОВЕРКИ ===")
    tau_fn = get_valve_spline()

    # 1А. Экспериментальный порядок сходимости в log-log масштабе (Метод 2: Лакс-Фридрихс и Мак-Кормак)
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

    # 1Б. Скачок Жуковского, период 4L/c и сохранение энергии возмущений при lambda = 0
    p_en = get_base_params()
    p_en["lam"] = 0.0
    p_en["P0"] = 18.0e5
    p_en["T_sim"] = 3.5
    p_en["Nx"] = 200
    theta_inst = make_linear_closure(1e-6)

    res_no_ves = solve_moc(p_en, theta_inst, tau_fn)
    dP_num = np.max(res_no_ves["P"][:, -1]) - p_en["P0"]
    dP_exact = p_en["rho"] * res_no_ves["c"] * p_en["V0"]

    E1, _, _ = compute_perturbation_energy(res_no_ves["x"], res_no_ves["P"], res_no_ves["V"], res_no_ves["Vg"], p_en)
    T_per = 4.0 * p_en["L"] / res_no_ves["c"]

    print(f"Ошибка скачка Жуковского:          {abs(dP_num - dP_exact):.3e} Па (допуск < 1e-10)")
    print(f"Теоретический период 4L/c:         {T_per:.4f} с")
    print(f"Макс. отн. дрейф энергии (lam=0):  {np.max(np.abs(E1[2:] - E1[2])) / E1[2]:.3e}")

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 6.5))
    ax1.plot(res_no_ves["t"], res_no_ves["P"][:, -1] / 1e5, "b-", lw=1.8, label="Давление у крана P(L, t)")
    for k in range(1, 3):
        ax1.axvline(k * T_per, color="red", ls="--", label="Период 4L/c" if k == 1 else "")
    ax1.set_ylabel("Давление P(L, t), бар")
    ax1.set_title("Проверка скачка Жуковского и периода колебаний 4L/c (λ = 0)")
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    ax2.plot(res_no_ves["t"][2:], E1[2:] / 1e3, "k-", lw=2, label="Полная энергия возмущений E_total")
    ax2.set_xlabel("Время t, с")
    ax2.set_ylabel("Энергия возмущений, кДж")
    ax2.set_title("Сохранение полной энергии возмущений при λ = 0")
    ax2.grid(True, alpha=0.3)
    ax2.legend()
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/02_period_and_energy.png", dpi=200)
    plt.close()


# =====================================================================
# 2. МЕТОДЫ (Пункт 2: Схемы УЧП) И ИССЛЕДОВАНИЕ (Часть 1: Составная труба)
# =====================================================================
def run_methods_and_composite_study():
    print("\n=== 2. СРАВНЕНИЕ СХЕМ (МЕТОД 2) И СОСТАВНАЯ ТРУБА (ИССЛЕДОВАНИЕ 1) ===")
    tau_fn = get_valve_spline()

    # Сравнение МОХ, Лакса–Фридрихса и Мак-Кормака при Cu = 1.0 и Cu = 0.5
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

    # Исследование 1: Составная труба (Сталь + ПНД), линейная vs кубическая интерполяция и шаг сетки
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
    plt.close()


# =====================================================================
# 3. МЕТОД 4 И ИССЛЕДОВАНИЕ (Части 2 и 3: Физика + Оптимизация)
# =====================================================================
def run_physical_and_opt_studies():
    print("\n=== 3. ФИЗИКА (ИССЛЕДОВАНИЕ 2) И ОПТИМИЗАЦИЯ (МЕТОД 4 + ИССЛЕДОВАНИЕ 3) ===")
    tau_fn = get_valve_spline()

    # Исследование 2А: Сталь против пластика (показания манометра у крана)
    p_steel = get_base_params()
    p_steel["T_sim"] = 5.0
    p_plastic = dict(p_steel, E=1.0e9, e=0.012)

    theta_1s = make_linear_closure(1.0)
    r_st = solve_moc(p_steel, theta_1s, tau_fn)
    r_pl = solve_moc(p_plastic, theta_1s, tau_fn)
    print(f"Сталь (c={r_st['c']:.0f} м/с):   P_max = {np.max(r_st['P'][:, -1])/1e5:.2f} бар")
    print(f"Пластик (c={r_pl['c']:.0f} м/с): P_max = {np.max(r_pl['P'][:, -1])/1e5:.2f} бар")

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(r_st["t"], r_st["P"][:, -1] / 1e5, "b-", lw=2,
            label=f"Стальная труба (c = {r_st['c']:.0f} м/с)")
    ax.plot(r_pl["t"], r_pl["P"][:, -1] / 1e5, "r--", lw=2,
            label=f"Пластиковая труба ПНД (c = {r_pl['c']:.0f} м/с)")
    ax.set_xlabel("Время t, с")
    ax.set_ylabel("Давление у крана P(L, t), бар")
    ax.set_title("Показания манометра у крана: стальная vs пластиковая труба (T_close = 1.0 с)")
    ax.grid(True, alpha=0.3)
    ax.legend()
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/05_steel_vs_plastic.png", dpi=200)
    plt.close()

    # Исследование 2Б: Пиковое давление в зависимости от T_close / (2L/c)
    p_tc = get_base_params()
    p_tc["P0"] = 16.0e5
    p_tc["lam"] = 0.01
    c_st = wave_speed(p_tc["K"], p_tc["rho"], p_tc["D"], p_tc["E"], p_tc["e"])
    Tw = 2.0 * p_tc["L"] / c_st

    ratios = np.linspace(0.15, 4.5, 28)
    dP_norm = []
    for r in ratios:
        tc = r * Tw
        p_run = dict(p_tc, T_sim=tc + 2.5 * Tw)
        res = solve_moc(p_run, make_linear_closure(tc), tau_fn)
        dP_norm.append((np.max(res["P"][:, -1]) - p_tc["P0"]) / (p_tc["rho"] * c_st * p_tc["V0"]))

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(ratios, dP_norm, "ko-", lw=2, ms=5, label="Численный расчёт (МОХ)")
    ax.axvline(1.0, color="red", ls="--", lw=1.6, label=r"Граница $T_{\mathrm{close}} = 2L/c$ (прямой / непрямой удар)")
    ax.axhline(1.0, color="gray", ls=":", lw=1.3, label=r"Предел Жуковского $\Delta P = \rho c V_0$")
    ax.set_xlabel(r"Безразмерное время закрытия $T_{\mathrm{close}} / (2L/c)$")
    ax.set_ylabel(r"Безразмерный скачок давления $(P_{\max} - P_0) / (\rho c V_0)$")
    ax.set_title("Зависимость пикового давления у крана от времени закрытия")
    ax.grid(True, alpha=0.3)
    ax.legend()
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/06_peak_pressure_vs_tclose.png", dpi=200)
    plt.close()

    # Метод 4 + Исследование 3: Оптимизация закона закрытия theta(t) (мультистарт + влияние трения)
    p_opt = get_base_params()
    p_opt["T_sim"] = 4.0
    T_cl = 2.0

    starts = {
        "Линейный старт": [0.0, 22.5, 45.0, 67.5, 90.0],
        "Быстро в начале": [0.0, 50.0, 70.0, 82.0, 90.0],
        "Медленно в начале": [0.0, 8.0, 20.0, 45.0, 90.0],
        "Ступенчатый старт": [0.0, 35.0, 35.0, 70.0, 90.0],
    }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))
    t_dense = np.linspace(0.0, T_cl, 200)

    for name, th0 in starts.items():
        opt_res = optimize_closure_law(p_opt, tau_fn, T_close=T_cl, theta_init=th0, n_cycles=4, tol=0.2, n_coarse=11)
        print(f"Мультистарт [{name:18s}]: узлы = {np.round(opt_res['theta_opt'], 1)}, P_max = {opt_res['P_max']/1e5:.2f} бар")
        ax1.plot(t_dense, [opt_res["theta_law"](ti) for ti in t_dense], lw=1.8,
                 label=f"{name} ({opt_res['P_max']/1e5:.2f} бар)")
        r_best = solve_moc(p_opt, opt_res["theta_law"], tau_fn)
        ax2.plot(r_best["t"], r_best["P"][:, -1] / 1e5, lw=1.6, label=name)

    p_opt_nolam = dict(p_opt, lam=0.0, P0=8.0e5)
    opt_nolam = optimize_closure_law(p_opt_nolam, tau_fn, T_close=T_cl, n_cycles=4, tol=0.2, n_coarse=11)
    ax1.plot(t_dense, [opt_nolam["theta_law"](ti) for ti in t_dense], "k--", lw=2.2,
             label=f"Оптимум без трения λ=0 ({opt_nolam['P_max']/1e5:.2f} бар)")

    ax1.set_xlabel("Время t, с")
    ax1.set_ylabel("Угол поворота крана θ(t), град")
    ax1.set_title("Оптимальные профили закрытия из разных стартов и при λ = 0")
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=8.5)

    ax2.set_xlabel("Время t, с")
    ax2.set_ylabel("Давление у крана P(L, t), бар")
    ax2.set_title("Осциллограммы давления для найденных оптимумов")
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=8.5)
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/07_optimization_multistart.png", dpi=200)
    plt.close()


# =====================================================================
# 4. ВИЗУАЛИЗАЦИЯ (Диаграмма характеристик (x, t) и анимация волны)
# =====================================================================
def run_visualizations():
    print("\n=== 4. ВИЗУАЛИЗАЦИЯ ===")
    tau_fn = get_valve_spline()

    # Диаграмма характеристик на плоскости (x, t) с отражениями от резервуара и крана
    p_diag = get_base_params()
    p_diag["P0"] = 16.0e5
    p_diag["lam"] = 0.0
    p_diag["T_sim"] = 2.4
    p_diag["Nx"] = 120
    T_cl = 0.25
    res_d = solve_moc(p_diag, make_linear_closure(T_cl), tau_fn)

    x, t, P, c = res_d["x"], res_d["t"], res_d["P"], res_d["c"]
    L, T_max = x[-1], t[-1]

    fig, ax = plt.subplots(figsize=(9, 6))
    X_m, T_m = np.meshgrid(x, t)
    pcm = ax.pcolormesh(X_m, T_m, P / 1e5, shading="auto", cmap="RdBu_r", alpha=0.8)
    plt.colorbar(pcm, ax=ax, label="Давление P(x, t), бар")

    for x0 in x[::15]:
        ax.plot([x0, L], [0.0, (L - x0) / c], color="gray", lw=0.5, alpha=0.45)
        ax.plot([x0, 0.0], [0.0, x0 / c], color="gray", lw=0.5, alpha=0.45)

    for t_start, col, lbl in [(0.0, "black", "Начало закрытия (t = 0)"),
                              (T_cl, "darkgreen", "Конец закрытия (t = T_close)")]:
        ct, cx, direction, first = t_start, L, -1, True
        while ct < T_max:
            nx = 0.0 if direction == -1 else L
            nt = ct + L / c
            ax.plot([cx, nx], [ct, nt], color=col, lw=2.2,
                    ls="-" if direction == -1 else "--", label=lbl if first else "")
            first = False
            cx, ct, direction = nx, nt, -direction

    ax.set_xlim(0, L)
    ax.set_ylim(0, T_max)
    ax.set_xlabel("Координата x, м (0 — резервуар, L — кран)")
    ax.set_ylabel("Время t, с")
    ax.set_title("Диаграмма характеристик на плоскости (x, t) и отражения волн")
    ax.legend(loc="upper right")
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/08_characteristics_xt.png", dpi=200)
    plt.close()

    # Анимация волны P и V с раздуванием стенок трубы и сжатием воздуха в колпаке
    p_anim = get_base_params()
    p_anim["Vg0"] = 0.25
    p_anim["T_sim"] = 3.0
    p_anim["Nx"] = 100
    res_a = solve_moc(p_anim, make_linear_closure(0.6), tau_fn)

    xa, ta, Pa, Va, Vga = res_a["x"], res_a["t"], res_a["P"], res_a["V"], res_a["Vg"]
    R0 = p_anim["D"] / 2.0
    dR_all = (p_anim["D"] ** 2 / (4.0 * p_anim["E"] * p_anim["e"])) * (Pa - p_anim["P0"])
    vis_scale = 0.45 * R0 / max(np.max(np.abs(dR_all)), 1e-12)

    fig, (ax_pipe, ax_P, ax_V) = plt.subplots(3, 1, figsize=(9.5, 7.5), gridspec_kw={"height_ratios": [1.3, 1, 1]})
    ax_pipe.set_xlim(0, L * 1.12)
    ax_pipe.set_ylim(-2.2 * R0, 2.8 * R0)
    ax_pipe.set_ylabel("Радиус / колпак, м")
    ax_pipe.set_title("Анимация гидроудара: раздувание стенок трубы и сжатие воздуха в колпаке")

    line_top, = ax_pipe.plot([], [], "k-", lw=2)
    line_bot, = ax_pipe.plot([], [], "k-", lw=2)
    fill_water = None

    vx0, vw, vy0, vh = L * 1.02, L * 0.06, R0, 1.6 * R0
    ax_pipe.add_patch(plt.Rectangle((vx0, vy0), vw, vh, fill=False, edgecolor="black", lw=2))
    rect_wat = plt.Rectangle((vx0, vy0), vw, vh * 0.5, color="steelblue", alpha=0.85, label="Вода")
    rect_air = plt.Rectangle((vx0, vy0 + vh * 0.5), vw, vh * 0.5, color="lightskyblue", alpha=0.6, label="Воздух")
    ax_pipe.add_patch(rect_wat)
    ax_pipe.add_patch(rect_air)
    ax_pipe.legend(loc="upper left", fontsize=8)

    ax_P.set_xlim(0, L)
    ax_P.set_ylim(np.min(Pa) * 0.9 / 1e5, np.max(Pa) * 1.08 / 1e5)
    ax_P.set_ylabel("Давление P, бар")
    ax_P.grid(True, alpha=0.3)
    line_P, = ax_P.plot([], [], "r-", lw=2)

    ax_V.set_xlim(0, L)
    v_lim = max(np.max(np.abs(Va)) * 1.15, 0.2)
    ax_V.set_ylim(-v_lim, v_lim)
    ax_V.set_xlabel("Координата вдоль трубы x, м")
    ax_V.set_ylabel("Скорость V, м/с")
    ax_V.grid(True, alpha=0.3)
    line_V, = ax_V.plot([], [], "b-", lw=2)

    time_txt = ax_pipe.text(0.25, 0.85, "", transform=ax_pipe.transAxes, fontsize=10)
    frames = range(0, len(ta), max(1, len(ta) // 140))

    def update(n):
        nonlocal fill_water
        dR = vis_scale * dR_all[n]
        y_top = R0 + dR
        y_bot = -y_top
        line_top.set_data(xa, y_top)
        line_bot.set_data(xa, y_bot)
        if fill_water is not None:
            fill_water.remove()
        fill_water = ax_pipe.fill_between(xa, y_bot, y_top, color="dodgerblue", alpha=0.35)

        air_frac = np.clip(Vga[n] / (1.25 * p_anim["Vg0"]), 0.05, 0.95)
        h_air = vh * air_frac
        h_wat = vh - h_air
        rect_wat.set_height(h_wat)
        rect_air.set_y(vy0 + h_wat)
        rect_air.set_height(h_air)

        line_P.set_data(xa, Pa[n] / 1e5)
        line_V.set_data(xa, Va[n])
        time_txt.set_text(f"t = {ta[n]:.3f} с | Vg = {Vga[n]:.3f} м³")
        return line_top, line_bot, line_P, line_V, rect_wat, rect_air, time_txt

    plt.tight_layout()
    anim = FuncAnimation(fig, update, frames=frames, interval=40, blit=False)
    gif_path = f"{OUT_DIR}/09_water_hammer_animation.gif"
    anim.save(gif_path, writer="pillow", fps=25)
    plt.close()
    print(f"Анимация сохранена: {gif_path}")


if __name__ == "__main__":
    run_verifications()
    run_methods_and_composite_study()
    run_physical_and_opt_studies()
    run_visualizations()
    print(f"\nГотово! Все 8 графиков и анимация сохранены в папку '{OUT_DIR}/'.")