import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

def animate_water_hammer(x, t, P, V, Vg, params, save_path=None):
    """
    1. Анимация волны P(x,t) и V(x,t) с раздуванием стенок трубы и сжатием воздуха в колпаке.
    P, V: массивы размера (Nt, Nx)
    Vg: массив объема газа в колпаке размера (Nt,) (если колпака нет, передайте None)
    """
    D = params["D"]
    E = params["E"]
    e = params["e"]
    P0 = params["P0"]
    Vg0 = params.get("Vg0", 0.0)
    R0 = D / 2.0
    has_vessel = (Vg is not None) and (Vg0 > 0)

    # Коэффициент визуального усиления деформации стенки (чтобы раздувание было видно глазом)
    dR_all = (D**2 / (4.0 * E * e)) * (P - P0)
    max_dR = np.max(np.abs(dR_all))
    vis_scale = (0.35 * R0 / max_dR) if max_dR > 0 else 0.0

    fig, axes = plt.subplots(3, 1, figsize=(10, 8), gridspec_kw={"height_ratios": [1.3, 1, 1]})
    ax_pipe, ax_P, ax_V = axes

    # --- Верхняя панель: геометрия трубы и воздушный колпак ---
    ax_pipe.set_xlim(0, x[-1] * (1.12 if has_vessel else 1.02))
    ax_pipe.set_ylim(-2.2 * R0, 2.8 * R0)
    ax_pipe.set_ylabel("Радиус / колпак, м")
    ax_pipe.set_title("Деформация стенок трубы и сжатие воздуха в колпаке")

    line_top, = ax_pipe.plot([], [], "k-", lw=2)
    line_bot, = ax_pipe.plot([], [], "k-", lw=2)
    fill_water = None

    # Колпак у правого конца трубы (x = L)
    vessel_x0 = x[-1] * 1.02
    vessel_w = x[-1] * 0.06
    vessel_y0 = R0
    vessel_h = 1.6 * R0
    rect_air = None
    rect_wat = None
    if has_vessel:
        ax_pipe.add_patch(plt.Rectangle((vessel_x0, vessel_y0), vessel_w, vessel_h,
                                        fill=False, edgecolor="black", lw=2))
        rect_air = plt.Rectangle((vessel_x0, vessel_y0 + vessel_h * 0.5), vessel_w, vessel_h * 0.5,
                                 color="lightskyblue", alpha=0.6, label="Воздух")
        rect_wat = plt.Rectangle((vessel_x0, vessel_y0), vessel_w, vessel_h * 0.5,
                                 color="steelblue", alpha=0.8, label="Вода")
        ax_pipe.add_patch(rect_wat)
        ax_pipe.add_patch(rect_air)
        ax_pipe.legend(loc="upper right", fontsize=9)

    # --- Средняя панель: давление P(x, t) ---
    ax_P.set_xlim(0, x[-1])
    p_min, p_max = np.min(P) / 1e5, np.max(P) / 1e5
    p_pad = max(0.05 * (p_max - p_min), 0.1)
    ax_P.set_ylim(p_min - p_pad, p_max + p_pad)
    ax_P.set_ylabel("Давление P, бар")
    ax_P.grid(True, alpha=0.3)
    line_P, = ax_P.plot([], [], "r-", lw=2)

    # --- Нижняя панель: скорость V(x, t) ---
    ax_V.set_xlim(0, x[-1])
    v_lim = max(np.max(np.abs(V)) * 1.15, 0.1)
    ax_V.set_ylim(-v_lim, v_lim)
    ax_V.set_xlabel("Координата вдоль трубы x, м")
    ax_V.set_ylabel("Скорость V, м/с")
    ax_V.grid(True, alpha=0.3)
    line_V, = ax_V.plot([], [], "b-", lw=2)

    time_text = ax_pipe.text(0.02, 0.85, "", transform=ax_pipe.transAxes, fontsize=11)

    step = max(1, len(t) // 200)  # ~200 кадров анимации
    frames = range(0, len(t), step)

    def update(n):
        nonlocal fill_water
        dR = vis_scale * dR_all[n]
        y_top = R0 + dR
        y_bot = -y_top

        line_top.set_data(x, y_top)
        line_bot.set_data(x, y_bot)
        if fill_water is not None:
            fill_water.remove()
        fill_water = ax_pipe.fill_between(x, y_bot, y_top, color="dodgerblue", alpha=0.35)

        artists = [line_top, line_bot, line_P, line_V, time_text]
        if has_vessel:
            air_frac = np.clip(Vg[n] / (1.2 * Vg0), 0.05, 0.95)
            h_air = vessel_h * air_frac
            h_wat = vessel_h - h_air
            rect_wat.set_height(h_wat)
            rect_air.set_y(vessel_y0 + h_wat)
            rect_air.set_height(h_air)
            artists.extend([rect_wat, rect_air])

        line_P.set_data(x, P[n] / 1e5)
        line_V.set_data(x, V[n])
        time_text.set_text(f"t = {t[n]:.3f} с")
        return artists

    plt.tight_layout()
    anim = FuncAnimation(fig, update, frames=frames, interval=40, blit=False)
    if save_path:
        anim.save(save_path, writer="pillow", fps=25)
        plt.close(fig)
    else:
        plt.show()
    return anim


def plot_characteristics_diagram(x, t, P, c, T_close, stride=15, save_path=None):
    """
    2. Диаграмма характеристик на плоскости (x, t) с отражениями от резервуара и крана.
    """
    L = x[-1]
    T_max = t[-1]
    fig, ax = plt.subplots(figsize=(9, 6))

    # Фоновое поле давления на плоскости (x, t)
    X_mesh, T_mesh = np.meshgrid(x, t)
    pcm = ax.pcolormesh(X_mesh, T_mesh, P / 1e5, shading="auto", cmap="RdBu_r", alpha=0.75)
    plt.colorbar(pcm, ax=ax, label="Давление P, бар")

    # Фоновая сетка характеристик C+ и C-
    for x0 in x[::stride]:
        # C+: dx/dt = +c
        t_line = np.array([0.0, (L - x0) / c])
        ax.plot([x0, L], t_line, color="gray", lw=0.6, alpha=0.5)
        # C-: dx/dt = -c
        t_line_m = np.array([0.0, x0 / c])
        ax.plot([x0, 0.0], t_line_m, color="gray", lw=0.6, alpha=0.5)

    # Выделяем траекторию главного фронта волны, стартующего от крана (x=L) при t=0 и t=T_close
    for t_start, color, lbl in [(0.0, "black", "Фронт начала закрытия (t=0)"),
                                (T_close, "darkgreen", "Фронт конца закрытия (t=T_close)")]:
        curr_t = t_start
        curr_x = L
        direction = -1  # Сначала волна идет от крана (x=L) к резервуару (x=0)
        first = True
        while curr_t < T_max:
            next_x = 0.0 if direction == -1 else L
            dt_leg = L / c
            next_t = curr_t + dt_leg
            ax.plot([curr_x, next_x], [curr_t, next_t], color=color, lw=2.2,
                    ls="-" if direction == -1 else "--",
                    label=lbl if first else "")
            first = False
            curr_x, curr_t = next_x, next_t
            direction *= -1  # Отражение от границы

    ax.set_ylim(0, T_max)
    ax.set_xlim(0, L)
    ax.set_xlabel("Координата x, м (0 — резервуар, L — кран)")
    ax.set_ylabel("Время t, с")
    ax.set_title("Диаграмма характеристик на плоскости (x, t) и отражения волн")
    ax.legend(loc="upper right")
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=200)
        plt.close(fig)
    else:
        plt.show()


def plot_steel_vs_plastic(t_steel, P_valve_steel, t_plastic, P_valve_plastic, save_path=None):
    """
    3. Показания манометра у крана P(L, t) для стальной и пластиковой трубы.
    """
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(t_steel, P_valve_steel / 1e5, "b-", lw=2, label="Стальная труба (высокая c)")
    ax.plot(t_plastic, P_valve_plastic / 1e5, "r--", lw=2, label="Пластиковая труба ПНД (низкая c)")
    ax.set_xlabel("Время t, с")
    ax.set_ylabel("Давление у крана P(L, t), бар")
    ax.set_title("Показания манометра у крана: сталь vs пластик")
    ax.grid(True, alpha=0.3)
    ax.legend()
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=200)
        plt.close(fig)
    else:
        plt.show()


def plot_peak_pressure_vs_tclose(ratio_list, P_max_list, P0, rho, c, V0, save_path=None):
    """
    4. Пиковое давление в зависимости от безразмерного времени закрытия T_close / (2L/c).
    """
    ratios = np.array(ratio_list)
    dP_norm = (np.array(P_max_list) - P0) / (rho * c * V0)

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(ratios, dP_norm, "ko-", lw=2, markersize=5, label="Численный расчёт (МОХ)")
    ax.axvline(1.0, color="red", ls="--", lw=1.5, label="Граница T_close = 2L/c (прямой / непрямой удар)")
    ax.axhline(1.0, color="gray", ls=":", lw=1.2, label="Предел Жуковского ΔP = ρcV₀")

    ax.set_xlabel(r"Безразмерное время закрытия $T_{\mathrm{close}} / (2L/c)$")
    ax.set_ylabel(r"Безразмерный скачок давления $(P_{\max} - P_0) / (\rho c V_0)$")
    ax.set_title("Зависимость пикового давления у крана от времени закрытия")
    ax.grid(True, alpha=0.3)
    ax.legend()
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=200)
        plt.close(fig)
    else:
        plt.show()