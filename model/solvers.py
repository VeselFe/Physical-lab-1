import numpy as np
from .system import wave_speed, initialize_steady_state
from .newton_method import solve_right_boundary_newton, solve_valve_fixed_point

def solve_moc(params, theta_func, tau_func, boundary_method="newton", relax=0.5):
    """
    Основной солвер метода характеристик (МОХ) на сетке dx = c * dt (Cu = 1).

    Параметры:
        params: словарь физических и сеточных параметров
        theta_func: функция угла закрытия крана theta(t)
        tau_func: функция степени открытия крана tau(theta)
        boundary_method: 'newton' или 'fixed_point'
    """
    L = float(params["L"])
    D = float(params["D"])
    e = float(params["e"])
    E = float(params["E"])
    K = float(params["K"])
    rho = float(params["rho"])
    lam = float(params["lam"])
    P0 = float(params["P0"])
    P_out = float(params["P_out"])
    P_atm = float(params.get("P_atm", 101325.0))
    P_vap = float(params.get("P_vap", 2300.0))  # Давление насыщенного пара ~2.3 кПа
    Vg0 = float(params.get("Vg0", 0.0))
    T_sim = float(params["T_sim"])
    Nx = int(params["Nx"])

    # 1. Скорость волны и согласованная сетка dx = c * dt
    c = wave_speed(K, rho, D, E, e)
    dx = L / Nx
    dt = dx / c
    Nt = int(np.ceil(T_sim / dt)) + 1

    x = np.linspace(0.0, L, Nx + 1)
    t = np.arange(Nt, dtype=float) * dt

    P = np.zeros((Nt, Nx + 1), dtype=float)
    V = np.zeros((Nt, Nx + 1), dtype=float)
    Vg = np.zeros(Nt, dtype=float)
    Q_vessel = np.zeros(Nt, dtype=float)
    iters = np.zeros(Nt, dtype=int)

    # 2. Инициализация стационарного режима при t = 0
    P[0], V[0], dP0 = initialize_steady_state(x, params)
    Vg[0] = Vg0
    Q_vessel[0] = 0.0
    P_abs_0 = P[0, -1] + P_atm

    fric_coef = (rho * c * lam * dt) / (2.0 * D)
    stopped_reason = "completed"
    stop_step = Nt - 1

    # 3. Цикл по временным слоям
    for n in range(Nt - 1):
        t_next = t[n + 1]

        # Инварианты вдоль C+ (из i-1) и C- (из i+1)
        CP = P[n, :-1] + rho * c * V[n, :-1] - fric_coef * V[n, :-1] * np.abs(V[n, :-1])
        CM = P[n, 1:] - rho * c * V[n, 1:] + fric_coef * V[n, 1:] * np.abs(V[n, 1:])

        # Внутренние узлы (1 <= i <= Nx - 1)
        P[n + 1, 1:-1] = 0.5 * (CP[:-1] + CM[1:])
        V[n + 1, 1:-1] = (CP[:-1] - CM[1:]) / (2.0 * rho * c)

        # Левая граница (i = 0): напорный резервуар P = P0
        P[n + 1, 0] = P0
        V[n + 1, 0] = (P0 - CM[0]) / (rho * c)

        # Правая граница (i = Nx): кран и (опционально) воздушный колпак
        theta_next = theta_func(t_next)
        tau_next = float(np.clip(tau_func(theta_next), 0.0, 1.0))

        if boundary_method == "newton":
            p_end, v_end, vg_end, qv_end, n_it, status = solve_right_boundary_newton(
                CP=CP[-1],
                P_guess=P[n, -1],
                tau=tau_next,
                Vg_prev=Vg[n],
                Q_vessel_prev=Q_vessel[n],
                dt=dt,
                dP0=dP0,
                P_abs_0=P_abs_0,
                c=c,
                params=params,
            )
        elif boundary_method == "fixed_point":
            p_end, v_end, n_it, status = solve_valve_fixed_point(
                CP=CP[-1],
                P_guess=P[n, -1],
                tau=tau_next,
                dP0=dP0,
                c=c,
                params=params,
                relax=relax,
            )
            vg_end, qv_end = 0.0, 0.0
        else:
            raise ValueError(f"Неизвестный метод граничного решателя: {boundary_method}")

        P[n + 1, -1] = p_end
        V[n + 1, -1] = v_end
        Vg[n + 1] = vg_end
        Q_vessel[n + 1] = qv_end
        iters[n + 1] = n_it

        # Проверка границ применимости модели на новом слое
        if status != "ok":
            stopped_reason = f"stopped_right_boundary_{status}_at_t={t_next:.4f}s"
            stop_step = n + 1
            break

        if np.any(P[n + 1] + P_atm <= P_vap):
            stopped_reason = f"stopped_cavitation_at_t={t_next:.4f}s"
            stop_step = n + 1
            break

    # Обрезаем массивы, если расчёт остановился досрочно
    sl = slice(0, stop_step + 1)
    return {
        "x": x,
        "t": t[sl],
        "P": P[sl],
        "V": V[sl],
        "Vg": Vg[sl],
        "Q_vessel": Q_vessel[sl],
        "iters": iters[sl],
        "c": c,
        "dt": dt,
        "dx": dx,
        "stopped_reason": stopped_reason,
    }