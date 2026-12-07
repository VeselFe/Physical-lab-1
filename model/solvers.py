import numpy as np
from .system import wave_speed, initialize_steady_state
from .newton_method import solve_right_boundary_newton, solve_valve_fixed_point


def solve_moc(params, theta_func, tau_func, boundary_method="newton", relax=0.5):
    """
    Базовый солвер метода характеристик (МОХ) на сетке dx = c * dt (Cu = 1).
    """
    L = float(params["L"])
    D = float(params["D"])
    e = float(params["e"])
    E = float(params["E"])
    K = float(params["K"])
    rho = float(params["rho"])
    lam = float(params["lam"])
    P0 = float(params["P0"])
    P_atm = float(params.get("P_atm", 101325.0))
    P_vap = float(params.get("P_vap", 2300.0))
    Vg0 = float(params.get("Vg0", 0.0))
    T_sim = float(params["T_sim"])
    Nx = int(params["Nx"])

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

    P[0], V[0], dP0 = initialize_steady_state(x, params)
    Vg[0] = Vg0
    Q_vessel[0] = 0.0
    P_abs_0 = P[0, -1] + P_atm

    fric_coef = (rho * c * lam * dt) / (2.0 * D)
    stopped_reason = "completed"
    stop_step = Nt - 1

    for n in range(Nt - 1):
        t_next = t[n + 1]

        CP = P[n, :-1] + rho * c * V[n, :-1] - fric_coef * V[n, :-1] * np.abs(V[n, :-1])
        CM = P[n, 1:] - rho * c * V[n, 1:] + fric_coef * V[n, 1:] * np.abs(V[n, 1:])

        P[n + 1, 1:-1] = 0.5 * (CP[:-1] + CM[1:])
        V[n + 1, 1:-1] = (CP[:-1] - CM[1:]) / (2.0 * rho * c)

        P[n + 1, 0] = P0
        V[n + 1, 0] = (P0 - CM[0]) / (rho * c)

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

        if status != "ok":
            stopped_reason = f"stopped_right_boundary_{status}_at_t={t_next:.4f}s"
            stop_step = n + 1
            break

        if np.any(P[n + 1] + P_atm <= P_vap):
            stopped_reason = f"stopped_cavitation_at_t={t_next:.4f}s"
            stop_step = n + 1
            break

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


def _interp_segment(arr, xi, method="linear"):
    """
    Интерполяция сеточной функции arr в точках с безразмерной локальной координатой xi in [0, M].
    Поддерживает 'linear' (1-й порядок) и 'cubic' (4-точечный полином Лагранжа, 3-й порядок).
    """
    M = len(arr) - 1
    xi_c = np.clip(xi, 0.0, float(M))

    if method == "linear" or M < 3:
        i0 = np.minimum(np.floor(xi_c).astype(int), M - 1)
        alpha = xi_c - i0
        return (1.0 - alpha) * arr[i0] + alpha * arr[i0 + 1]

    if method == "cubic":
        i0 = np.clip(np.floor(xi_c).astype(int) - 1, 0, M - 3)
        s = xi_c - i0  # s in [0, 3]
        L0 = -((s - 1.0) * (s - 2.0) * (s - 3.0)) / 6.0
        L1 = (s * (s - 2.0) * (s - 3.0)) / 2.0
        L2 = -(s * (s - 1.0) * (s - 3.0)) / 2.0
        L3 = (s * (s - 1.0) * (s - 2.0)) / 6.0
        return L0 * arr[i0] + L1 * arr[i0 + 1] + L2 * arr[i0 + 2] + L3 * arr[i0 + 3]

    raise ValueError(f"Неизвестный метод интерполяции: {method}")


def solve_moc_composite(params, theta_func, tau_func, segments=None, interp="linear", Cu_max=1.0):
    """
    МОХ для составной трубы из разных материалов (или однородной трубы при Cu < 1)
    с линейной или кубической интерполяцией в основаниях характеристик и условием стыка.

    segments: список словарей участков, например:
        [{"L": 250.0, "D": 0.2, "e": 0.008, "E": 2.0e11, "lam": 0.02},
         {"L": 250.0, "D": 0.2, "e": 0.012, "E": 1.0e9,  "lam": 0.02}]
    Если segments=None, используется один участок из params.
    """
    K = float(params["K"])
    rho = float(params["rho"])
    P0 = float(params["P0"])
    P_out = float(params["P_out"])
    P_atm = float(params.get("P_atm", 101325.0))
    P_vap = float(params.get("P_vap", 2300.0))
    V0 = float(params["V0"])
    Vg0 = float(params.get("Vg0", 0.0))
    T_sim = float(params["T_sim"])
    Nx_total = int(params["Nx"])

    if segments is None:
        segments = [{
            "L": float(params["L"]),
            "D": float(params["D"]),
            "e": float(params["e"]),
            "E": float(params["E"]),
            "lam": float(params["lam"]),
        }]

    L_tot = sum(seg["L"] for seg in segments)
    seg_info = []
    idx_cursor = 0
    x_parts = []

    for k, seg in enumerate(segments):
        Lk = float(seg["L"])
        Dk = float(seg["D"])
        ek = float(seg["e"])
        Ek = float(seg["E"])
        lamk = float(seg.get("lam", params["lam"]))
        ck = wave_speed(K, rho, Dk, Ek, ek)
        Ak = 0.25 * np.pi * Dk**2

        if len(segments) == 1:
            nx_k = Nx_total
        else:
            nx_k = max(4, int(round(Nx_total * Lk / L_tot)))
        dx_k = Lk / nx_k

        x_seg = np.linspace(0.0, Lk, nx_k + 1) + (x_parts[-1][-1] if x_parts else 0.0)
        x_parts.append(x_seg if k == 0 else x_seg[1:])

        seg_info.append({
            "L": Lk, "D": Dk, "e": ek, "E": Ek, "lam": lamk,
            "c": ck, "A": Ak, "nx": nx_k, "dx": dx_k,
            "i_start": idx_cursor, "i_end": idx_cursor + nx_k,
        })
        idx_cursor += nx_k

    x = np.concatenate(x_parts)
    Nx = len(x) - 1

    # Единый шаг по времени выбирается по минимальному отношению dx_k / c_k
    dt = Cu_max * min(s["dx"] / s["c"] for s in seg_info)
    Nt = int(np.ceil(T_sim / dt)) + 1
    t = np.arange(Nt, dtype=float) * dt

    P = np.zeros((Nt, Nx + 1), dtype=float)
    V = np.zeros((Nt, Nx + 1), dtype=float)
    Vg = np.zeros(Nt, dtype=float)
    Q_vessel = np.zeros(Nt, dtype=float)
    iters = np.zeros(Nt, dtype=int)

    # Начальное стационарное состояние с учётом возможного изменения диаметра/трения
    A0 = seg_info[0]["A"]
    p_curr = P0
    for s in seg_info:
        i0, i1 = s["i_start"], s["i_end"]
        vk = V0 * (A0 / s["A"])
        x_loc = x[i0:i1 + 1] - x[i0]
        P[0, i0:i1 + 1] = p_curr - (s["lam"] * x_loc / s["D"]) * (0.5 * rho * vk * abs(vk))
        V[0, i0:i1 + 1] = vk
        p_curr = P[0, i1]

    dP0 = float(P[0, -1] - P_out)
    if dP0 <= 0.0:
        raise ValueError(f"Нарушено условие стационарного потока: P(L,0) - P_out = {dP0:.2f} <= 0")

    Vg[0] = Vg0
    P_abs_0 = P[0, -1] + P_atm
    stopped_reason = "completed"
    stop_step = Nt - 1

    # Правые параметры трубы для граничного решателя крана/колпака
    right_params = dict(params)
    right_params["D"] = seg_info[-1]["D"]
    right_params["V0"] = V[0, -1]
    c_right = seg_info[-1]["c"]

    for n in range(Nt - 1):
        t_next = t[n + 1]

        # 1. Внутренние узлы каждого участка (без стыков)
        for s in seg_info:
            i0, i1 = s["i_start"], s["i_end"]
            ck, dxk, Dk, lamk = s["c"], s["dx"], s["D"], s["lam"]
            Cu_k = ck * dt / dxk
            fric = (rho * ck * lamk * dt) / (2.0 * Dk)

            P_seg = P[n, i0:i1 + 1]
            V_seg = V[n, i0:i1 + 1]

            # Для внутренних узлов участка j = 1 ... nx-1
            j_int = np.arange(1, s["nx"], dtype=float)
            PA = _interp_segment(P_seg, j_int - Cu_k, method=interp)
            VA = _interp_segment(V_seg, j_int - Cu_k, method=interp)
            PB = _interp_segment(P_seg, j_int + Cu_k, method=interp)
            VB = _interp_segment(V_seg, j_int + Cu_k, method=interp)

            CP = PA + rho * ck * VA - fric * VA * np.abs(VA)
            CM = PB - rho * ck * VB + fric * VB * np.abs(VB)

            P[n + 1, i0 + 1:i1] = 0.5 * (CP + CM)
            V[n + 1, i0 + 1:i1] = (CP - CM) / (2.0 * rho * ck)

        # 2. Стыки между соседними участками (непрерывность давления и расхода)
        for k in range(len(seg_info) - 1):
            sL = seg_info[k]
            sR = seg_info[k + 1]
            j_node = sL["i_end"]

            # Характеристика C+ слева (из конца участка sL)
            Cu_L = sL["c"] * dt / sL["dx"]
            P_segL = P[n, sL["i_start"]:sL["i_end"] + 1]
            V_segL = V[n, sL["i_start"]:sL["i_end"] + 1]
            PA = _interp_segment(P_segL, np.array([sL["nx"] - Cu_L]), method=interp)[0]
            VA = _interp_segment(V_segL, np.array([sL["nx"] - Cu_L]), method=interp)[0]
            fricL = (rho * sL["c"] * sL["lam"] * dt) / (2.0 * sL["D"])
            CP_L = PA + rho * sL["c"] * VA - fricL * VA * abs(VA)

            # Характеристика C- справа (из начала участка sR)
            Cu_R = sR["c"] * dt / sR["dx"]
            P_segR = P[n, sR["i_start"]:sR["i_end"] + 1]
            V_segR = V[n, sR["i_start"]:sR["i_end"] + 1]
            PB = _interp_segment(P_segR, np.array([Cu_R]), method=interp)[0]
            VB = _interp_segment(V_segR, np.array([Cu_R]), method=interp)[0]
            fricR = (rho * sR["c"] * sR["lam"] * dt) / (2.0 * sR["D"])
            CM_R = PB - rho * sR["c"] * VB + fricR * VB * abs(VB)

            YL = sL["A"] / sL["c"]
            YR = sR["A"] / sR["c"]
            P_junc = (YL * CP_L + YR * CM_R) / (YL + YR)
            P[n + 1, j_node] = P_junc
            V[n + 1, j_node] = (P_junc - CM_R) / (rho * sR["c"])

        # 3. Левая граница (x = 0, резервуар)
        s0 = seg_info[0]
        Cu_0 = s0["c"] * dt / s0["dx"]
        P_seg0 = P[n, s0["i_start"]:s0["i_end"] + 1]
        V_seg0 = V[n, s0["i_start"]:s0["i_end"] + 1]
        PB0 = _interp_segment(P_seg0, np.array([Cu_0]), method=interp)[0]
        VB0 = _interp_segment(V_seg0, np.array([Cu_0]), method=interp)[0]
        fric0 = (rho * s0["c"] * s0["lam"] * dt) / (2.0 * s0["D"])
        CM0 = PB0 - rho * s0["c"] * VB0 + fric0 * VB0 * abs(VB0)

        P[n + 1, 0] = P0
        V[n + 1, 0] = (P0 - CM0) / (rho * s0["c"])

        # 4. Правая граница (x = L, кран + колпак)
        sN = seg_info[-1]
        Cu_N = sN["c"] * dt / sN["dx"]
        P_segN = P[n, sN["i_start"]:sN["i_end"] + 1]
        V_segN = V[n, sN["i_start"]:sN["i_end"] + 1]
        PAN = _interp_segment(P_segN, np.array([sN["nx"] - Cu_N]), method=interp)[0]
        VAN = _interp_segment(V_segN, np.array([sN["nx"] - Cu_N]), method=interp)[0]
        fricN = (rho * sN["c"] * sN["lam"] * dt) / (2.0 * sN["D"])
        CPN = PAN + rho * sN["c"] * VAN - fricN * VAN * abs(VAN)

        tau_next = float(np.clip(tau_func(theta_func(t_next)), 0.0, 1.0))
        p_end, v_end, vg_end, qv_end, n_it, status = solve_right_boundary_newton(
            CP=CPN,
            P_guess=P[n, -1],
            tau=tau_next,
            Vg_prev=Vg[n],
            Q_vessel_prev=Q_vessel[n],
            dt=dt,
            dP0=dP0,
            P_abs_0=P_abs_0,
            c=c_right,
            params=right_params,
        )

        P[n + 1, -1] = p_end
        V[n + 1, -1] = v_end
        Vg[n + 1] = vg_end
        Q_vessel[n + 1] = qv_end
        iters[n + 1] = n_it

        if status != "ok":
            stopped_reason = f"stopped_right_boundary_{status}_at_t={t_next:.4f}s"
            stop_step = n + 1
            break
        if np.any(P[n + 1] + P_atm <= P_vap):
            stopped_reason = f"stopped_cavitation_at_t={t_next:.4f}s"
            stop_step = n + 1
            break

    sl = slice(0, stop_step + 1)
    return {
        "x": x,
        "t": t[sl],
        "P": P[sl],
        "V": V[sl],
        "Vg": Vg[sl],
        "Q_vessel": Q_vessel[sl],
        "iters": iters[sl],
        "c": [s["c"] for s in seg_info],
        "dt": dt,
        "stopped_reason": stopped_reason,
    }


def _apply_characteristic_boundaries(P_prev, V_prev, P_new, V_new, t_next, dt, Cu, c, dP0, P_abs_0, Vg_prev, Qv_prev, params, theta_func, tau_func):
    """Общие характеристические граничные условия на x=0 и x=L для схем Лакса-Фридрихса и Мак-Кормака."""
    rho = float(params["rho"])
    D = float(params["D"])
    lam = float(params["lam"])
    P0 = float(params["P0"])

    fric = (rho * c * lam * dt) / (2.0 * D)

    # Левая граница (i = 0): характеристика C- из x_B = Cu * dx
    PB = (1.0 - Cu) * P_prev[0] + Cu * P_prev[1]
    VB = (1.0 - Cu) * V_prev[0] + Cu * V_prev[1]
    CM0 = PB - rho * c * VB + fric * VB * abs(VB)
    P_new[0] = P0
    V_new[0] = (P0 - CM0) / (rho * c)

    # Правая граница (i = N): характеристика C+ из x_A = (N - Cu) * dx
    PA = (1.0 - Cu) * P_prev[-1] + Cu * P_prev[-2]
    VA = (1.0 - Cu) * V_prev[-1] + Cu * V_prev[-2]
    CPN = PA + rho * c * VA - fric * VA * abs(VA)

    tau_next = float(np.clip(tau_func(theta_func(t_next)), 0.0, 1.0))
    return solve_right_boundary_newton(
        CP=CPN,
        P_guess=P_prev[-1],
        tau=tau_next,
        Vg_prev=Vg_prev,
        Q_vessel_prev=Qv_prev,
        dt=dt,
        dP0=dP0,
        P_abs_0=P_abs_0,
        c=c,
        params=params,
    )


def solve_lax_friedrichs(params, theta_func, tau_func, Cu=1.0):
    """
    Схема Лакса — Фридрихса (1-й порядок точности) с характеристическими ГУ.
    """
    if not (0.0 < Cu <= 1.0):
        raise ValueError("Число Куранта должно быть в пределах (0, 1].")

    L = float(params["L"])
    D = float(params["D"])
    e = float(params["e"])
    E = float(params["E"])
    K = float(params["K"])
    rho = float(params["rho"])
    lam = float(params["lam"])
    P_atm = float(params.get("P_atm", 101325.0))
    P_vap = float(params.get("P_vap", 2300.0))
    Vg0 = float(params.get("Vg0", 0.0))
    T_sim = float(params["T_sim"])
    Nx = int(params["Nx"])

    c = wave_speed(K, rho, D, E, e)
    dx = L / Nx
    dt = Cu * dx / c
    Nt = int(np.ceil(T_sim / dt)) + 1

    x = np.linspace(0.0, L, Nx + 1)
    t = np.arange(Nt, dtype=float) * dt

    P = np.zeros((Nt, Nx + 1), dtype=float)
    V = np.zeros((Nt, Nx + 1), dtype=float)
    Vg = np.zeros(Nt, dtype=float)
    Q_vessel = np.zeros(Nt, dtype=float)
    iters = np.zeros(Nt, dtype=int)

    P[0], V[0], dP0 = initialize_steady_state(x, params)
    Vg[0] = Vg0
    P_abs_0 = P[0, -1] + P_atm
    stopped_reason = "completed"
    stop_step = Nt - 1

    for n in range(Nt - 1):
        t_next = t[n + 1]
        Pn, Vn = P[n], V[n]

        # Внутренние узлы по схеме Лакса — Фридрихса
        P[n + 1, 1:-1] = 0.5 * (Pn[:-2] + Pn[2:]) - 0.5 * Cu * rho * c * (Vn[2:] - Vn[:-2])
        V[n + 1, 1:-1] = (
            0.5 * (Vn[:-2] + Vn[2:])
            - (0.5 * Cu / (rho * c)) * (Pn[2:] - Pn[:-2])
            - dt * (lam / (2.0 * D)) * Vn[1:-1] * np.abs(Vn[1:-1])
        )

        p_end, v_end, vg_end, qv_end, n_it, status = _apply_characteristic_boundaries(
            Pn, Vn, P[n + 1], V[n + 1], t_next, dt, Cu, c, dP0, P_abs_0,
            Vg[n], Q_vessel[n], params, theta_func, tau_func
        )
        P[n + 1, -1] = p_end
        V[n + 1, -1] = v_end
        Vg[n + 1] = vg_end
        Q_vessel[n + 1] = qv_end
        iters[n + 1] = n_it

        if status != "ok":
            stopped_reason = f"stopped_right_boundary_{status}_at_t={t_next:.4f}s"
            stop_step = n + 1
            break
        if np.any(P[n + 1] + P_atm <= P_vap):
            stopped_reason = f"stopped_cavitation_at_t={t_next:.4f}s"
            stop_step = n + 1
            break

    sl = slice(0, stop_step + 1)
    return {
        "x": x, "t": t[sl], "P": P[sl], "V": V[sl], "Vg": Vg[sl],
        "Q_vessel": Q_vessel[sl], "iters": iters[sl], "c": c, "dt": dt, "dx": dx,
        "stopped_reason": stopped_reason,
    }


def solve_maccormack(params, theta_func, tau_func, Cu=1.0):
    """
    Схема Мак-Кормака (2-й порядок точности, предиктор — корректор) с характеристическими ГУ.
    """
    if not (0.0 < Cu <= 1.0):
        raise ValueError("Число Куранта должно быть в пределах (0, 1].")

    L = float(params["L"])
    D = float(params["D"])
    e = float(params["e"])
    E = float(params["E"])
    K = float(params["K"])
    rho = float(params["rho"])
    lam = float(params["lam"])
    P_atm = float(params.get("P_atm", 101325.0))
    P_vap = float(params.get("P_vap", 2300.0))
    Vg0 = float(params.get("Vg0", 0.0))
    T_sim = float(params["T_sim"])
    Nx = int(params["Nx"])

    c = wave_speed(K, rho, D, E, e)
    dx = L / Nx
    dt = Cu * dx / c
    Nt = int(np.ceil(T_sim / dt)) + 1

    x = np.linspace(0.0, L, Nx + 1)
    t = np.arange(Nt, dtype=float) * dt

    P = np.zeros((Nt, Nx + 1), dtype=float)
    V = np.zeros((Nt, Nx + 1), dtype=float)
    Vg = np.zeros(Nt, dtype=float)
    Q_vessel = np.zeros(Nt, dtype=float)
    iters = np.zeros(Nt, dtype=int)

    P[0], V[0], dP0 = initialize_steady_state(x, params)
    Vg[0] = Vg0
    P_abs_0 = P[0, -1] + P_atm
    stopped_reason = "completed"
    stop_step = Nt - 1

    P_pred = np.zeros(Nx + 1, dtype=float)
    V_pred = np.zeros(Nx + 1, dtype=float)

    for n in range(Nt - 1):
        t_next = t[n + 1]
        Pn, Vn = P[n], V[n]

        # Предиктор (разность вперёд, i = 0 ... Nx - 1)
        P_pred[:-1] = Pn[:-1] - Cu * rho * c * (Vn[1:] - Vn[:-1])
        V_pred[:-1] = (
            Vn[:-1]
            - (Cu / (rho * c)) * (Pn[1:] - Pn[:-1])
            - dt * (lam / (2.0 * D)) * Vn[:-1] * np.abs(Vn[:-1])
        )
        P_pred[-1] = Pn[-1]
        V_pred[-1] = Vn[-1]

        # Корректор (разность назад, i = 1 ... Nx - 1)
        P[n + 1, 1:-1] = 0.5 * (
            Pn[1:-1] + P_pred[1:-1] - Cu * rho * c * (V_pred[1:-1] - V_pred[:-2])
        )
        V[n + 1, 1:-1] = 0.5 * (
            Vn[1:-1]
            + V_pred[1:-1]
            - (Cu / (rho * c)) * (P_pred[1:-1] - P_pred[:-2])
            - dt * (lam / (2.0 * D)) * V_pred[1:-1] * np.abs(V_pred[1:-1])
        )

        p_end, v_end, vg_end, qv_end, n_it, status = _apply_characteristic_boundaries(
            Pn, Vn, P[n + 1], V[n + 1], t_next, dt, Cu, c, dP0, P_abs_0,
            Vg[n], Q_vessel[n], params, theta_func, tau_func
        )
        P[n + 1, -1] = p_end
        V[n + 1, -1] = v_end
        Vg[n + 1] = vg_end
        Q_vessel[n + 1] = qv_end
        iters[n + 1] = n_it

        if status != "ok":
            stopped_reason = f"stopped_right_boundary_{status}_at_t={t_next:.4f}s"
            stop_step = n + 1
            break
        if np.any(P[n + 1] + P_atm <= P_vap):
            stopped_reason = f"stopped_cavitation_at_t={t_next:.4f}s"
            stop_step = n + 1
            break

    sl = slice(0, stop_step + 1)
    return {
        "x": x, "t": t[sl], "P": P[sl], "V": V[sl], "Vg": Vg[sl],
        "Q_vessel": Q_vessel[sl], "iters": iters[sl], "c": c, "dt": dt, "dx": dx,
        "stopped_reason": stopped_reason,
    }