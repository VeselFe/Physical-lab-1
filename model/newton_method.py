import numpy as np


def solve_right_boundary_newton(
    CP,
    P_guess,
    tau,
    Vg_prev,
    Q_vessel_prev,
    dt,
    dP0,
    P_abs_0,
    c,
    params,
    tol_rel=1e-12,
    tol_abs=1e-6,
    max_iter=50,
):
    """
    Решает нелинейное граничное условие на правом конце (x = L) методом Ньютона.
    Поддерживает как чистый кран (Vg0 = 0), так и узел «кран + воздушный колпак».
    Возвращает: P_new, V_new, Vg_new, Q_vessel_new, n_iter, status.
    """
    rho = params["rho"]
    D = params["D"]
    V0 = params["V0"]
    P_out = params["P_out"]
    P_atm = params.get("P_atm", 101325.0)
    Vg0 = params.get("Vg0", 0.0)
    gamma = params.get("gamma", 1.4)

    A = 0.25 * np.pi * D**2
    Kv = (tau * V0) / np.sqrt(dP0) if tau > 0.0 else 0.0
    v_scale = max(abs(V0), 1.0)

    # Случай 1: воздушного колпака нет (Vg0 == 0)
    if Vg0 <= 0.0:
        if tau <= 0.0:
            return float(CP), 0.0, 0.0, 0.0, 0, "ok"

        if CP <= P_out:
            return float(CP), 0.0, 0.0, 0.0, 0, "air_ingestion"

        P = max(float(P_guess), P_out + 1.0)
        for it in range(1, max_iter + 1):
            dp = P - P_out
            sqrt_dp = np.sqrt(dp)
            f = (CP - P) / (rho * c) - Kv * sqrt_dp
            tol_p = tol_rel * abs(P) + tol_abs

            if abs(f) <= 1e-12 * v_scale:
                V_new = (CP - P) / (rho * c)
                return float(P), float(V_new), 0.0, 0.0, it, "ok"

            df = -1.0 / (rho * c) - Kv / (2.0 * sqrt_dp)
            step = f / df
            P_next = P - step

            while P_next <= P_out:
                step *= 0.5
                P_next = P - step

            if abs(P_next - P) <= tol_p:
                P = P_next
                V_new = (CP - P) / (rho * c)
                return float(P), float(V_new), 0.0, 0.0, it, "ok"
            P = P_next

        return float(P), float((CP - P) / (rho * c)), 0.0, 0.0, max_iter, "not_converged"

    # Случай 2: кран с воздушным колпаком (Vg0 > 0)
    q_scale = A * v_scale

    def eval_F_and_dF(P_val):
        P_abs = P_val + P_atm
        Vg_val = Vg0 * ((P_abs_0 / P_abs) ** (1.0 / gamma))
        F = (
            A * (CP - P_val) / (rho * c)
            + Q_vessel_prev
            + (2.0 / dt) * (Vg_val - Vg_prev)
        )
        dF = (
            -A / (rho * c)
            - (2.0 * Vg0 / (gamma * dt * P_abs_0))
            * ((P_abs_0 / P_abs) ** (1.0 + 1.0 / gamma))
        )
        if tau > 0.0 and P_val > P_out:
            sq = np.sqrt(P_val - P_out)
            F -= A * Kv * sq
            dF -= A * Kv / (2.0 * sq)
        return F, dF, Vg_val

    if tau > 0.0:
        F_at_out, _, _ = eval_F_and_dF(P_out)
        if F_at_out < 0.0:
            return (
                float(P_out),
                float((CP - P_out) / (rho * c)),
                float(Vg_prev),
                float(Q_vessel_prev),
                0,
                "air_ingestion",
            )

    P_min_allowed = P_out + 1e-9 if tau > 0.0 else (-P_atm + 100.0)
    P = max(float(P_guess), P_min_allowed + 1.0)

    for it in range(1, max_iter + 1):
        F, dF, _ = eval_F_and_dF(P)
        tol_p = tol_rel * abs(P) + tol_abs

        if abs(F) <= 1e-12 * q_scale:
            _, _, Vg_new = eval_F_and_dF(P)
            V_new = (CP - P) / (rho * c)
            Q_vessel_new = -Q_vessel_prev - (2.0 / dt) * (Vg_new - Vg_prev)
            return float(P), float(V_new), float(Vg_new), float(Q_vessel_new), it, "ok"

        step = F / dF
        P_next = P - step

        while P_next <= P_min_allowed:
            step *= 0.5
            P_next = P - step

        if abs(P_next - P) <= tol_p:
            P = P_next
            _, _, Vg_new = eval_F_and_dF(P)
            V_new = (CP - P) / (rho * c)
            Q_vessel_new = -Q_vessel_prev - (2.0 / dt) * (Vg_new - Vg_prev)
            return float(P), float(V_new), float(Vg_new), float(Q_vessel_new), it, "ok"
        P = P_next

    _, _, Vg_new = eval_F_and_dF(P)
    V_new = (CP - P) / (rho * c)
    Q_vessel_new = -Q_vessel_prev - (2.0 / dt) * (Vg_new - Vg_prev)
    return float(P), float(V_new), float(Vg_new), float(Q_vessel_new), max_iter, "not_converged"


def solve_valve_fixed_point(
    CP, P_guess, tau, dP0, c, params, relax=0.5, tol_rel=1e-12, tol_abs=1e-6, max_iter=200
):
    """
    Метод простой итерации (с релаксацией) для крана без колпака.
    Используется в методическом исследовании для сравнения с методом Ньютона.
    """
    rho = params["rho"]
    V0 = params["V0"]
    P_out = params["P_out"]

    if tau <= 0.0:
        return float(CP), 0.0, 0, "ok"
    if CP <= P_out:
        return float(CP), 0.0, 0, "air_ingestion"

    Kv = (tau * V0) / np.sqrt(dP0)
    P = max(float(P_guess), P_out + 1.0)

    for it in range(1, max_iter + 1):
        tol_p = tol_rel * abs(P) + tol_abs
        P_target = CP - rho * c * Kv * np.sqrt(max(0.0, P - P_out))
        P_next = (1.0 - relax) * P + relax * P_target
        if P_next <= P_out:
            return float(P_next), float((CP - P_next) / (rho * c)), it, "diverged_or_air"
        if abs(P_next - P) <= tol_p:
            return float(P_next), float((CP - P_next) / (rho * c)), it, "ok"
        P = P_next

    return float(P), float((CP - P) / (rho * c)), max_iter, "not_converged"