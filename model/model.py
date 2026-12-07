import numpy as np


def wave_speed(K, rho, D, E, e):
    """Скорость распространения ударной волны в упругой трубе, м/с."""
    return float(np.sqrt((K / rho) / (1.0 + (K * D) / (E * e))))


def initialize_steady_state(x, params):
    """
    Вычисляет установившееся начальное распределение P(x, 0) и V(x, 0).
    Проверяет условие применимости Delta_P0 = P(L, 0) - P_out > 0.
    """
    P0 = params["P0"]
    P_out = params["P_out"]
    V0 = params["V0"]
    lam = params["lam"]
    D = params["D"]
    rho = params["rho"]

    V_init = np.full_like(x, float(V0), dtype=float)
    P_init = P0 - (lam * x / D) * (0.5 * rho * V0 * abs(V0))

    dP0 = float(P_init[-1] - P_out)
    if dP0 <= 0.0:
        raise ValueError(
            f"Нарушено условие существования стационарного потока: "
            f"P(L, 0) - P_out = {dP0:.2f} Па <= 0 (слишком большие потери на трение или малое P0)."
        )
    return P_init, V_init, dP0


def compute_perturbation_energy(x, P, V, Vg, params):
    """
    Вычисляет полную энергию возмущений (Дж) на каждом временном слое:
    E_total(t) = E_pipe(t) + E_gas(t).
    При lambda = 0 и закрытом кране строго сохраняется.
    """
    rho = params["rho"]
    D = params["D"]
    E = params["E"]
    e = params["e"]
    K = params["K"]
    P0 = params["P0"]
    P_atm = params.get("P_atm", 101325.0)
    Vg0 = params.get("Vg0", 0.0)
    gamma = params.get("gamma", 1.4)

    c = wave_speed(K, rho, D, E, e)
    A = 0.25 * np.pi * D**2

    # Плотность упругой + кинетической энергии в трубе
    e_dens = 0.5 * ((P - P0) ** 2) / (rho * c**2) + 0.5 * rho * (V**2)
    # Интегрирование по x методом трапеций
    E_pipe = A * np.trapezoid(e_dens, x, axis=1)

    E_gas = np.zeros_like(E_pipe)
    if Vg0 > 0.0 and Vg is not None:
        P_abs_0 = P[0, -1] + P_atm
        P_abs = P[:, -1] + P_atm
        E_gas = (P_abs * Vg - P_abs_0 * Vg0) / (gamma - 1.0) + P_abs_0 * (Vg - Vg0)

    return E_pipe + E_gas, E_pipe, E_gas