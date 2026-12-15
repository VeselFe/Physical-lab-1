import numpy as np

ATM = 101325.0
MATERIALS = {"Сталь": (200e9, 40.), "ПНД": (1.e9, 15.), "Чугун": (100.e9, 40.)}


def parameters(material="Сталь", **changes):
    """СИ, все давления избыточные, кроме P_atm и P_vap."""
    young, sdr = MATERIALS[material]
    p = dict(L=500., D=0.1, E=young, K=2.2e9, rho=1000., lam=0.020,
             V0=0.6, P0=8.*ATM, P_out=0., P_atm=ATM, P_vap=2300.,
             Vg0=0., gamma=1.4, Nx=80, T_sim=6.)
    p.update(changes)
    p.setdefault('e',p['D']/sdr)
    return p


def validate(p):
    if not all(np.isfinite(p[k]) and p[k]>0 for k in
               ("D","L","K","rho","E","e","V0","T_sim","P0")):
        raise ValueError("Длина, диаметр, толщина, модули, плотность, скорость, время и давление должны быть положительными")
    if p["Nx"] < 4 or int(p["Nx"])!=p["Nx"] or p["lam"]<0 or p.get("Vg0",0)<0 or p.get("gamma",1.4)<=1:
        raise ValueError("Недопустимые параметры сетки, трения или колпака")
    if p["P_out"]+p.get("P_atm",ATM)<=p.get("P_vap",2300.):
        raise ValueError("Недопустимое давление на выходе")


def speed(p):
    return wave_speed(p["K"],p["rho"],p["D"],p["E"],p["e"])


def travel(p):
    """Двойной пробег волны 2L/c."""
    return 2*p["L"]/speed(p)


def horizon(p, close, max_litres=None):
    """Оценка окна наблюдения. Сходимость при удлинении проверяется отдельно."""
    vg = p.get("Vg0",0.) if max_litres is None else max_litres*0.001
    tg = 0.
    if vg>0:
        pend = initialize_steady_state(np.array([0.,p["L"]]),p)[0][-1]
        area = np.pi*p['D']**2/4
        tg = 2*np.pi*np.sqrt(p["rho"]*p["L"]*vg /
                      (area*p.get("gamma",1.4)*(pend+p.get("P_atm",ATM))))
    return close+max(4*travel(p),1.25*tg)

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
    При отсутствии трения и закрытом кране сохраняется в непрерывной модели.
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
        E_gas = (P_abs * Vg - P_abs_0 * Vg0) / (gamma - 1.0) + (P0 + P_atm) * (Vg - Vg0)

    return E_pipe + E_gas, E_pipe, E_gas
