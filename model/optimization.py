import numpy as np
from interpolation import MonotonePCHIP
from solvers import solve_moc


def golden_section_search(func, a, b, tol=1e-3, n_coarse=21):
    """
    Одномерный поиск минимума на [a, b]:
    1) предварительный грубый перебор (для выделения интервала унимодальности),
    2) уточнение методом золотого сечения.
    """
    if b - a <= tol:
        mid = 0.5 * (a + b)
        return mid, func(mid), 1

    # 1. Предварительный грубый перебор
    grid = np.linspace(a, b, n_coarse)
    vals = np.array([func(x) for x in grid])
    evals = n_coarse
    idx_min = int(np.argmin(vals))

    left = grid[max(0, idx_min - 1)]
    right = grid[min(n_coarse - 1, idx_min + 1)]

    # 2. Метод золотого сечения на выделенном подинтервале [left, right]
    inv_phi = (np.sqrt(5.0) - 1.0) / 2.0  # ~0.61803398875
    c = right - inv_phi * (right - left)
    d = left + inv_phi * (right - left)
    fc = func(c)
    fd = func(d)
    evals += 2

    while (right - left) > tol:
        if fc < fd:
            right = d
            d = c
            fd = fc
            c = right - inv_phi * (right - left)
            fc = func(c)
        else:
            left = c
            c = d
            fc = fd
            d = left + inv_phi * (right - left)
            fd = func(d)
        evals += 1

    x_opt = 0.5 * (left + right)
    return float(x_opt), float(func(x_opt)), evals + 1


def optimize_closure_law(
    params,
    tau_func,
    T_close,
    theta_init=None,
    theta_max=90.0,
    n_cycles=6,
    tol=1e-2,
    n_coarse=17,
):
    """
    Оптимизация 5-узлового монотонного закона закрытия крана theta(t)
    (фиксированное время T_close, неотрицательные приращения угла)
    методом покоординатного спуска + золотым сечением.
    """
    t_nodes = np.linspace(0.0, float(T_close), 5)
    if theta_init is None:
        theta = np.linspace(0.0, float(theta_max), 5)
    else:
        theta = np.array(theta_init, dtype=float).copy()
        theta[0] = 0.0
        theta[-1] = float(theta_max)
        if np.any(np.diff(theta) < 0):
            raise ValueError("Начальный закон theta_init должен быть монотонным (неубывающим).")

    def objective(th_vec):
        law = MonotonePCHIP(t_nodes, th_vec)
        res = solve_moc(params, law, tau_func)
        # Если возникла кавитация или подсос воздуха — назначаем большой штраф
        if res["stopped_reason"] != "completed":
            return 1e12 + float(np.max(res["P"][:, -1]))
        return float(np.max(res["P"][:, -1]))

    best_P = objective(theta)
    history = [(theta.copy(), best_P)]
    total_evals = 1

    for _ in range(n_cycles):
        prev_theta = theta.copy()
        # Оптимизируем внутренние узлы k = 1, 2, 3 с сохранением монотонности theta[k-1] <= theta[k] <= theta[k+1]
        for k in (1, 2, 3):
            low = theta[k - 1]
            high = theta[k + 1]

            def obj_1d(val):
                th_try = theta.copy()
                th_try[k] = val
                return objective(th_try)

            opt_val, opt_P, ev = golden_section_search(obj_1d, low, high, tol=tol, n_coarse=n_coarse)
            total_evals += ev
            if opt_P <= best_P:
                theta[k] = opt_val
                best_P = opt_P

        history.append((theta.copy(), best_P))
        if np.max(np.abs(theta - prev_theta)) < tol:
            break

    return {
        "t_nodes": t_nodes,
        "theta_opt": theta,
        "theta_law": MonotonePCHIP(t_nodes, theta),
        "P_max": best_P,
        "history": history,
        "total_evals": total_evals,
    }


def find_min_air_vessel(
    params,
    theta_func,
    tau_func,
    P_limit_ratio=1.5,
    Vg_min=1e-4,
    Vg_max=2.0,
    n_scan=15,
    tol=1e-4,
):
    """
    Подбор минимального начального объёма воздушного колпака Vg0,
    обеспечивающего P_max <= P_limit_ratio * P0:
    1) предварительная проверка монотонности перебором,
    2) уточнение методом деления пополам (бисекции).
    """
    P_target = P_limit_ratio * float(params["P0"])

    def eval_peak(vg_val):
        p_test = dict(params)
        p_test["Vg0"] = float(vg_val)
        res = solve_moc(p_test, theta_func, tau_func)
        return float(np.max(res["P"][:, -1])), res["stopped_reason"]

    # 1. Предварительный перебор на сетке для проверки монотонности и локализации корня
    vg_grid = np.linspace(Vg_min, Vg_max, n_scan)
    scan_data = []
    for vg in vg_grid:
        p_pk, st = eval_peak(vg)
        scan_data.append((float(vg), p_pk, st))

    peaks = [row[1] for row in scan_data]
    is_monotone = all(peaks[i + 1] <= peaks[i] + 1.0 for i in range(len(peaks) - 1))

    # Ищем интервал [lo, hi], где P_max(lo) > P_target >= P_max(hi)
    lo, hi = None, None
    for i in range(len(scan_data) - 1):
        if scan_data[i][1] > P_target >= scan_data[i + 1][1]:
            lo = scan_data[i][0]
            hi = scan_data[i + 1][0]
            break

    if lo is None:
        if scan_data[0][1] <= P_target:
            return {
                "Vg0_opt": Vg_min,
                "P_max": scan_data[0][1],
                "is_monotone": is_monotone,
                "scan_data": scan_data,
                "bisection_history": [],
                "status": "already_satisfied_at_Vg_min",
            }
        raise RuntimeError(
            f"Даже при Vg0 = {Vg_max} м^3 пиковое давление {scan_data[-1][1]:.1f} Па > {P_target:.1f} Па. Увеличьте Vg_max."
        )

    # 2. Метод деления пополам
    bisect_hist = []
    while (hi - lo) > tol:
        mid = 0.5 * (lo + hi)
        p_mid, st_mid = eval_peak(mid)
        bisect_hist.append((mid, p_mid, st_mid))
        if p_mid > P_target:
            lo = mid
        else:
            hi = mid

    p_opt, _ = eval_peak(hi)
    return {
        "Vg0_opt": float(hi),
        "P_max": float(p_opt),
        "P_target": float(P_target),
        "is_monotone": is_monotone,
        "scan_data": scan_data,
        "bisection_history": bisect_hist,
        "status": "converged",
    }