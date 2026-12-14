import numpy as np
import matplotlib.pyplot as plt

# --- 1. Параметры задачи ---
L = 500.0
N = 100
dx = L / N
c = 1000.0
rho = 1000.0
dt = dx / c
P0 = 1e5
P_out = 0.0
V0 = 1.0
T_close = 2.0 # Фиксированное время закрытия (сек)

# Начальные условия
V_init = np.ones(N + 1) * V0
P_init = np.ones(N + 1) * P0


# --- 2. Функция симуляции для заданного закона закрытия ---
def simulate_valve(tau_nodes):
    """
    tau_nodes - массив из 5 чисел от 1.0 до 0.0 (степень открытия крана).
    Интерполируем их линейно на время T_close.
    """
    V = V_init.copy()
    P = P_init.copy()
    max_P = P0
    time = 0.0

    # Временные точки для узлов (0, T/4, T/2, 3T/4, T)
    t_nodes = np.linspace(0, T_close, 5)

    for n in range(400):
        P_new, V_new = P.copy(), V.copy()

        # Внутренние узлы (МОС)
        for i in range(1, N):
            J_plus = P[i - 1] + rho * c * V[i - 1]
            J_minus = P[i + 1] - rho * c * V[i + 1]
            P_new[i] = (J_plus + J_minus) / 2
            V_new[i] = (J_plus - J_minus) / (2 * rho * c)

        # Левая граница
        P_new[0] = P0
        V_new[0] = (P0 - (P[1] - rho * c * V[1])) / (rho * c)

        # Правая граница (Кран)
        time += dt

        # Вычисляем текущую степень открытия крана (линейная интерполяция по 5 узлам)
        if time >= T_close:
            tau = 0.0
        else:
            # np.interp берет наши 5 узлов и интерполирует
            tau = np.interp(time, t_nodes, tau_nodes)

        # Ньютон для поиска давления на кране
        P_N = P[N]
        C_P = P[N - 1] + rho * c * V[N - 1]

        for iter in range(10):
            if P_N <= P_out + 0.1: P_N = P_out + 1.0

            V_valve = tau * V0 * np.sqrt(max(0, P_N - P_out) / (P0 - P_out))
            dVvalve_dP = tau * V0 / (2 * np.sqrt(max(1e-5, P_N - P_out)) * np.sqrt(P0 - P_out))

            V_pipe = (C_P - P_N) / (rho * c)

            F = V_pipe - V_valve
            dF_dP = -1.0 / (rho * c) - dVvalve_dP

            P_N_new = P_N - F / dF_dP
            P_N_new = max(P_out + 1.0, P_N_new)

            if abs(P_N_new - P_N) < 1e-3:
                P_N = P_N_new
                break
            P_N = P_N_new

        P_new[N] = P_N
        V_new[N] = (C_P - P_N) / (rho * c)

        P, V = P_new, V_new
        if P[N] > max_P: max_P = P[N]

    return max_P / P0  # Возвращаем нормированное пиковое давление


# --- 3. Метод Золотого Сечения ---
def golden_section_search(f, a, b, tol=1e-4):
    """Ищет минимум функции f на отрезке [a, b]"""
    phi = (1 + np.sqrt(5)) / 2  # Золотое сечение
    resphi = 2 - phi

    x1 = a + resphi * (b - a)
    x2 = b - resphi * (b - a)
    f1 = f(x1)
    f2 = f(x2)

    while abs(b - a) > tol:
        if f1 < f2:
            b = x2
            x2 = x1
            f2 = f1
            x1 = a + resphi * (b - a)
            f1 = f(x1)
        else:
            a = x1
            x1 = x2
            f1 = f2
            x2 = b - resphi * (b - a)
            f2 = f(x2)
    return (a + b) / 2


# --- 4. Покоординатный спуск ---
# Начальный закон: линейное закрытие (1, 0.75, 0.5, 0.25, 0)
tau_opt = np.array([1.0, 0.75, 0.5, 0.25, 0.0])

print("Начинаем покоординатную оптимизацию...")
print(f"Начальное давление: {simulate_valve(tau_opt):.3f} P0")

# Оптимизируем 2, 3 и 4-й узлы (1-й всегда 1.0, 5-й всегда 0.0)
for coord in [1, 2, 3]:
    def f_to_opt(val):
        # Создаем временный вектор
        temp_tau = tau_opt.copy()
        temp_tau[coord] = val
        # Проверяем монотонность (кран не может открываться)
        if not np.all(np.diff(temp_tau) <= 0):
            return 1e6  # Штрафуем, если закон немонотонный
        return simulate_valve(temp_tau)


    # Границы поиска для текущего узла (между соседними)
    left_bound = tau_opt[coord + 1]
    right_bound = tau_opt[coord - 1]

    # Ищем минимум
    best_val = golden_section_search(f_to_opt, left_bound, right_bound)
    tau_opt[coord] = best_val
    print(f"Оптимизирован узел {coord}: tau = {best_val:.3f}, P_max = {simulate_valve(tau_opt):.3f} P0")

print(f"\nИтоговый закон: {np.round(tau_opt, 3)}")
print(f"Итоговое давление: {simulate_valve(tau_opt):.3f} P0")

# --- 5. Строим графики ---
t_lin = np.linspace(0, T_close, 100)
tau_linear = np.interp(t_lin, np.linspace(0, T_close, 5), [1.0, 0.75, 0.5, 0.25, 0.0])
tau_optim = np.interp(t_lin, np.linspace(0, T_close, 5), tau_opt)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

# График 1: Законы закрытия
ax1.plot(t_lin, tau_linear, 'r--', label='Линейный закон')
ax1.plot(t_lin, tau_optim, 'b-', linewidth=2, label='Оптимизированный закон')
ax1.set_title('Закон закрытия крана')
ax1.set_xlabel('Время, с');
ax1.set_ylabel('Степень открытия, tau')
ax1.legend();
ax1.grid()


# График 2: Давление на кране (упрощенно, просто чтобы показать эффект)
# (Для этого мы быстро прогоним симуляцию и запишем историю)
def get_history(tau_array):
    V, P = V_init.copy(), P_init.copy()
    time, hist = 0.0, []
    for n in range(200):
        # Тот же самый алгоритм МОС, но с записью истории
        P_new, V_new = P.copy(), V.copy()
        for i in range(1, N):
            J_p = P[i - 1] + rho * c * V[i - 1];
            J_m = P[i + 1] - rho * c * V[i + 1]
            P_new[i] = (J_p + J_m) / 2;
            V_new[i] = (J_p - J_m) / (2 * rho * c)
        P_new[0] = P0;
        V_new[0] = (P0 - (P[1] - rho * c * V[1])) / (rho * c)

        time += dt
        tau = np.interp(time, np.linspace(0, T_close, 5), tau_array) if time < T_close else 0.0
        P_N, C_P = P[N], P[N - 1] + rho * c * V[N - 1]

        for _ in range(10):
            P_N = max(P_out + 1.0, P_N)
            V_valve = tau * V0 * np.sqrt((P_N - P_out) / (P0 - P_out))
            dV = tau * V0 / (2 * np.sqrt(P_N - P_out) * np.sqrt(P0 - P_out))
            F = (C_P - P_N) / (rho * c) - V_valve
            dF = -1.0 / (rho * c) - dV
            P_N = max(P_out + 1.0, P_N - F / dF)

        P_new[N] = P_N;
        V_new[N] = (C_P - P_N) / (rho * c)
        P, V = P_new, V_new
        hist.append(P[N] / P0)
    return hist


hist_lin = get_history([1.0, 0.75, 0.5, 0.25, 0.0])
hist_opt = get_history(tau_opt)

ax2.plot(np.array(hist_lin), 'r--', label='Линейный закон')
ax2.plot(np.array(hist_opt), 'b-', label='Оптимизированный закон')
ax2.set_title('Давление на кране во времени')
ax2.set_xlabel('Шаг по времени');
ax2.set_ylabel('P / P0')
ax2.legend();
ax2.grid()

plt.tight_layout()
plt.show()