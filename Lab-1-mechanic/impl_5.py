import numpy as np
import matplotlib.pyplot as plt

# --- 1. Параметры задачи ---
L = 500.0  # Длина трубы, м
D = 0.1  # Диаметр трубы, м
A = np.pi * D ** 2 / 4  # Площадь сечения
N = 100
dx = L / N
c = 1000.0  # Скорость звука, м/с
rho = 1000.0  # Плотность воды
dt = dx / c  # Курант = 1

P0 = 2 * 101325.0  # Абсолютное начальное давление (2 атмосферы)
P_out = 101325.0  # Атмосферное давление (за краном)
V0 = 1.0  # Начальная скорость
T_close = 0.02  # Время закрытия крана (быстрое)

# Начальные условия
V_init = np.ones(N + 1) * V0
P_init = np.ones(N + 1) * P0


def simulate_vessel(V_g0_volume, return_history=False):
    """Функция считает гидроудар с колпаком объема V_g0_volume"""
    V = V_init.copy()
    P = P_init.copy()

    V_g = V_g0_volume  # Текущий объем воздуха в колпаке
    Q_vessel = 0.0

    max_P = P0
    time = 0.0
    history_P = []

    # Считаем несколько шагов, чтобы увидеть пик
    for n in range(300):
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

        # Правая граница (Кран + Колпак)
        time += dt
        # Степень открытия крана tau (закрывается линейно от 1 до 0)
        tau = max(0.0, 1.0 - time / T_close)

        # Начинаем итерации Ньютона для поиска давления P_N
        P_N = P[N]  # Начальное приближение
        C_P = P[N - 1] + rho * c * V[N - 1]  # Инвариант слева

        for iter in range(20):
            # ЗАЩИТА: Если Ньютон перелетел в минус, возвращаем его в реальность
            if P_N < P_out:
                P_N = P_out + 1.0

            # Уравнение крана: V_valve = tau * V0 * sqrt(max(0, P - P_out) / (P0 - P_out))
            dP0 = P0 - P_out
            if P_N > P_out:
                V_valve = tau * V0 * np.sqrt((P_N - P_out) / dP0)
                dVvalve_dP = tau * V0 / (2 * np.sqrt(P_N - P_out) * np.sqrt(dP0))
            else:
                V_valve = 0.0
                dVvalve_dP = 0.0

            # Уравнение колпака (Адиабата)
            gamma = 1.4
            # Объем воздуха V_g(P) = V_g0 * (P0 / P_N)^(1/gamma)
            V_g_curr = V_g0_volume * (P0 / P_N) ** (1 / gamma)
            dVg_dP = - (1 / gamma) * V_g_curr / P_N

            # Баланс расходов: A * V_N = A * V_valve + Q_vessel
            # Q_vessel = - (V_g_curr - V_g)/dt (упрощенно)
            Q_vessel = - (V_g_curr - V_g) / dt

            # Функция невязки (чтобы приравнять скорости)
            # Скорость из характеристики: V_N = (C_P - P_N) / (rho*c)
            V_pipe = (C_P - P_N) / (rho * c)

            # Уравнение: V_pipe - V_valve - Q_vessel/A = 0
            F = V_pipe - V_valve - Q_vessel / A

            # Производная для Ньютона
            dF_dP = -1.0 / (rho * c) - dVvalve_dP - (1.0 / A) * (dVg_dP / dt)

            # Шаг Ньютона
            P_N_new = P_N - F / dF_dP

            # ЗАЩИТА: Не даем давлению упасть ниже атмосферного
            P_N_new = max(P_out + 1.0, P_N_new)

            if abs(P_N_new - P_N) < 1e-4:
                P_N = P_N_new
                break
            P_N = P_N_new

        # Обновляем правую границу
        P_new[N] = P_N
        V_new[N] = (C_P - P_N) / (rho * c)
        V_g = V_g0_volume * (P0 / P_N) ** (1 / gamma)

        P, V = P_new, V_new

        if P[N] > max_P:
            max_P = P[N]

        if return_history and n % 10 == 0:
            history_P.append(P.copy())

    if return_history:
        return max_P, history_P
    return max_P


# --- ЧАСТЬ 1: Проверка монотонности (Грубый перебор) ---
print("Проверка зависимости пикового давления от объема колпака...")
volumes = np.linspace(0, 0.1, 10)  # от 0 до 100 литров
peak_pressures = []

for Vg in volumes:
    P_peak = simulate_vessel(Vg)
    peak_pressures.append(P_peak / P0)  # Нормируем на начальное давление

plt.figure(figsize=(8, 5))
plt.plot(volumes * 1000, peak_pressures, 'bo-')
plt.axhline(y=1.5, color='r', linestyle='--', label='Ограничение 1.5 P0')
plt.xlabel('Объем колпака, литры')
plt.ylabel('Пиковое давление (P_peak / P0)')
plt.title('Проверка монотонности (перебор)')
plt.grid(True)
plt.legend()
plt.show()

# --- ЧАСТЬ 2: Метод деления пополам (Бисекция) ---
print("\nПоиск минимального объема методом деления пополам...")
V_left = 0.0  # При таком объеме давление точно > 1.5 P0
V_right = 0.1  # При таком объеме давление точно < 1.5 P0
tolerance = 0.001  # Точность (1 литр)

iter_count = 0
while (V_right - V_left) > tolerance:
    V_mid = (V_left + V_right) / 2
    P_mid = simulate_vessel(V_mid) / P0

    print(f"Итерация {iter_count}: V = {V_mid * 1000:.1f} л, P_peak = {P_mid:.3f} P0")

    if P_mid > 1.5:
        V_left = V_mid  # Давление слишком большое, нужно больше объема
    else:
        V_right = V_mid  # Давление в норме, можно попробовать меньше

    iter_count += 1

print(f"\nМинимальный объем колпака: {V_right * 1000:.1f} литров")