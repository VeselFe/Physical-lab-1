import numpy as np
import matplotlib.pyplot as plt

# Параметры
L = 1000.0
N = 100
dx = L / N
c = 1000.0
rho = 1000.0
P0 = 1e5
V0 = 1.0


# Функция для начальных условий (внезапное закрытие крана)
def get_initial():
    x = np.linspace(0, L, N + 1)
    P = np.ones(N + 1) * P0
    V = np.ones(N + 1) * V0
    return x, P, V


# 1. Метод характеристик (MOC) с интерполяцией
def moc(Cu, steps):
    x, P, V = get_initial()
    dt = Cu * dx / c

    # Создаем сетку для интерполяции
    x_grid = np.linspace(0, L, N + 1)

    for _ in range(steps):
        P_new, V_new = P.copy(), V.copy()

        # Внутренние узлы
        for i in range(1, N):
            # Основание характеристики (сдвиг на Cu)
            x_left = x[i] - c * dt  # Точка слева
            x_right = x[i] + c * dt  # Точка справа

            # Вычисляем инварианты Римана во всех узлах
            J_plus_array = P + rho * c * V
            J_minus_array = P - rho * c * V

            # Интерполируем значения в точках основания характеристик
            J_plus = np.interp(x_left, x_grid, J_plus_array)
            J_minus = np.interp(x_right, x_grid, J_minus_array)

            P_new[i] = (J_plus + J_minus) / 2
            V_new[i] = (J_plus - J_minus) / (2 * rho * c)

        # Границы (левая - резервуар, правая - закрытый кран)
        P_new[0] = P0
        V_new[0] = (P0 - (P[1] - rho * c * V[1])) / (rho * c)

        V_new[N] = 0.0
        P_new[N] = (P[N - 1] + rho * c * V[N - 1])

        P, V = P_new, V_new
    return x, P


# 2. Схема Лакса-Фридрихса
def lax_friedrichs(Cu, steps):
    x, P, V = get_initial()
    dt = Cu * dx / c
    for _ in range(steps):
        P_new, V_new = P.copy(), V.copy()
        for i in range(1, N):
            P_new[i] = 0.5 * (P[i - 1] + P[i + 1]) - (Cu / 2) * rho * c * (V[i + 1] - V[i - 1])
            V_new[i] = 0.5 * (V[i - 1] + V[i + 1]) - (Cu / (2 * rho * c)) * (P[i + 1] - P[i - 1])

        P_new[0] = P0
        V_new[0] = (P0 - (P[1] - rho * c * V[1])) / (rho * c)
        V_new[N] = 0.0
        P_new[N] = (P[N - 1] + rho * c * V[N - 1])

        P, V = P_new, V_new
    return x, P


# 3. Схема Мак-Кормака
def mac_cormack(Cu, steps):
    x, P, V = get_initial()
    dt = Cu * dx / c
    for _ in range(steps):
        Pt, Vt = P.copy(), V.copy()  # Предиктор
        for i in range(0, N):
            Pt[i] = P[i] - Cu * rho * c * (V[i + 1] - V[i])
            Vt[i] = V[i] - (Cu / (rho * c)) * (P[i + 1] - P[i])

        P_new, V_new = P.copy(), V.copy()  # Корректор
        for i in range(1, N + 1):
            P_new[i] = 0.5 * (P[i] + Pt[i] - Cu * rho * c * (Vt[i] - Vt[i - 1]))
            V_new[i] = 0.5 * (V[i] + Vt[i] - (Cu / (rho * c)) * (Pt[i] - Pt[i - 1]))

        P_new[0] = P0
        V_new[0] = (P0 - (P[1] - rho * c * V[1])) / (rho * c)
        V_new[N] = 0.0
        P_new[N] = (P[N - 1] + rho * c * V[N - 1])

        P, V = P_new, V_new
    return x, P


# --- Строим графики ---
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

# График 1: Число Куранта = 1.0 (фронт должен быть идеальным)
steps = 20  # Чтобы волна не успела отразиться от левого края
x, P_moc_1 = moc(1.0, steps)
x, P_lf_1 = lax_friedrichs(1.0, steps)
x, P_mc_1 = mac_cormack(1.0, steps)

ax1.plot(x, P_moc_1 / 1e6, 'k-', linewidth=3, label='MOC')
ax1.plot(x, P_lf_1 / 1e6, 'r--', label='Lax-Friedrichs')
ax1.plot(x, P_mc_1 / 1e6, 'b:', label='MacCormack')
ax1.set_title('Число Куранта = 1.0 (Идеальный перенос)')
ax1.set_xlabel('x, м');
ax1.set_ylabel('P, МПа');
ax1.legend();
ax1.grid()

# График 2: Число Куранта = 0.5 (появляются ошибки)
x, P_moc_05 = moc(0.5, steps * 2)
x, P_lf_05 = lax_friedrichs(0.5, steps * 2)
x, P_mc_05 = mac_cormack(0.5, steps * 2)

ax2.plot(x, P_moc_05 / 1e6, 'k-', linewidth=3, label='MOC (с интерполяцией)')
ax2.plot(x, P_lf_05 / 1e6, 'r--', label='Lax-Friedrichs (размытие)')
ax2.plot(x, P_mc_05 / 1e6, 'b:', label='MacCormack (осцилляции)')
ax2.set_title('Число Куранта = 0.5 (Ошибки схем)')
ax2.set_xlabel('x, м');
ax2.set_ylabel('P, МПа');
ax2.legend();
ax2.grid()

plt.tight_layout()
plt.show()