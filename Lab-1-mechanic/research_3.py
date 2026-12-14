import numpy as np
import matplotlib.pyplot as plt

# --- Уравнение для крана: f(P) = (C_P - P)/(rho*c) - Kv*sqrt(P - P_out) = 0 ---
# Зададим жесткие условия (кран почти закрыт)
rho = 1000.0
c = 1000.0
P_out = 1e5
P_guess = 1.2e6 # Начальное приближение давления
C_P = 1.5e6     # Константа из характеристик
Kv = 0.01       # Коэффициент крана

# Точное решение для проверки (решим квадратное уравнение)
# (C_P - P)^2 / (rho*c)^2 = Kv^2 * (P - P_out)
a = 1.0
b = -(2*C_P + (rho*c*Kv)**2)
c_eq = C_P**2 + (rho*c*Kv)**2 * P_out
P_exact = (-b + np.sqrt(b**2 - 4*a*c_eq)) / (2*a)

# Функция и её производная
def F(P):
    if P <= P_out: return 1e6 # Штраф
    return (C_P - P)/(rho*c) - Kv*np.sqrt(P - P_out)

def F_prime(P):
    if P <= P_out: return -1e6
    return -1.0/(rho*c) - Kv/(2*np.sqrt(P - P_out))

# --- 1. Метод Ньютона ---
P_newton = P_guess
errors_newton = [abs(F(P_newton))]
print("--- Метод Ньютона ---")
for i in range(10):
    P_next = P_newton - F(P_newton) / F_prime(P_newton)
    P_newton = max(P_out + 1.0, P_next) # Защита
    error = abs(F(P_newton))
    errors_newton.append(error)
    print(f"Итерация {i+1}: P = {P_newton:.4f}, Ошибка = {error:.2e}")
    if error < 1e-8: break

# --- 2. Метод простой итерации ---
# Выразим P из уравнения: P = C_P - rho*c*Kv*sqrt(P - P_out)
P_iter = P_guess
errors_iter = [abs(F(P_iter))]
print("\n--- Метод простой итерации ---")
for i in range(10):
    P_next = C_P - rho*c*Kv*np.sqrt(max(0, P_iter - P_out))
    P_iter = max(P_out + 1.0, P_next)
    error = abs(F(P_iter))
    errors_iter.append(error)
    print(f"Итерация {i+1}: P = {P_iter:.4f}, Ошибка = {error:.2e}")
    if error < 1e-8: break

# --- 3. Строим график сходимости ---
plt.figure(figsize=(8, 5))
plt.semilogy(range(len(errors_newton)), errors_newton, 'bo-', linewidth=2, label='Метод Ньютона')
plt.semilogy(range(len(errors_iter)), errors_iter, 'rs--', linewidth=2, label='Простая итерация')
plt.title('Сходимость методов для граничного условия крана')
plt.xlabel('Номер итерации')
plt.ylabel('Невязка |F(P)| (лог. масштаб)')
plt.grid(True, which="both", ls="--")
plt.legend()
plt.show()