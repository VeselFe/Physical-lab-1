import numpy as np


def solve_tridiagonal(a, b, c, d):
    """Решение трёхдиагональной СЛАУ методом прогонки (алгоритм Томаса)."""
    n = len(d)
    if n == 0 or len(b) != n or len(a) != n-1 or len(c) != n-1:
        raise ValueError("Несогласованные размеры системы")
    if n == 1:
        if b[0] == 0:
            raise ValueError("Нулевой диагональный элемент")
        return np.array([d[0] / b[0]], dtype=float)
    cp = np.zeros(n - 1, dtype=float)
    dp = np.zeros(n, dtype=float)
    x = np.zeros(n, dtype=float)

    cp[0] = c[0] / b[0]
    dp[0] = d[0] / b[0]
    for i in range(1, n - 1):
        denom = b[i] - a[i - 1] * cp[i - 1]
        cp[i] = c[i] / denom
        dp[i] = (d[i] - a[i - 1] * dp[i - 1]) / denom

    dp[n - 1] = (d[n - 1] - a[n - 2] * dp[n - 2]) / (b[n - 1] - a[n - 2] * cp[n - 2])

    x[n - 1] = dp[n - 1]
    for i in range(n - 2, -1, -1):
        x[i] = dp[i] - cp[i] * x[i + 1]
    return x


class NaturalCubicSpline:
    """Естественный кубический сплайн для гладкой характеристики крана tau(theta)."""

    def __init__(self, x_nodes, y_nodes):
        x = np.asarray(x_nodes, dtype=float)
        y = np.asarray(y_nodes, dtype=float)
        if len(x) != len(y) or len(x) < 2 or np.any(np.diff(x) <= 0):
            raise ValueError("Узлы интерполяции должны строго возрастать.")
        self.x = x
        self.y = y
        n = len(x) - 1
        h = np.diff(x)

        # Вторые производные M_i (M_0 = M_n = 0)
        M = np.zeros(n + 1, dtype=float)
        if n > 1:
            a = h[1:-1]
            b = 2.0 * (h[:-1] + h[1:])
            c = h[1:-1]
            rhs = 6.0 * ((y[2:] - y[1:-1]) / h[1:] - (y[1:-1] - y[:-2]) / h[:-1])
            M[1:-1] = solve_tridiagonal(a, b, c, rhs)
        self.M = M
        self.h = h

    def __call__(self, x_val):
        xv = np.clip(float(x_val), self.x[0], self.x[-1])
        i = int(np.searchsorted(self.x, xv) - 1)
        i = max(0, min(i, len(self.h) - 1))

        hi = self.h[i]
        dx1 = self.x[i + 1] - xv
        dx2 = xv - self.x[i]

        val = (
            self.M[i] * (dx1**3) / (6.0 * hi)
            + self.M[i + 1] * (dx2**3) / (6.0 * hi)
            + (self.y[i] - self.M[i] * hi**2 / 6.0) * (dx1 / hi)
            + (self.y[i + 1] - self.M[i + 1] * hi**2 / 6.0) * (dx2 / hi)
        )
        return float(val)


class MonotonePCHIP:
    """Монотонная кусочно-кубическая интерполяция Эрмита (Фритш — Карлсон) для theta(t)."""

    def __init__(self, t_nodes, theta_nodes):
        t = np.asarray(t_nodes, dtype=float)
        y = np.asarray(theta_nodes, dtype=float)
        if len(t) != len(y) or len(t) < 2 or np.any(np.diff(t) <= 0):
            raise ValueError("Временные узлы должны строго возрастать.")
        self.t = t
        self.y = y
        n = len(t) - 1
        h = np.diff(t)
        delta = np.diff(y) / h

        d = np.zeros(n + 1, dtype=float)
        d[0] = delta[0]
        d[-1] = delta[-1]

        for k in range(1, n):
            if delta[k - 1] * delta[k] <= 0.0:
                d[k] = 0.0
            else:
                w1 = 2.0 * h[k] + h[k - 1]
                w2 = h[k] + 2.0 * h[k - 1]
                d[k] = (w1 + w2) / (w1 / delta[k - 1] + w2 / delta[k])

        # Ограничение производных для сохранения монотонности
        for k in range(n):
            if delta[k] == 0.0:
                d[k] = 0.0
                d[k + 1] = 0.0
            else:
                alpha = d[k] / delta[k]
                beta = d[k + 1] / delta[k]
                r = np.hypot(alpha, beta)
                if r > 3.0:
                    tau = 3.0 / r
                    d[k] = tau * alpha * delta[k]
                    d[k + 1] = tau * beta * delta[k]

        self.h = h
        self.d = d

    def __call__(self, t_val):
        if t_val <= self.t[0]:
            return float(self.y[0])
        if t_val >= self.t[-1]:
            return float(self.y[-1])

        i = int(np.searchsorted(self.t, t_val) - 1)
        i = max(0, min(i, len(self.h) - 1))

        hi = self.h[i]
        s = (t_val - self.t[i]) / hi
        s2 = s * s
        s3 = s2 * s

        h00 = 2.0 * s3 - 3.0 * s2 + 1.0
        h10 = s3 - 2.0 * s2 + s
        h01 = -2.0 * s3 + 3.0 * s2
        h11 = s3 - s2

        return float(
            h00 * self.y[i]
            + h10 * hi * self.d[i]
            + h01 * self.y[i + 1]
            + h11 * hi * self.d[i + 1]
        )