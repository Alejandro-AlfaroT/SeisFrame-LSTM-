import numpy as np
import matplotlib.pyplot as plt

w = 100.0   # kip
k = 168.0   # kip/in
g = 386.4   # in/s²

a0 = 0.8161545   # 1/s
a1 = 0.00266809  # s

M = np.diag([w, w, w / 2]) / g

K = (k / 9) * np.array([
    [16, -7,  0],
    [-7, 10, -3],
    [ 0, -3,  3],
])

C = a0 * M + a1 * K  # kip·s/in

np.set_printoptions(precision=4, suppress=True)
print(C)

a0 = 0.8161545
a1 = 0.00266809

omega_modes = np.array([12.01, 25.47, 38.90])

def zeta(omega):
    return a0 / (2 * omega) + a1 * omega / 2

# Part (b)
print(f"Mode 3 damping: {zeta(omega_modes[2]):.2%}")

# Part (c)
omega = np.linspace(5, 50, 400)
plt.plot(omega, 100 * zeta(omega), label="Rayleigh curve")
plt.scatter(omega_modes, 100 * zeta(omega_modes), label="Natural modes")
plt.xlabel("Natural frequency (rad/s)")
plt.ylabel("Damping ratio (%)")
plt.legend()
plt.grid(alpha=1)
plt.show()