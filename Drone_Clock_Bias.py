import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ============================
# SIMULATION SETUP
# ============================

c = 3e8
T = 0.1
steps = 200
time = np.arange(steps) * T

# Receiver positions (3 anchors)
r1 = np.array([0.0, 0.0, 0.0])
r2 = np.array([5.0, 0.0, 0.0])
r3 = np.array([0.0, 5.0, 0.0])

# True drone motion (exciting trajectory for observability)
p_true = np.zeros((steps, 3))
v_true = np.array([0.25, 0.12, 0.0])
p_true[0] = np.array([2.0, 2.0, 1.0])

for k in range(1, steps):
    p_true[k] = p_true[k-1] + v_true * T


# ============================
# EKF FOR CLOCK BIAS CONVERGENCE
# ============================

bias_ns = 20
b21_true =  bias_ns * 1e-9
b31_true = -bias_ns * 1e-9

# State: [x, y, z, vx, vy, vz, b21, b31]
x_hat = np.array([2.5, 2.5, 1.2, 0.2, 0.1, 0.0, 0.0, 0.0])
P = np.eye(8)

# Large initial uncertainty on biases
P[6,6] = (50e-9)**2
P[7,7] = (50e-9)**2

F = np.eye(8)
F[0,3] = T
F[1,4] = T
F[2,5] = T

R = np.eye(2) * (0.5e-9)**2

Q = np.diag([
    1e-4, 1e-4, 1e-4,
    5e-4, 5e-4, 5e-4,
    1e-16, 1e-16
])

b21_est_hist = []
b31_est_hist = []

for k in range(steps):
    p = p_true[k]

    d1 = np.linalg.norm(p - r1)
    d2 = np.linalg.norm(p - r2)
    d3 = np.linalg.norm(p - r3)

    z = np.array([
        (d2 - d1)/c + b21_true,
        (d3 - d1)/c + b31_true
    ]) + np.random.randn(2) * 0.5e-9

    # Prediction
    x_hat = F @ x_hat
    P = F @ P @ F.T + Q

    def h(x):
        p_est = x[:3]
        return np.array([
            (np.linalg.norm(p_est - r2) - np.linalg.norm(p_est - r1))/c + x[6],
            (np.linalg.norm(p_est - r3) - np.linalg.norm(p_est - r1))/c + x[7]
        ])

    def jacobian(x):
        p_est = x[:3]
        def d(p, r): return (p - r) / np.linalg.norm(p - r)
        H = np.zeros((2,8))
        H[0,0:3] = (d(p_est, r2) - d(p_est, r1)) / c
        H[1,0:3] = (d(p_est, r3) - d(p_est, r1)) / c
        H[0,6] = 1.0
        H[1,7] = 1.0
        return H

    y = z - h(x_hat)
    H = jacobian(x_hat)
    S = H @ P @ H.T + R
    K = P @ H.T @ np.linalg.inv(S)

    x_hat = x_hat + K @ y
    P = (np.eye(8) - K @ H) @ P

    b21_est_hist.append(x_hat[6])
    b31_est_hist.append(x_hat[7])


# ============================
# PLOT: CLOCK BIAS CONVERGENCE
# ============================

plt.figure(figsize=(3.2, 2.4))
plt.plot(time, np.array(b21_est_hist)*1e9, 'b', label=r"$\hat b_{21}$ (estimated)")
plt.plot(time, np.array(b31_est_hist)*1e9, 'r', label=r"$\hat b_{31}$ (estimated)")
plt.axhline( bias_ns, color='b', linestyle='--', label=r"$b_{21}$ (true)")
plt.axhline(-bias_ns, color='r', linestyle='--', label=r"$b_{31}$ (true)")
plt.xlabel("Time (s)", fontsize=7)
plt.ylabel("Clock bias (ns)", fontsize=7)
plt.legend(fontsize=6, frameon=False)
plt.grid(True, linewidth=0.3, alpha=0.6)
plt.tight_layout(pad=0.5)
plt.savefig("clock_bias_convergence.png", dpi=600, bbox_inches="tight")

print("Saved: clock_bias_convergence.png")
