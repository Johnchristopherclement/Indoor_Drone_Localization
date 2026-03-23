import numpy as np
import matplotlib.pyplot as plt
import matplotlib.pyplot as plt

import matplotlib.pyplot as plt

# Hard reset any style that might be active
plt.style.use("default")
# Force very small fonts globally (journal-ready)
plt.rcParams.update({
    "font.size": 6,
    "axes.labelsize": 7,
    "axes.titlesize": 7,
    "xtick.labelsize": 6,
    "ytick.labelsize": 6,
    "legend.fontsize": 6
})


# ============================
# SIMULATION SETUP
# ============================

c = 3e8
T = 0.1
steps = 200

r1 = np.array([0.0, 0.0, 0.0])
r2 = np.array([5.0, 0.0, 0.0])
r3 = np.array([0.0, 5.0, 0.0])

p_true = np.zeros((steps, 3))
v_true = np.array([0.02, 0.015, 0.0])
p_true[0] = np.array([2.0, 2.0, 1.0])

for k in range(1, steps):
    p_true[k] = p_true[k-1] + v_true * T

def run_ekf(clock_bias_ns, use_bias_estimation=True):
    b21_true = clock_bias_ns * 1e-9
    b31_true = -clock_bias_ns * 1e-9

    x_hat = np.array([2.5, 2.5, 1.2, 0, 0, 0, 0, 0])
    P = np.eye(8) * 10

    F = np.eye(8)
    F[0,3] = T
    F[1,4] = T
    F[2,5] = T

    Q = np.diag([1e-4,1e-4,1e-4, 1e-3,1e-3,1e-3, 1e-12,1e-12])
    R = np.eye(2) * (5e-9)**2

    errors = []

    for k in range(steps):
        p = p_true[k]
        d1 = np.linalg.norm(p - r1)
        d2 = np.linalg.norm(p - r2)
        d3 = np.linalg.norm(p - r3)

        z = np.array([
            (d2 - d1)/c + b21_true,
            (d3 - d1)/c + b31_true
        ]) + np.random.randn(2) * 5e-9

        x_hat = F @ x_hat
        P = F @ P @ F.T + Q

        def h(x):
            p_est = x[:3]
            b21, b31 = (x[6], x[7]) if use_bias_estimation else (0.0, 0.0)
            return np.array([
                (np.linalg.norm(p_est - r2) - np.linalg.norm(p_est - r1))/c + b21,
                (np.linalg.norm(p_est - r3) - np.linalg.norm(p_est - r1))/c + b31
            ])

        def jacobian(x):
            p_est = x[:3]
            def d(p, r): return (p - r) / np.linalg.norm(p - r)
            H = np.zeros((2,8))
            H[0,0:3] = (d(p_est, r2) - d(p_est, r1)) / c
            H[1,0:3] = (d(p_est, r3) - d(p_est, r1)) / c
            if use_bias_estimation:
                H[0,6] = 1.0
                H[1,7] = 1.0
            return H

        y = z - h(x_hat)
        H = jacobian(x_hat)
        S = H @ P @ H.T + R
        K = P @ H.T @ np.linalg.inv(S)
        x_hat = x_hat + K @ y
        P = (np.eye(8) - K @ H) @ P

        errors.append(np.linalg.norm(x_hat[:3] - p))

    return np.sqrt(np.mean(np.array(errors)**2))


bias_vals_ns = [0, 5, 10, 20, 50]
rmse_no_comp = []
rmse_with_comp = []

for b in bias_vals_ns:
    rmse_no_comp.append(run_ekf(b, use_bias_estimation=False))
    rmse_with_comp.append(run_ekf(b, use_bias_estimation=True))

plt.figure(figsize=(3.0, 2.2))  # slightly smaller physical size

plt.plot(bias_vals_ns, rmse_no_comp, 'o-', markersize=1.8, linewidth=0.8,
         label="Without bias compensation")
plt.plot(bias_vals_ns, rmse_with_comp, 's-', markersize=1.8, linewidth=0.8,
         label="With EKF bias estimation")

plt.xlabel("Receiver clock bias (ns)")
plt.ylabel("Localization RMSE (m)")

plt.xticks(bias_vals_ns)
plt.grid(True, which='both', linewidth=0.25, alpha=0.5)
plt.legend(frameon=False, loc="upper left")

ax = plt.gca()
for spine in ax.spines.values():
    spine.set_linewidth(0.6)
ax.tick_params(axis='both', which='major', width=0.6, length=2.5)
plt.tight_layout(pad=0.15)
plt.savefig("rmse_vs_sync_error_journal.png", dpi=300, bbox_inches="tight")
