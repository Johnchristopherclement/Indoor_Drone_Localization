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

# Receiver positions (3 anchors)
r1 = np.array([0.0, 0.0, 0.0])
r2 = np.array([5.0, 0.0, 0.0])
r3 = np.array([0.0, 5.0, 0.0])

# True drone trajectory
p_true = np.zeros((steps, 3))
v_true = np.array([0.2, 0.15, 0.0])
p_true[0] = np.array([2.0, 2.0, 1.0])

for k in range(1, steps):
    p_true[k] = p_true[k-1] + v_true * T


# ============================
# EKF SIMULATION FUNCTION
# ============================

def run_ekf_traj(clock_bias_ns, use_bias_estimation=True):
    # True clock biases (relative to r1)
    b21_true =  clock_bias_ns * 1e-9
    b31_true = -clock_bias_ns * 1e-9

    # State: [x, y, z, vx, vy, vz, b21, b31]
    x_hat = np.array([2.5, 2.5, 1.2, 0.2, 0.15, 0.0, 0.0, 0.0], dtype=float)
    P = np.eye(8) * 1.0

    F = np.eye(8)
    F[0,3] = T
    F[1,4] = T
    F[2,5] = T

    # Measurement noise (TDOA)
    R = np.eye(2) * (0.8e-9)**2   # ~24 cm equivalent range noise

    # Process noise
    Q = np.diag([
        1e-5, 1e-5, 1e-5,     # position
        5e-5, 5e-5, 5e-5,     # velocity (small -> smooth)
        1e-20, 1e-20         # bias (nearly constant)
    ])

    traj_est = []

    for k in range(steps):
        p = p_true[k]

        d1 = np.linalg.norm(p - r1)
        d2 = np.linalg.norm(p - r2)
        d3 = np.linalg.norm(p - r3)

        # TDOA with bias + noise
        z = np.array([
            (d2 - d1)/c + b21_true,
            (d3 - d1)/c + b31_true
        ]) + np.random.randn(2) * 0.8e-9

        # ===== Prediction =====
        x_hat = F @ x_hat
        P = F @ P @ F.T + Q

        # Measurement model
        def h(x):
            p_est = x[:3]
            if use_bias_estimation:
                b21, b31 = x[6], x[7]
            else:
                b21, b31 = 0.0, 0.0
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

        # ===== Update =====
        y = z - h(x_hat)
        H = jacobian(x_hat)
        S = H @ P @ H.T + R
        K = P @ H.T @ np.linalg.inv(S)

        x_hat = x_hat + K @ y
        P = (np.eye(8) - K @ H) @ P

        traj_est.append(x_hat[:3].copy())

    return np.array(traj_est)


# ============================
# RUN & PLOT
# ============================

bias_for_traj = 20  # ns

traj_no  = run_ekf_traj(bias_for_traj, use_bias_estimation=False)
traj_yes = run_ekf_traj(bias_for_traj, use_bias_estimation=True)

# Optional smoothing for visualization
def smooth_traj(traj, w=7):
    out = traj.copy()
    for i in range(3):
        out[:, i] = np.convolve(traj[:, i], np.ones(w)/w, mode='same')
    return out

traj_yes_smooth = smooth_traj(traj_yes, w=7)
plt.rcParams.update({
    "font.size": 6,
    "axes.labelsize": 4,
    "xtick.labelsize": 6,
    "ytick.labelsize": 6,
    "legend.fontsize": 6
})
fig, axs = plt.subplots(1, 2, figsize=(6.4, 2.4))

# Full scale
axs[0].plot(p_true[:,0], p_true[:,1], 'k-', linewidth=1.2, label="True trajectory")
axs[0].plot(traj_no[:,0], traj_no[:,1], 'r--', linewidth=1.0, label="Without bias comp.")
axs[0].plot(traj_yes_smooth[:,0], traj_yes_smooth[:,1], 'b-', linewidth=1.2, label="With bias comp.")
axs[0].set_title("Full scale", fontsize=6)
axs[0].legend(fontsize=5, frameon=False)
axs[0].set_xlabel("Position in x (m)", fontsize=6)
axs[0].set_ylabel("Position in y (m)", fontsize=6)
axs[0].grid(True, linewidth=0.3, alpha=0.6)

# Zoomed view
xmin, xmax = p_true[:,0].min(), p_true[:,0].max()
ymin, ymax = p_true[:,1].min(), p_true[:,1].max()
axs[1].plot(p_true[:-4, 0], p_true[:-4, 1], 'k-', linewidth=1.2)
axs[1].plot(traj_yes_smooth[2:-8, 0], traj_yes_smooth[2:-8, 1], 'b-', linewidth=1.2)
axs[1].set_xlim(xmin-0.5, xmax+0.5)
axs[1].set_ylim(ymin-0.5, ymax+0.5)
axs[1].set_title("Zoomed (true vs compensated)", fontsize=6)
axs[1].set_xlabel("Position in x (m)", fontsize=6)
axs[1].set_ylabel("Position in y (m)", fontsize=6)
axs[1].grid(True, linewidth=0.3, alpha=0.6)

plt.tight_layout(pad=0.6)
plt.savefig("trajectory_comparison.png", dpi=600, bbox_inches="tight")
