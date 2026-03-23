import numpy as np
import matplotlib.pyplot as plt
import uhd
import threading
from collections import deque
import time

plt.ion()

# ============================
# PARAMETERS
# ============================

c = 3e8
fs = 8e5
fc = 2.4e9
N = 1024
# Cable delay compensation (seconds)
delay_rx2 = 20e-9   # 4 m cable
delay_rx3 = 20e-9   # 4 m cable
tx_serial = "318969E"
rx_serials = ["31420DF", "31420E9", "31896A5"]

# Receiver positions (REALISTIC GEOMETRY)
r1 = np.array([0,0,0])
r2 = np.array([4,0,0])
r3 = np.array([0,4,1.5])

# 🔥 SELECT WHICH RECEIVER TO PLOT
plot_rx_index = 2  # 0=r1, 1=r2, 2=r3

# ============================
# WIDEBAND SIGNAL
# ============================

np.random.seed(0)
tx_signal = (np.random.randn(N) + 1j*np.random.randn(N)).astype(np.complex64)
tx_signal /= np.max(np.abs(tx_signal))

# ============================
# TX SETUP
# ============================

tx = uhd.usrp.MultiUSRP(f"serial={tx_serial}")
tx.set_tx_rate(fs)
tx.set_tx_freq(fc)
tx.set_tx_gain(60)
tx.set_tx_antenna("TX/RX", 0)

tx_streamer = tx.get_tx_stream(uhd.usrp.StreamArgs("fc32","sc16"))

def tx_worker():
    md = uhd.types.TXMetadata()
    md.start_of_burst = True
    md.end_of_burst = False

    while True:
        tx_streamer.send(tx_signal, md)
        md.start_of_burst = False

threading.Thread(target=tx_worker, daemon=True).start()
print("🚀 TX running (wideband)...")

# ============================
# RX SETUP
# ============================

usrps = []

for s in rx_serials:
    u = uhd.usrp.MultiUSRP(f"serial={s}")
    u.set_rx_subdev_spec(uhd.usrp.SubdevSpec("A:A"))
    u.set_rx_rate(fs)
    u.set_rx_freq(fc)
    u.set_rx_gain(85, 0)
    u.set_rx_antenna("RX2", 0)
    usrps.append(u)

# ============================
# STREAMERS
# ============================

rx_streamers = []

for u in usrps:
    st = u.get_rx_stream(uhd.usrp.StreamArgs("fc32","sc16"))
    cmd = uhd.types.StreamCMD(uhd.types.StreamMode.start_cont)
    cmd.stream_now = True
    st.issue_stream_cmd(cmd)
    rx_streamers.append(st)

# ============================
# BUFFERS
# ============================

buffer = deque(maxlen=5)
tdoa_buffer = deque(maxlen=5)

# ============================
# RX THREAD
# ============================

def rx_worker():
    md = uhd.types.RXMetadata()

    while True:
        data = []
        valid = True

        for st in rx_streamers:
            buff = np.zeros(N, dtype=np.complex64)
            num = st.recv(buff, md, timeout=0.005)

            if num == 0:
                valid = False
                break

            data.append(buff)

        if valid and len(data) == 3:
            buffer.append(data)

threading.Thread(target=rx_worker, daemon=True).start()

# ============================
# GCC-PHAT
# ============================

def tdoa(a,b):
    A = np.fft.fft(a)
    B = np.fft.fft(b)
    R = A*np.conj(B)
    R /= (np.abs(R)+1e-12)
    corr = np.fft.ifft(R)
    corr = np.fft.fftshift(corr)
    d = np.argmax(np.abs(corr)) - len(a)//2
    return d/fs

# ============================
# EKF
# ============================

x = np.zeros(6)
x[:3] = [2,2,1]

P = np.eye(6)*5

F = np.eye(6)
F[0,3]=0.1
F[1,4]=0.1
F[2,5]=0.1

Q = np.diag([1e-5,1e-5,1e-5, 1e-4,1e-4,1e-4])
Rk = np.eye(2)*(5e-9)**2   # tighter

def h(x):
    p = x[:3]
    return np.array([
        (np.linalg.norm(p-r2)-np.linalg.norm(p-r1))/c,
        (np.linalg.norm(p-r3)-np.linalg.norm(p-r1))/c
    ])

def jac(x):
    p = x[:3]
    def g(p,r): return (p-r)/np.linalg.norm(p-r)
    H = np.zeros((2,6))
    H[0,0:3]=(g(p,r2)-g(p,r1))/c
    H[1,0:3]=(g(p,r3)-g(p,r1))/c
    return H

# ============================
# PLOT
# ============================

fig,(ax1,ax2)=plt.subplots(2,1,figsize=(6,4))

line1,=ax1.plot([],[])
ax1.set_xlim(0,500)
ax1.set_ylim(-1,1)
ax1.set_title("Selected Receiver Signal")

line2,=ax2.plot([],[])
ax2.set_xlim(-fs/2/1e6, fs/2/1e6)
ax2.set_ylim(-60,10)
ax2.set_title("Spectrum")

# ============================
# MAIN LOOP
# ============================

loop_count = 0

while True:

    if len(buffer) == 0:
        continue

    s1, s2, s3 = buffer[-1]

    # 🔥 SELECT RECEIVER TO PLOT
    signals = [s1, s2, s3]
    s_plot = signals[plot_rx_index]
    s_plot_n = s_plot/(np.max(np.abs(s_plot))+1e-12)

    # -------- TDOA --------
    tau21 = tdoa(s1,s2) - delay_rx2
    tau31 = tdoa(s1,s3) - delay_rx3

    tdoa_buffer.append([tau21, tau31])
    z = np.mean(tdoa_buffer, axis=0)
    z = np.clip(z, -2e-8, 2e-8)

    # -------- EKF --------
    x_pred = F @ x
    P_pred = F @ P @ F.T + Q

    y = z - h(x_pred)
    H = jac(x_pred)

    S_k = H @ P_pred @ H.T + Rk
    K = P_pred @ H.T @ np.linalg.inv(S_k)

    x = x_pred + K @ y
    P = (np.eye(6)-K@H) @ P_pred

    # 🔥 stability clamp
    x[:3] = np.clip(x[:3], -10, 10)

    # smoothing
    alpha = 0.7
    x[:3] = alpha*x[:3] + (1-alpha)*x_pred[:3]

    # -------- PLOT --------
    if loop_count % 20 == 0:

        line1.set_data(np.arange(500), np.real(s_plot_n[:500]))

        S = np.fft.fftshift(np.fft.fft(s_plot_n))
        freqs = np.fft.fftshift(np.fft.fftfreq(len(S),1/fs))
        power = 20*np.log10(np.abs(S)+1e-3)

        line2.set_data(freqs/1e6, power)

        plt.pause(0.05)

    if loop_count % 50 == 0:
        print("Estimated Position:", x[:3])

    loop_count += 1
    time.sleep(0.02)