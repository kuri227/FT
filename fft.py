import numpy as np
import matplotlib.pyplot as plt
import time

# ---------------------------------------------------------
# 1. 関数定義：自作DFT (定義通り・遅い)
# ---------------------------------------------------------
def dft_slow(x):
  N = len(x)
  X = np.zeros(N, dtype=complex)
  for k in range(N):
    for n in range(N):
      X[k] += x[n] * np.exp(-2j * np.pi * k * n / N)
  return X

# =========================================================
# 【パートA】 波形の可視化 (Figure 1: 原理と精度の説明用)
# =========================================================
print("--- パートA: 波形データの解析を描画中 ---")

# 設定
N_vis = 1024       # 可視化用のデータ点数
dt = 0.01          # サンプリング間隔
t = np.arange(0, N_vis * dt, dt)

# 2つの波を合成 (3Hzと10Hz)
wave1 = 3 * np.sin(2 * np.pi * 3 * t)
wave2 = 1 * np.sin(2 * np.pi * 10 * t)
mixed_signal = wave1 + wave2

# 計算実行
X_basic = dft_slow(mixed_signal)      # 自作
X_lib = np.fft.fft(mixed_signal)    # ライブラリ

# 周波数軸と振幅の計算
freqs = np.fft.fftfreq(N_vis, d=dt)
amp_basic = np.abs(X_basic) / (N_vis / 2)
amp_lib = np.abs(X_lib) / (N_vis / 2)

# --- 図1の描画 ---
plt.figure(figsize=(10, 8))
plt.subplots_adjust(hspace=0.4)

# 上段: 時間領域 (波形)
plt.subplot(2, 1, 1)
plt.plot(t, mixed_signal, color='black', label='Mixed Signal')
plt.plot(t, wave1, '--', color='red', alpha=0.3, label='3Hz Component')
plt.plot(t, wave2, '--', color='blue', alpha=0.3, label='10Hz Component')
plt.title('Figure 1-A: Time Domain (Input Waveform)')
plt.xlabel('Time [s]')
plt.ylabel('Amplitude')
plt.legend(loc='upper right')
plt.grid(True)

# 下段: 周波数領域 (スペクトル)
plt.subplot(2, 1, 2)
# ライブラリ(青線)の上に、自作(赤点)を重ねて表示
plt.plot(freqs[:N_vis // 2], amp_lib[:N_vis // 2],
         color='blue', linewidth=2, label='Library FFT')
plt.plot(freqs[:N_vis // 2], amp_basic[:N_vis // 2],
         'ro', markersize=5, label='My DFT (Basic)')
plt.title('Figure 1-B: Frequency Domain (Analysis Result)')
plt.xlabel('Frequency [Hz]')
plt.ylabel('Amplitude')
plt.xlim(0, 20)
plt.legend()
plt.grid(True)
plt.annotate('Match!', xy=(3, 3), xytext=(5, 3.5),
             arrowprops=dict(facecolor='black', shrink=0.05))

# =========================================================
# 【パートB】 実行速度の比較 (Figure 2: 性能解析用)
# =========================================================
print("--- パートB: 速度比較ベンチマークを実行中 ---")

# 比較するデータサイズ
sizes = [32, 64, 128, 256, 512, 1024, 2048]

times_basic = []
times_lib = []

print(f"{'Size':>6} | {'Basic(s)':>10} | {'Lib(s)':>10}")
print("-" * 35)

for N in sizes:
  data = np.random.random(N)

  # 自作DFT (高精度計測)
  start = time.perf_counter()
  dft_slow(data)
  times_basic.append(time.perf_counter() - start)

  # ライブラリFFT (高精度計測)
  start = time.perf_counter()
  np.fft.fft(data)
  times_lib.append(time.perf_counter() - start)

  print(f"{N:>6} | {times_basic[-1]:.8f} | {times_lib[-1]:.8f}")

# --- 図2の描画 ---
plt.figure(figsize=(10, 6))

plt.plot(sizes, times_basic, 'o-', color='red',
         label='Basic DFT (My Code) $O(N^2)$')
plt.plot(sizes, times_lib, 'o-', color='blue',
         label='Library FFT (NumPy) $O(N \log N)$')

plt.title('Figure 2: Execution Time Comparison (Log Scale)')
plt.xlabel('Data Size (N)')
plt.ylabel('Time (seconds)')
plt.yscale('log')
plt.ylim(bottom=1e-6)  # グラフの下限を1マイクロ秒に固定（青線が見えるように修正）
plt.legend()
plt.grid(True, which="both", ls="--", alpha=0.7)

# グラフを表示
plt.show()
