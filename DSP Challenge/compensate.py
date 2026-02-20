import numpy as np
import scipy.io.wavfile as wav
import scipy.signal as signal
import scipy.fft as fft
import matplotlib.pyplot as plt  # <--- 補上這行，解決報錯問題
from scipy.interpolate import interp1d

def read_audio(file_path):
    fs, signal_data = wav.read(file_path)
    if signal_data.dtype == np.int16:
        signal_data = signal_data / 32768.0
    elif signal_data.dtype == np.int32:
        signal_data = signal_data / 2147483648.0
    return fs, signal_data.astype(np.float64)

def save_audio(file_path, fs, signal_data):
    # 檢查是否有 Clipping
    max_val = np.max(np.abs(signal_data))
    print(f"   -> 峰值: {max_val:.6f} ", end="")
    if max_val > 1.0:
        print("⚠️ 爆音 (雜音來源之一)")
    else:
        print("✅ 安全")
        
    signal_data = np.clip(signal_data, -1.0, 1.0)
    wav.write(file_path, fs, np.int16(signal_data * 32767))

def main():
    # --- 路徑請確認是否正確 ---
    base_path = r"C:\Users\USER\Documents\研究所\DSP\DSP Challenge"
    
    print("1. 讀取檔案...")
    fs, input_noise = read_audio(f"{base_path}\input_white_noise.wav")
    _, output_noise = read_audio(f"{base_path}\output_white_noise.wav")
    _, music_signal = read_audio(f"{base_path}\output_music.wav")
    M_f_loaded = np.load(f"{base_path}\desired FRF.npy")

    # 2. 系統識別 (使用高解析度 CSD + Coherence)
    print("2. 系統識別與相關性分析...")
    
    # 使用較長的 Window 來獲得高解析度，但保留平均機制以消除隨機雜訊
    nperseg_sys = 32768 
    
    # 計算 Transfer Function
    f_sys, Pxy = signal.csd(input_noise, output_noise, fs=fs, window='hann', nperseg=nperseg_sys)
    f_sys, Pxx = signal.csd(input_noise, input_noise, fs=fs, window='hann', nperseg=nperseg_sys)
    H_sys = Pxy / (Pxx + 1e-18)
    
    # [關鍵] 計算 Coherence (相關性)
    f_sys, Cxy = signal.coherence(input_noise, output_noise, fs=fs, window='hann', nperseg=nperseg_sys)

    # 3. 準備全域處理
    N_music = len(music_signal)
    N_padded = int(2**np.ceil(np.log2(N_music + fs))) # 補零
    print(f"   -> Zero Padding FFT 長度: {N_padded}")
    
    freqs_padded = fft.rfftfreq(N_padded, d=1/fs)

    # 4. 插值 (包含 H 和 Coherence)
    print("3. 對齊與插值...")
    
    # 插值 H
    interp_real = interp1d(f_sys, np.real(H_sys), kind='linear', fill_value="extrapolate")
    interp_imag = interp1d(f_sys, np.imag(H_sys), kind='linear', fill_value="extrapolate")
    H_interp = interp_real(freqs_padded) + 1j * interp_imag(freqs_padded)
    
    # 插值 Coherence (Cxy)
    # 確保 Cxy 在 0~1 之間
    Cxy = np.clip(Cxy, 0, 1)
    interp_Cxy = interp1d(f_sys, Cxy, kind='linear', fill_value="extrapolate")(freqs_padded)
    
    # 插值 Target M
    m_freqs_orig = np.linspace(0, fs/2, len(M_f_loaded))
    interp_M = interp1d(m_freqs_orig, M_f_loaded, kind='cubic', fill_value="extrapolate")
    M_interp = interp_M(freqs_padded)

    # 5. 計算抗噪濾波器 (Coherence-Weighted Wiener Filter)
    print("4. 計算抗噪濾波器...")
    
    Music_Spectrum = fft.rfft(music_signal, n=N_padded)
    
    # [核心修改] 動態 Regularization
    # 基礎 Reg 設為極小 (為了 MSE)
    base_reg = 1e-10 
    
    # 如果 Coherence 低 (雜訊大)，大幅增加 Reg；如果 Coherence 高，使用 base_reg
    # 公式： Adaptive_Reg = Base / (Coherence^4 + epsilon)
    # 這樣在 Coherence < 0.9 的地方，Reg 會瞬間變大，抑制雜音
    adaptive_reg = base_reg / (interp_Cxy**4 + 1e-6)
    
    # 限制 Reg 的最大值，避免數值錯誤
    adaptive_reg = np.clip(adaptive_reg, base_reg, 0.1)

    # Wiener Deconvolution
    H_mag2 = np.abs(H_interp)**2
    # 這裡將單一數值的 reg 變成了 陣列 (adaptive_reg)
    W_f = M_interp * np.conj(H_interp) / (H_mag2 + adaptive_reg)
    
    # [額外防護] 限制濾波器最大增益
    # 如果某個頻率需要放大超過 60dB (1000倍)，那絕對是雜音，砍掉它
    max_gain_db = 50 
    max_gain = 10**(max_gain_db/20)
    W_abs = np.abs(W_f)
    mask = W_abs > max_gain
    W_f[mask] *= (max_gain / W_abs[mask])
    
    # 6. 應用濾波
    Y_spectrum = Music_Spectrum * W_f
    y_time_padded = fft.irfft(Y_spectrum, n=N_padded)
    best_signal = y_time_padded[:N_music]

    # 7. 存檔
    output_filename = "processed_no_noise_opt.wav"
    save_audio(output_filename, fs, best_signal)
    print(f"\n處理完成！")
    print(f"此版本使用了 Coherence 加權，應該消除了嘶嘶聲與爆音。")
    print(f"請上傳: {output_filename}")
    
    # 繪圖檢查 Coherence (除錯用)
    plt.figure(figsize=(10, 6))
    plt.subplot(2,1,1)
    plt.title("System Coherence (Reliability)")
    plt.plot(f_sys, Cxy)
    plt.ylabel("0=Noise, 1=Reliable")
    plt.grid()
    
    plt.subplot(2,1,2)
    plt.title("Adaptive Regularization")
    plt.semilogy(freqs_padded, adaptive_reg)
    plt.ylabel("Regularization Value")
    plt.xlabel("Frequency (Hz)")
    plt.grid()
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()