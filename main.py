import sys
import numpy as np
import sounddevice as sd
import tkinter as tk
from tkinter import ttk, messagebox
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.patches import Rectangle


# --- 주파수(Hz)를 MIDI 노트 번호와 이름으로 정확히 변환 ---
def hz_to_midi(hz):
    if hz <= 0:
        return 0, "None"
    midi_num = int(round(69 + 12 * np.log2(hz / 440.0)))
    note_names = ["C", "C#", "D", "D#", "E",
                  "F", "F#", "G", "G#", "A", "A#", "B"]
    name = note_names[midi_num % 12]
    octave = (midi_num // 12) - 1
    return midi_num, f"{name}{octave}"


# --- YIN 알고리즘 기반 고정밀 Pitch Detection 모델 ---
class PitchDetectorModel:
    def __init__(self, samplerate, buffer_size=4096):
        self.samplerate = samplerate
        self.buffer_size = buffer_size
        self.min_freq = 16.0   # C0 (~16.35Hz)
        self.max_freq = 4200.0  # C8 (~4186Hz)
        self.min_lag = max(2, int(self.samplerate / self.max_freq))
        self.max_lag = min(
            buffer_size // 2, int(self.samplerate / self.min_freq))

    def predict_pitch(self, signal):
        if len(signal) < self.buffer_size:
            return 0.0

        w_len = self.buffer_size // 2
        x = signal[: self.buffer_size]

        # 1. YIN Difference Function d(tau) 계산
        x_w = x[:w_len]
        x_full = x[: w_len + self.max_lag]

        n_fft = 2 ** int(np.ceil(np.log2(len(x_full) + w_len)))
        fx = np.fft.rfft(x_full, n=n_fft)
        fw = np.fft.rfft(x_w[::-1], n=n_fft)
        r = np.fft.irfft(
            fx * fw, n=n_fft)[w_len - 1: w_len - 1 + self.max_lag + 1]

        power = x_full**2
        power_cs = np.concatenate([[0], np.cumsum(power)])
        e_w = power_cs[w_len] - power_cs[0]
        e_tau = power_cs[w_len + np.arange(self.max_lag + 1)] - \
            power_cs[np.arange(self.max_lag + 1)]

        d = e_w + e_tau - 2 * r
        d[0] = 0

        # 2. Cumulative Mean Normalized Difference Function (CMNDF)
        d_cmndf = np.zeros_like(d)
        d_cmndf[0] = 1.0

        cumsum_d = np.cumsum(d[1:])
        taus = np.arange(1, len(d))
        d_cmndf[1:] = d[1:] / (cumsum_d / taus)

        # 3. Absolute Thresholding (옥타브 튀김 방지 핵심)
        thresh = 0.15
        search_d = d_cmndf[self.min_lag: self.max_lag + 1]
        below_thresh = np.where(search_d < thresh)[0]

        if len(below_thresh) > 0:
            idx = below_thresh[0]
            while idx + 1 < len(search_d) and search_d[idx + 1] < search_d[idx]:
                idx += 1
            tau = self.min_lag + idx
        else:
            tau = self.min_lag + np.argmin(search_d)
            if d_cmndf[tau] > 0.40:  # 신뢰도가 낮은 파형은 무시
                return 0.0

        if tau <= 0 or tau >= self.max_lag:
            return 0.0

        # 4. Parabolic Interpolation (미세 주파수 보간)
        if 0 < tau < len(d_cmndf) - 1:
            alpha = d_cmndf[int(tau) - 1]
            beta = d_cmndf[int(tau)]
            gamma = d_cmndf[int(tau) + 1]
            denom = alpha - 2 * beta + gamma
            if denom != 0:
                delta = 0.5 * (alpha - gamma) / denom
                tau = tau + delta

        pitch = self.samplerate / tau
        if self.min_freq <= pitch <= self.max_freq:
            return pitch
        return 0.0


# --- 3종 핵심 악기(Kick Drum, 피아노 계열, 보컬 계열) 분류 모델 ---
class InstrumentClassifierModel:
    def __init__(self, samplerate):
        self.samplerate = samplerate
        self.instruments = [
            "Silence",      # 0
            "Kick Drum",    # 1
            "피아노 계열",   # 2
            "보컬 계열",     # 3
        ]

    def classify_instrument(self, signal, pitch_freq):
        fft_vals = np.abs(np.fft.rfft(signal))
        freqs = np.fft.rfftfreq(len(signal), 1 / self.samplerate)
        total_energy = np.sum(fft_vals)

        if total_energy == 0:
            return 0, "Silence"

        zero_crossings = np.sum(np.diff(signal > 0) != 0) / len(signal)
        low_freq_energy = np.sum(fft_vals[freqs < 120]) / total_energy

        # 1. Kick Drum 감지 (타격음 / 강한 서브베이스)
        if zero_crossings > 0.30 or (pitch_freq <= 0 and low_freq_energy > 0.45):
            return 1, "Kick Drum"

        if pitch_freq <= 0:
            return 0, "Silence"

        high_freq_energy = np.sum(fft_vals[freqs > 1500]) / total_energy

        # 2. 보컬 계열 감지 (사람 목소리 배음 구조 판별)
        if 85 <= pitch_freq <= 650 and 0.10 <= high_freq_energy <= 0.35:
            return 3, "보컬 계열"

        # 3. 피아노 계열 (선율 및 키보드 피치)
        return 2, "피아노 계열"


# --- 1단계: 장치 선택 GUI ---
class DeviceSelectApp:
    def __init__(self, root):
        self.root = root
        self.root.title("오디오 장치 및 샘플레이트 선택")
        self.root.geometry("580x420")
        self.root.resizable(True, True)
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

        self.in_devs, self.out_devs = self.get_devices()
        self.selected_in_idx = None
        self.selected_out_idx = None
        self.selected_samplerate = 44100
        self.create_widgets()

    def get_devices(self):
        devices = sd.query_devices()
        in_devs = []
        out_devs = []
        for idx, dev in enumerate(devices):
            if dev["max_input_channels"] > 0:
                in_devs.append((idx, dev["name"], dev["default_samplerate"]))
            if dev["max_output_channels"] > 0:
                out_devs.append((idx, dev["name"], dev["default_samplerate"]))
        return in_devs, out_devs

    def create_widgets(self):
        self.root.rowconfigure(0, weight=1)
        self.root.columnconfigure(0, weight=1)

        main_frame = tk.Frame(self.root, padx=20, pady=20)
        main_frame.grid(row=0, column=0, sticky="nsew")

        main_frame.rowconfigure(5, weight=1)
        main_frame.columnconfigure(0, weight=1)

        lbl_title = tk.Label(
            main_frame,
            text="오디오 장치 및 샘플레이트 설정",
            font=("Arial", 13, "bold"),
        )
        lbl_title.grid(row=0, column=0, pady=(0, 20), sticky="w")

        frame_in = tk.Frame(main_frame)
        frame_in.grid(row=1, column=0, sticky="ew", pady=8)
        frame_in.columnconfigure(1, weight=1)

        tk.Label(frame_in, text="마이크 (입력):", width=14, anchor="w").grid(
            row=0, column=0, sticky="w"
        )
        self.in_names = [f"[{idx}] {name}" for idx, name, _ in self.in_devs]
        self.combo_in = ttk.Combobox(
            frame_in, values=self.in_names, state="readonly")
        if self.in_names:
            self.combo_in.current(0)
            self.combo_in.bind("<<ComboboxSelected>>", self.sync_samplerate)
        self.combo_in.grid(row=0, column=1, sticky="ew", padx=5)

        frame_out = tk.Frame(main_frame)
        frame_out.grid(row=2, column=0, sticky="ew", pady=8)
        frame_out.columnconfigure(1, weight=1)

        tk.Label(frame_out, text="스피커 (출력):", width=14, anchor="w").grid(
            row=0, column=0, sticky="w"
        )
        self.out_names = [f"[{idx}] {name}" for idx, name, _ in self.out_devs]
        self.combo_out = ttk.Combobox(
            frame_out, values=self.out_names, state="readonly"
        )
        if self.out_names:
            self.combo_out.current(0)
        self.combo_out.grid(row=0, column=1, sticky="ew", padx=5)

        frame_sr = tk.Frame(main_frame)
        frame_sr.grid(row=3, column=0, sticky="ew", pady=8)
        frame_sr.columnconfigure(1, weight=1)

        tk.Label(frame_sr, text="샘플레이트 (Hz):", width=14, anchor="w").grid(
            row=0, column=0, sticky="w"
        )
        self.samplerates = [
            "44100 Hz (CD 음질)",
            "48000 Hz (기본/영상)",
            "96000 Hz (고음질)",
        ]
        self.combo_sr = ttk.Combobox(
            frame_sr, values=self.samplerates, state="readonly"
        )
        self.combo_sr.current(1)
        self.combo_sr.grid(row=0, column=1, sticky="ew", padx=5)

        btn_sync = tk.Button(
            main_frame,
            text="장치 기본 샘플레이트 자동 동기화",
            bg="#2196F3",
            fg="white",
            font=("Arial", 9, "bold"),
            command=self.sync_samplerate,
        )
        btn_sync.grid(row=4, column=0, sticky="ew", pady=(5, 15))

        btn_start = tk.Button(
            main_frame,
            text="MIDI 롱노트 폭포수 뷰 시작",
            bg="#4CAF50",
            fg="white",
            font=("Arial", 11, "bold"),
            command=self.on_start,
        )
        btn_start.grid(row=5, column=0, sticky="ew", ipady=5)

        self.sync_samplerate()

    def sync_samplerate(self, event=None):
        if not self.in_devs:
            return
        in_sel = self.combo_in.current()
        if in_sel >= 0 and in_sel < len(self.in_devs):
            dev_default_sr = int(self.in_devs[in_sel][2])
            for i, sr_str in enumerate(self.samplerates):
                if str(dev_default_sr) in sr_str:
                    self.combo_sr.current(i)
                    break

    def on_start(self):
        if not self.in_devs or not self.out_devs:
            messagebox.showerror("오류", "사용 가능한 오디오 장치가 없습니다.")
            return

        in_selection = self.combo_in.current()
        out_selection = self.combo_out.current()
        self.selected_in_idx = self.in_devs[in_selection][0]
        self.selected_out_idx = self.out_devs[out_selection][0]

        sr_text = self.combo_sr.get()
        if "44100" in sr_text:
            self.selected_samplerate = 44100
        elif "48000" in sr_text:
            self.selected_samplerate = 48000
        elif "96000" in sr_text:
            self.selected_samplerate = 96000
        else:
            self.selected_samplerate = 44100

        self.root.destroy()

    def on_close(self):
        self.root.destroy()
        sys.exit(0)


# --- 2단계: 롱노트 실시간 MIDI 폭포수 GUI ---
class MidiWaterfallApp:
    def __init__(self, root, in_idx, out_idx, samplerate):
        self.root = root
        self.root.title(f"실시간 MIDI 롱노트 폭포수 - 고정밀 YIN 엔진 ({samplerate}Hz)")
        self.root.geometry("1400x780")
        self.root.resizable(True, True)
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

        self.in_idx = in_idx
        self.out_idx = out_idx
        self.samplerate = samplerate
        self.is_closing = False

        self.buffer_size = 4096
        self.latest_midi = -1
        self.current_note_str = "Silence"
        self.current_inst_name = "None"
        self.current_inst_code = 0

        # --- 롱노트 유지 및 피치 떨림 보정 변수 ---
        self.active_midi = -1
        self.active_inst_code = 0
        self.active_inst_name = "None"
        self.drop_counter = 0
        self.max_drop_frames = 4  # 미세 드롭아웃 보정 (약 160ms 무음도 롱노트로 유지)
        self.pitch_history = []  # 최근 3프레임 피치 버퍼

        self.min_midi = 12   # C0
        self.max_midi = 108  # C8
        self.num_notes = self.max_midi - self.min_midi + 1  # 97 레인

        print("YIN 알고리즘 Pitch 모델 및 3종 악기 모델 초기화 중...")
        self.pitch_model = PitchDetectorModel(
            self.samplerate, self.buffer_size)
        self.inst_model = InstrumentClassifierModel(self.samplerate)
        print("모델 초기화 완료.")

        self.is_black_key = [
            False, True, False, True, False, False,
            True, False, True, False, True, False
        ]

        self.inst_colors = [
            "#0a0a0a",  # 0: Silence (배경)
            "#FF3D00",  # 1: Kick Drum (빨강)
            "#00E676",  # 2: 피아노 계열 (연두 롱노트)
            "#E040FB",  # 3: 보컬 계열 (보라 롱노트)
        ]

        control_frame = tk.Frame(self.root, bg="#f0f0f0", height=40)
        control_frame.pack(side=tk.TOP, fill=tk.X, padx=10, pady=4)

        self.midi_label = tk.Label(
            control_frame,
            text="🎵 현재 MIDI: 대기 중...",
            font=("Arial", 12, "bold"),
            fg="#D32F2F",
            bg="#f0f0f0",
        )
        self.midi_label.pack(side=tk.LEFT, padx=15, pady=2)

        radio_frame = tk.LabelFrame(
            self.root,
            text=" 인식 모드 선택 ",
            font=("Arial", 10, "bold"),
            bg="#f0f0f0",
            padx=10,
            pady=5,
        )
        radio_frame.pack(side=tk.TOP, fill=tk.X, padx=10, pady=2)

        self.selected_mode = tk.IntVar(value=0)

        radio_items = [
            ("🤖 실시간 자동 감지", 0),
            ("🥁 Kick Drum", 1),
            ("🎹 피아노 계열 (롱노트)", 2),
            ("🎤 보컬 계열 (롱노트)", 3),
        ]

        for text, code in radio_items:
            rb = tk.Radiobutton(
                radio_frame,
                text=text,
                variable=self.selected_mode,
                value=code,
                bg="#f0f0f0",
                font=("Arial", 10, "bold" if code == 0 else "normal"),
                fg="#1976D2" if code == 0 else "#333333",
            )
            rb.pack(side=tk.LEFT, padx=15)

        # 롱노트 흐름 시각화를 위해 화면 세로 길이를 80줄(약 3.2초)로 확장
        self.history_length = 80
        self.waterfall_matrix = np.zeros((self.history_length, self.num_notes))

        custom_cmap = ListedColormap(self.inst_colors)

        self.fig, (self.ax, self.ax_piano) = plt.subplots(
            2, 1, figsize=(10, 6), gridspec_kw={"height_ratios": [7.8, 2.2]}
        )

        self.im = self.ax.imshow(
            self.waterfall_matrix,
            aspect="auto",
            cmap=custom_cmap,
            origin="lower",
            extent=[-0.5, self.num_notes - 0.5, 0, self.history_length],
            vmin=0,
            vmax=3,
        )

        self.ax.set_title(
            "Real-time Continuous Long-Note Waterfall (High Precision YIN Engine)")
        self.ax.set_ylabel("Time Flow (Sustained Note)")
        self.ax.set_xlim(-0.5, self.num_notes - 0.5)
        self.ax.set_xticks([])

        for i in range(self.num_notes + 1):
            midi_val = self.min_midi + i
            if midi_val % 12 == 0:
                self.ax.axvline(x=i - 0.5, color="#555555",
                                linewidth=1.2, linestyle="-")
            else:
                self.ax.axvline(x=i - 0.5, color="#222222",
                                linewidth=0.5, linestyle=":")

        self.key_patches = {}
        self.draw_real_piano_keyboard()

        self.fig.patch.set_facecolor("#1a1a1a")
        self.ax.set_facecolor("#0a0a0a")
        self.ax.tick_params(colors="white")
        self.ax.yaxis.label.set_color("white")
        self.ax.title.set_color("white")

        self.fig.subplots_adjust(
            left=0.04, right=0.98, top=0.92, bottom=0.06, hspace=0.01)

        self.canvas = FigureCanvasTkAgg(self.fig, master=self.root)
        self.canvas.get_tk_widget().pack(side=tk.BOTTOM, fill=tk.BOTH, expand=True)

        try:
            self.stream = sd.Stream(
                device=(self.in_idx, self.out_idx),
                channels=1,
                samplerate=self.samplerate,
                blocksize=self.buffer_size,
                latency="low",
                callback=self.audio_callback,
            )
            self.stream.start()
        except Exception as e:
            messagebox.showerror(
                "오디오 스트림 오류", f"장치를 여는 중 오류가 발생했습니다:\n{e}"
            )

        self.update_plot()

    def draw_real_piano_keyboard(self):
        """C0~C8 흰색 테두리 피아노 건반 시각화"""
        self.ax_piano.set_facecolor("#0a0a0a")
        self.ax_piano.set_xlim(-0.5, self.num_notes - 0.5)
        self.ax_piano.set_ylim(0, 1)
        self.ax_piano.axis("off")

        # 1. 백건 (흰색 테두리)
        for i in range(self.num_notes):
            midi_val = self.min_midi + i
            if not self.is_black_key[midi_val % 12]:
                rect = Rectangle(
                    (i - 0.5, 0.0),
                    1.0,
                    1.0,
                    facecolor="#0a0a0a",
                    edgecolor="white",
                    linewidth=1.0,
                    zorder=1,
                )
                self.ax_piano.add_patch(rect)
                self.key_patches[i] = (rect, "#0a0a0a")

                if midi_val % 12 == 0:
                    c_name = f"C{(midi_val // 12) - 1}"
                    self.ax_piano.text(
                        i,
                        0.2,
                        c_name,
                        ha="center",
                        va="center",
                        fontsize=6,
                        color="white",
                        weight="bold",
                        zorder=2,
                    )

        # 2. 흑건 (흰색 테두리)
        for i in range(self.num_notes):
            midi_val = self.min_midi + i
            if self.is_black_key[midi_val % 12]:
                rect = Rectangle(
                    (i - 0.35, 0.4),
                    0.7,
                    0.6,
                    facecolor="#1e1e1e",
                    edgecolor="white",
                    linewidth=1.0,
                    zorder=3,
                )
                self.ax_piano.add_patch(rect)
                self.key_patches[i] = (rect, "#1e1e1e")

    def audio_callback(self, indata, outdata, frames, time_info, status):
        if self.is_closing:
            return

        processed = indata[:, 0].copy()
        rms = np.sqrt(np.mean(processed**2))

        # 감도 역치값 조정 (작은 연속음도 감지)
        if rms > 0.008:
            detected_freq = self.pitch_model.predict_pitch(processed)
            if detected_freq > 15 or np.sum(np.diff(processed > 0) != 0) / len(processed) > 0.30:
                midi_num, note_name = hz_to_midi(detected_freq)
                self.latest_midi = midi_num
                self.current_note_str = f"{note_name} ({midi_num})" if detected_freq > 0 else "Kick/Perc"

                mode_val = self.selected_mode.get()
                if mode_val == 0:
                    self.current_inst_code, self.current_inst_name = (
                        self.inst_model.classify_instrument(
                            processed, detected_freq)
                    )
                else:
                    self.current_inst_code = mode_val
                    self.current_inst_name = self.inst_model.instruments[mode_val]
            else:
                self.latest_midi = -1
                self.current_note_str = "Silence"
                self.current_inst_code = 0
                self.current_inst_name = "None"
        else:
            self.latest_midi = -1
            self.current_note_str = "Silence"
            self.current_inst_code = 0
            self.current_inst_name = "None"

        outdata[:, 0] = processed

    def update_plot(self):
        if self.is_closing:
            return

        detected_midi = self.latest_midi if self.min_midi <= self.latest_midi <= self.max_midi else -1

        # --- 롱노트(Long Note) 연속 유지 알고리즘 ---
        if detected_midi != -1:
            # 1. 피치 중앙값 필터링으로 미세한 피치 떨림 안정화
            self.pitch_history.append(detected_midi)
            if len(self.pitch_history) > 3:
                self.pitch_history.pop(0)

            stable_midi = int(np.median(self.pitch_history))
            self.active_midi = stable_midi
            self.active_inst_code = self.current_inst_code
            self.active_inst_name = self.current_inst_name
            self.drop_counter = 0  # 신호 감지 시 드롭아웃 카운터 초기화
        else:
            # 2. 사운드가 유지 중일 때 순간적인 드롭아웃(1~4프레임 무음)을 롱노트로 연장
            if self.active_midi != -1 and self.drop_counter < self.max_drop_frames:
                self.drop_counter += 1
            else:
                self.active_midi = -1
                self.active_inst_code = 0
                self.active_inst_name = "None"
                self.pitch_history.clear()

        # 폭포수 매트릭스 1행 하단으로 이동
        self.waterfall_matrix = np.roll(self.waterfall_matrix, 1, axis=0)
        self.waterfall_matrix[0, :] = 0.0

        for idx, (patch, default_color) in self.key_patches.items():
            patch.set_facecolor(default_color)

        # 활성화된 롱노트를 매트릭스 0행에 지속 기입하여 수직 롱노트 바 생성
        if self.active_midi != -1:
            col_idx = self.active_midi - self.min_midi
            self.waterfall_matrix[0, col_idx] = float(self.active_inst_code)

            if col_idx in self.key_patches:
                highlight_color = self.inst_colors[self.active_inst_code]
                self.key_patches[col_idx][0].set_facecolor(highlight_color)

            mode_text = (
                "자동 감지"
                if self.selected_mode.get() == 0
                else f"수동 고정 [{self.active_inst_name}]"
            )
            self.midi_label.config(
                text=f"🎵 MIDI: {self.current_note_str} | 🎷 인식 악기: {self.active_inst_name} ({mode_text}) | 🟢 롱노트 유지 중"
            )
        else:
            self.midi_label.config(text="🎵 현재 MIDI: 음 없음 (Silence)")

        self.im.set_data(self.waterfall_matrix)
        self.canvas.draw_idle()

        self.root.after(40, self.update_plot)

    def on_close(self):
        self.is_closing = True
        try:
            if hasattr(self, "stream") and self.stream.active:
                self.stream.stop()
                self.stream.close()
        except Exception:
            pass

        self.root.destroy()
        sys.exit(0)


# --- 메인 실행 흐름 ---
if __name__ == "__main__":
    root_sel = tk.Tk()
    app_sel = DeviceSelectApp(root_sel)
    root_sel.mainloop()

    if app_sel.selected_in_idx is not None and app_sel.selected_out_idx is not None:
        print(
            f"선택된 마이크 ID: {app_sel.selected_in_idx}, 스피커 ID: {app_sel.selected_out_idx}, 샘플레이트: {app_sel.selected_samplerate}Hz"
        )
        root_vis = tk.Tk()
        app_vis = MidiWaterfallApp(
            root_vis,
            app_sel.selected_in_idx,
            app_sel.selected_out_idx,
            app_sel.selected_samplerate,
        )
        root_vis.mainloop()
    else:
        print("장치 선택이 취소되었습니다.")
