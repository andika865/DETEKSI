import io
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from scipy.io import wavfile
from scipy.signal import stft, resample_poly
from scipy.stats import skew, kurtosis
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

st.set_page_config(page_title="Deteksi Anomali Audio Motor", page_icon="🎧", layout="wide")

SEGMENT_SECONDS = 2.0
OVERLAP = 0.5
TARGET_SR = 16000
EPS = 1e-12

def read_wav(uploaded_file):
    uploaded_file.seek(0)
    sr, audio = wavfile.read(io.BytesIO(uploaded_file.read()))
    if audio.ndim == 2:
        audio = audio.astype(np.float64).mean(axis=1)
    else:
        audio = audio.astype(np.float64)

    if np.issubdtype(audio.dtype, np.integer):
        pass
    # Normalize integer PCM using its peak range; float audio is normalized by its own peak.
    peak = np.max(np.abs(audio)) if len(audio) else 0
    if peak == 0:
        raise ValueError("Audio kosong atau seluruh sampel bernilai nol.")
    audio = audio / peak

    if sr <= 0:
        raise ValueError("Sample rate tidak valid.")
    if sr != TARGET_SR:
        from math import gcd
        g = gcd(int(sr), TARGET_SR)
        audio = resample_poly(audio, TARGET_SR // g, int(sr) // g)
        sr = TARGET_SR
    return int(sr), np.asarray(audio, dtype=np.float64)

def make_segments(audio, sr):
    length = max(256, int(SEGMENT_SECONDS * sr))
    hop = max(1, int(length * (1 - OVERLAP)))
    if len(audio) < length:
        audio = np.pad(audio, (0, length - len(audio)))
    segments = []
    for start in range(0, max(1, len(audio) - length + 1), hop):
        seg = audio[start:start + length]
        if len(seg) < length:
            seg = np.pad(seg, (0, length - len(seg)))
        segments.append(seg)
    if not segments:
        segments = [audio[:length]]
    return segments

def extract_features(segment, sr):
    x = np.asarray(segment, dtype=np.float64)
    x = x - np.mean(x)
    nperseg = min(1024, len(x))
    if nperseg < 64:
        x = np.pad(x, (0, 64 - len(x)))
        nperseg = 64
    noverlap = nperseg // 2
    freqs, times, z = stft(x, fs=sr, nperseg=nperseg, noverlap=noverlap)
    mag = np.abs(z)
    power = mag ** 2
    avg_power = np.mean(power, axis=1) + EPS
    prob = avg_power / np.sum(avg_power)
    entropy = -np.sum(prob * np.log2(prob)) / np.log2(len(prob))

    centroid = np.sum(freqs * avg_power) / np.sum(avg_power)
    bandwidth = np.sqrt(np.sum(((freqs - centroid) ** 2) * avg_power) / np.sum(avg_power))
    cumulative = np.cumsum(avg_power)
    rolloff_idx = np.searchsorted(cumulative, 0.85 * cumulative[-1])
    rolloff = freqs[min(rolloff_idx, len(freqs)-1)]

    rms = np.sqrt(np.mean(x ** 2))
    abs_mean = np.mean(np.abs(x))
    zcr = np.mean(np.diff(np.signbit(x)) != 0)
    crest = np.max(np.abs(x)) / (rms + EPS)
    spec_std = np.std(avg_power)
    spec_flatness = np.exp(np.mean(np.log(avg_power))) / (np.mean(avg_power) + EPS)

    return np.array([
        rms, abs_mean, zcr, crest, entropy, centroid, bandwidth,
        rolloff, spec_std, spec_flatness,
        skew(x) if np.std(x) > 0 else 0.0,
        kurtosis(x) if np.std(x) > 0 else 0.0
    ], dtype=np.float64)

FEATURE_NAMES = [
    "RMS", "Absolute Mean", "Zero Crossing Rate", "Crest Factor",
    "Spectral Entropy", "Spectral Centroid", "Spectral Bandwidth",
    "Spectral Rolloff", "Spectral Power Std", "Spectral Flatness",
    "Skewness", "Kurtosis"
]

def features_from_file(uploaded_file):
    sr, audio = read_wav(uploaded_file)
    segs = make_segments(audio, sr)
    X = np.vstack([extract_features(s, sr) for s in segs])
    return sr, audio, X

def collect_training(files, label):
    rows, labels = [], []
    errors = []
    for f in files or []:
        try:
            _, _, X = features_from_file(f)
            rows.extend(X)
            labels.extend([label] * len(X))
        except Exception as e:
            errors.append(f"{f.name}: {e}")
    return rows, labels, errors

def fuzzy_level(prob_anomaly, entropy_value, normal_entropy_mean, normal_entropy_std):
    # Fuzzy-inspired rule base: probability and deviation of entropy from normal reference.
    deviation = abs(entropy_value - normal_entropy_mean) / (normal_entropy_std + 1e-6)
    p_low = np.clip((0.65 - prob_anomaly) / 0.45, 0, 1)
    p_high = np.clip((prob_anomaly - 0.35) / 0.45, 0, 1)
    e_low = np.clip((2.5 - deviation) / 2.5, 0, 1)
    e_high = np.clip((deviation - 1.0) / 2.5, 0, 1)
    low = min(p_low, e_low)
    high = min(p_high, e_high)
    medium = max(min(p_high, e_low), min(p_low, e_high), min(1-p_low, 1-p_high))
    score = (low * 20 + medium * 55 + high * 90) / (low + medium + high + 1e-9)
    if score < 40:
        label = "Rendah"
    elif score < 70:
        label = "Sedang"
    else:
        label = "Tinggi"
    return label, float(score), float(deviation)

def plot_waveform(audio, sr):
    t = np.arange(len(audio)) / sr
    fig, ax = plt.subplots(figsize=(10, 2.5))
    ax.plot(t, audio, linewidth=0.55)
    ax.set_xlabel("Waktu (detik)")
    ax.set_ylabel("Amplitudo")
    ax.set_title("Waveform Audio")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    return fig

def plot_spectrum(audio, sr):
    n = len(audio)
    window = np.hanning(n)
    spec = np.abs(np.fft.rfft(audio * window))
    freq = np.fft.rfftfreq(n, 1/sr)
    fig, ax = plt.subplots(figsize=(10, 2.5))
    ax.plot(freq, spec, linewidth=0.7)
    ax.set_xlabel("Frekuensi (Hz)")
    ax.set_ylabel("Magnitudo")
    ax.set_title("Spektrum FFT")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    return fig

def plot_spectrogram(audio, sr):
    f, t, z = stft(audio, fs=sr, nperseg=1024, noverlap=768)
    fig, ax = plt.subplots(figsize=(10, 3.2))
    mesh = ax.pcolormesh(t, f, 20*np.log10(np.abs(z)+EPS), shading="auto")
    ax.set_ylim(0, min(sr/2, 8000))
    ax.set_xlabel("Waktu (detik)")
    ax.set_ylabel("Frekuensi (Hz)")
    ax.set_title("Spektrogram STFT (dB)")
    fig.colorbar(mesh, ax=ax, label="dB")
    fig.tight_layout()
    return fig

st.title("🎧 Deteksi Anomali Audio Motor Listrik")
st.caption("Analisis WAV menggunakan STFT, spectral entropy, Random Forest, dan fuzzy inference.")

with st.sidebar:
    st.header("Pengaturan")
    st.write(f"Sample rate pemrosesan: **{TARGET_SR} Hz**")
    st.write(f"Panjang segmen: **{SEGMENT_SECONDS} detik**")
    st.write("Model: Random Forest")
    st.info("Latih model menggunakan rekaman WAV berlabel Normal dan Anomali terlebih dahulu.")

tab_train, tab_predict, tab_about = st.tabs(["1. Pelatihan Model", "2. Deteksi Audio", "3. Informasi"])

with tab_train:
    st.subheader("Masukkan data audio untuk pelatihan")
    st.write("Unggah beberapa file WAV sesuai labelnya. Nama file tidak menentukan label; label berasal dari bagian uploader.")
    c1, c2 = st.columns(2)
    with c1:
        normal_files = st.file_uploader("Audio NORMAL (.wav)", type=["wav"], accept_multiple_files=True, key="normal_files")
    with c2:
        anomaly_files = st.file_uploader("Audio ANOMALI (.wav)", type=["wav"], accept_multiple_files=True, key="anomaly_files")

    if st.button("Latih Model", type="primary", use_container_width=True):
        if len(normal_files or []) < 2 or len(anomaly_files or []) < 2:
            st.error("Unggah minimal 2 file WAV Normal dan 2 file WAV Anomali. Lebih banyak sampel biasanya menghasilkan model yang lebih representatif.")
        else:
            with st.spinner("Mengekstraksi fitur dan melatih model..."):
                nr, nl, ne = collect_training(normal_files, 0)
                ar, al, ae = collect_training(anomaly_files, 1)
                X = np.asarray(nr + ar, dtype=float)
                y = np.asarray(nl + al, dtype=int)
                if ne or ae:
                    st.warning("Sebagian file tidak dapat diproses:\n" + "\n".join(ne + ae))
                if len(np.unique(y)) < 2 or min(np.bincount(y)) < 2:
                    st.error("Data valid untuk salah satu kelas terlalu sedikit.")
                else:
                    try:
                        X_train, X_test, y_train, y_test = train_test_split(
                            X, y, test_size=0.25, random_state=42, stratify=y
                        )
                        model = Pipeline([
                            ("scaler", StandardScaler()),
                            ("classifier", RandomForestClassifier(
                                n_estimators=300, class_weight="balanced",
                                random_state=42, min_samples_leaf=1
                            ))
                        ])
                        model.fit(X_train, y_train)
                        pred = model.predict(X_test)
                        acc = accuracy_score(y_test, pred)
                        normal_entropy = X[y == 0, 4]
                        st.session_state["model"] = model
                        st.session_state["normal_entropy_mean"] = float(np.mean(normal_entropy))
                        st.session_state["normal_entropy_std"] = float(np.std(normal_entropy) + 1e-6)
                        st.session_state["accuracy"] = float(acc)
                        st.session_state["train_count"] = int(len(X))
                        st.session_state["class_counts"] = {
                            "Normal": int(np.sum(y == 0)), "Anomali": int(np.sum(y == 1))
                        }
                        st.success("Model berhasil dilatih dan tersimpan sementara selama sesi website aktif.")
                        m1, m2, m3 = st.columns(3)
                        m1.metric("Akurasi data uji", f"{acc*100:.1f}%")
                        m2.metric("Segmen Normal", int(np.sum(y == 0)))
                        m3.metric("Segmen Anomali", int(np.sum(y == 1)))
                        st.text("Laporan klasifikasi:\n" + classification_report(
                            y_test, pred, labels=[0,1], target_names=["Normal","Anomali"], zero_division=0
                        ))
                        cm = confusion_matrix(y_test, pred, labels=[0,1])
                        st.write("Confusion matrix (baris = label sebenarnya, kolom = prediksi)")
                        st.dataframe(pd.DataFrame(cm, index=["Aktual Normal","Aktual Anomali"],
                                                  columns=["Prediksi Normal","Prediksi Anomali"]))
                        model_bytes = io.BytesIO()
                        joblib.dump({
                            "model": model,
                            "normal_entropy_mean": st.session_state["normal_entropy_mean"],
                            "normal_entropy_std": st.session_state["normal_entropy_std"],
                        }, model_bytes)
                        st.download_button("Download model terlatih (.joblib)", model_bytes.getvalue(),
                                           file_name="model_anomali_motor.joblib",
                                           mime="application/octet-stream")
                    except Exception as e:
                        st.error(f"Pelatihan gagal: {e}")

with tab_predict:
    st.subheader("Deteksi satu rekaman audio")
    if "model" not in st.session_state:
        st.warning("Latih model terlebih dahulu pada tab Pelatihan Model.")
    else:
        st.success("Model sudah tersedia untuk sesi ini.")
        audio_file = st.file_uploader("Pilih satu file audio WAV untuk diuji", type=["wav"], key="test_audio")
        if audio_file is not None:
            try:
                sr, audio, X_test = features_from_file(audio_file)
                model = st.session_state["model"]
                probabilities = model.predict_proba(X_test)
                anomaly_index = list(model.named_steps["classifier"].classes_).index(1)
                p = float(np.mean(probabilities[:, anomaly_index]))
                predicted = "ANOMALI" if p >= 0.5 else "NORMAL"
                entropy_value = float(np.mean(X_test[:, 4]))
                level, fuzzy_score, entropy_dev = fuzzy_level(
                    p, entropy_value,
                    st.session_state["normal_entropy_mean"],
                    st.session_state["normal_entropy_std"]
                )
                st.divider()
                a, b, c = st.columns(3)
                a.metric("Hasil deteksi", predicted)
                b.metric("Probabilitas anomali", f"{p*100:.1f}%")
                c.metric("Indikasi fuzzy", level)
                if predicted == "ANOMALI":
                    st.error("Audio menunjukkan pola yang lebih dekat dengan kelas Anomali pada data pelatihan.")
                else:
                    st.success("Audio menunjukkan pola yang lebih dekat dengan kelas Normal pada data pelatihan.")
                st.caption("Probabilitas model bukan kepastian kerusakan fisik. Hasil bergantung pada kualitas dan keterwakilan data pelatihan.")
                st.write(f"Skor fuzzy: **{fuzzy_score:.1f}/100** · Deviasi entropy dari referensi normal: **{entropy_dev:.2f}**")
                st.progress(min(1.0, max(0.0, fuzzy_score/100)))
                st.write("**Visualisasi audio**")
                st.pyplot(plot_waveform(audio, sr), use_container_width=True)
                st.pyplot(plot_spectrum(audio, sr), use_container_width=True)
                st.pyplot(plot_spectrogram(audio, sr), use_container_width=True)
                st.write("**Ringkasan fitur audio**")
                feat_mean = np.mean(X_test, axis=0)
                st.dataframe(pd.DataFrame({"Fitur": FEATURE_NAMES, "Nilai rata-rata": feat_mean}))
                report = pd.DataFrame([{
                    "Nama file": audio_file.name,
                    "Prediksi": predicted,
                    "Probabilitas anomali (%)": round(p*100, 2),
                    "Indikasi fuzzy": level,
                    "Skor fuzzy": round(fuzzy_score, 2),
                    "Sample rate pemrosesan (Hz)": sr,
                    "Jumlah segmen": len(X_test)
                }])
                st.download_button("Download laporan prediksi (CSV)", report.to_csv(index=False).encode("utf-8"),
                                   file_name="laporan_deteksi.csv", mime="text/csv")
            except Exception as e:
                st.error(f"File tidak dapat dianalisis: {e}")

with tab_about:
    st.subheader("Tentang sistem")
    st.markdown("""
    **Alur sistem**
    1. Audio WAV dibaca dan dikonversi menjadi mono.
    2. Audio disamakan ke 16 kHz dan dibagi menjadi segmen 2 detik.
    3. Setiap segmen diekstraksi menggunakan STFT dan fitur statistik spektrum, termasuk spectral entropy.
    4. Random Forest belajar dari segmen berlabel Normal dan Anomali.
    5. Prediksi segmen digabungkan menjadi hasil untuk satu file.
    6. Fuzzy inference memberi indikasi tingkat rendah, sedang, atau tinggi.

    **Catatan validitas:** sistem mengklasifikasikan kemiripan pola audio terhadap contoh Normal dan Anomali yang diberikan. Sistem tidak otomatis menentukan komponen yang rusak atau penyebab kerusakan motor.
    """)
    st.warning("Gunakan rekaman dengan kondisi perekaman yang relatif konsisten (jarak mikrofon, posisi, beban, dan lingkungan). Evaluasi pada rekaman terpisah yang tidak dipakai saat pelatihan untuk mengukur kemampuan generalisasi.")
