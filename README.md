# Deteksi Anomali Audio Motor Listrik

Website Streamlit untuk klasifikasi audio WAV menjadi **Normal** atau **Anomali** menggunakan:
- STFT dan fitur spektral
- Spectral Entropy
- Random Forest (pelatihan menggunakan data berlabel)
- Fuzzy-inspired inference untuk indikasi tingkat anomali

## 1. Struktur folder

```text
deteksi_anomali_audio_motor/
├── app.py
├── requirements.txt
├── README.md
└── dataset/
    ├── normal/
    └── anomaly/
```

Data WAV tidak disertakan di repository. Unggah data langsung melalui website.

## 2. Menjalankan di komputer

Disarankan menggunakan Python 3.10 atau 3.11.

```bash
python -m venv venv
```

Windows:
```bash
venv\Scripts\activate
```

Install library:
```bash
pip install -r requirements.txt
```

Jalankan:
```bash
streamlit run app.py
```

Website akan terbuka di alamat lokal yang ditampilkan terminal, biasanya `http://localhost:8501`.

## 3. Cara menggunakan

1. Buka tab **Pelatihan Model**.
2. Upload beberapa WAV Normal pada kolom Normal.
3. Upload beberapa WAV Anomali pada kolom Anomali.
4. Klik **Latih Model**.
5. Periksa akurasi dan confusion matrix.
6. Buka tab **Deteksi Audio**.
7. Upload satu WAV yang ingin diuji.
8. Lihat prediksi, probabilitas anomali, waveform, FFT, spektrogram STFT, dan unduh laporan CSV.

Minimal aplikasi meminta 2 file WAV per kelas. Untuk hasil lebih baik, gunakan lebih banyak rekaman yang bervariasi dan sisihkan rekaman terpisah untuk pengujian.

## 4. Upload ke GitHub

1. Login ke https://github.com
2. Klik **New repository**.
3. Beri nama `deteksi-anomali-audio-motor`.
4. Pilih **Public** (atau Private jika diperlukan), lalu buat repository.
5. Upload `app.py`, `requirements.txt`, dan `README.md` dari folder proyek ini.
6. Jangan upload data rekaman pribadi atau file model jika tidak diperlukan.

## 5. Deploy menjadi website publik

1. Buka https://share.streamlit.io/
2. Login menggunakan GitHub.
3. Klik **Create app**.
4. Pilih repository `deteksi-anomali-audio-motor`.
5. Branch: `main`.
6. Main file path: `app.py`.
7. Klik **Deploy**.

Streamlit akan memberikan alamat website publik berbentuk:
`https://nama-aplikasi.streamlit.app`

## 6. Catatan metode dan validitas

- Semua audio diubah menjadi mono dan di-resample ke 16 kHz sebelum ekstraksi fitur.
- File dibagi menjadi segmen 2 detik dengan overlap 50%.
- Model belajar dari label yang diberikan pengguna.
- Akurasi yang ditampilkan berasal dari pembagian acak segmen. Karena segmen dari rekaman yang sama dapat masuk ke data latih dan data uji, angka ini dapat terlalu optimistis. Evaluasi yang lebih kuat perlu memisahkan file rekaman sumber sebelum segmentasi.
- Hasil Normal/Anomali adalah klasifikasi pola audio, bukan diagnosis pasti kerusakan fisik atau identifikasi komponen rusak.
