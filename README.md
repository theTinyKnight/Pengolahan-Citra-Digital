# Klasifikasi Makanan Indonesia: Demo Web

Demo web (Streamlit) untuk dua model dari notebook `Tubes_PCD_NMAX_uji_normalisasi.ipynb`:

| Model | Metode | Akurasi uji |
|---|---|---|
| Model A, S1 | Segmentasi K-means Lab + GrabCut, histogram HSV + GLCM, prototipe per kelas | 30,38% |
| Model A, S2 | Fitur yang sama, lalu SVM RBF | 68,81% |
| Model B | MobileNetV2 fine-tuning | 87,53% |

Fitur: unggah gambar, kamera, atau gambar contoh; top-3 prediksi tiap model; visualisasi tahapan
pengolahan citra (resize, blur, K-means, GrabCut, mask, GLCM, warna dominan HSV); tabel hasil evaluasi.

## Menjalankan secara lokal

Butuh **Python 3.12** (versi yang sudah diuji; TensorFlow belum mendukung 3.13+ di Windows).

```bash
py -3.12 -m venv .venv
.venv\Scripts\activate            # Windows  (Linux/Mac: source .venv/bin/activate)
pip install -r requirements.txt
streamlit run app.py
```

Browser akan terbuka di http://localhost:8501.

## Deploy online (Streamlit Community Cloud, gratis)

1. Buka https://share.streamlit.io, login dengan GitHub.
2. **Create app**, lalu pilih repo ini, branch `main`, file `app.py`.
3. **Advanced settings**: pilih **Python 3.12**, lalu **Deploy**.

Aplikasi gratis akan tidur bila lama tidak dibuka; buka link-nya beberapa menit sebelum demo.
`Dockerfile` juga disediakan untuk layanan berbasis Docker (mis. Hugging Face Spaces, yang butuh PRO).

## File model

File model belum disertakan di repo (ukurannya kecil, boleh di-commit). Jalankan notebook sampai sel terakhir, unduh hasilnya,
lalu letakkan di `models/`:

```
models/model_a.joblib
models/model_b_mobilenetv2.keras
```

Tanpa file model, tab **Tahapan pengolahan citra** tetap bisa dipakai.

Kalau muncul error saat memuat model, biasanya versi `scikit-learn` atau `tensorflow` berbeda dengan
yang dipakai di Colab. Cek versinya di Colab (`!pip freeze | grep -iE "scikit|tensorflow|keras"`),
lalu instal versi yang sama, misalnya `pip install scikit-learn==1.6.1`.

Opsional: isi `samples/<Kelas>/` dengan beberapa gambar data test, dan `results/` dengan
`confusion_matrix.png` serta `metrik_per_kelas.csv` dari notebook.

## Struktur

```
app.py          UI Streamlit
pipeline.py     praproses, segmentasi, ekstraksi fitur, dan pemuatan model (disalin dari notebook)
models/         file model
samples/        gambar contoh (opsional)
results/        hasil evaluasi dari notebook
```
