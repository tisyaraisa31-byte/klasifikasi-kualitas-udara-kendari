# Klasifikasi Kualitas Udara Kota Kendari

Aplikasi Streamlit untuk proyek Kecerdasan Buatan yang membandingkan Decision Tree dan Gaussian Naive Bayes, serta menjalankan penalaran berbasis aturan dengan Forward Chaining dan Certainty Factor.

## Menjalankan lokal

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy ke Streamlit Community Cloud

1. Buat repository GitHub baru.
2. Upload `app.py`, `requirements.txt`, `data_kualitas_udara_kendari.csv`, dan `README.md` ke root repository.
3. Buka https://share.streamlit.io/ dan masuk dengan GitHub.
4. Pilih repository, branch `main`, dan file utama `app.py`.
5. Deploy, tunggu proses selesai, lalu uji input pada tab **Coba Prediksi**.

## Catatan metodologis

- Kategori Rendah/Sedang/Tinggi dibentuk dari tertil PM2.5 pada dataset; ini bukan kategori ISPU resmi.
- Satuan dan periode rata-rata semua polutan perlu diverifikasi sebelum hasil digunakan sebagai informasi kesehatan.
- Bobot Certainty Factor adalah bobot awal prototipe yang belum divalidasi oleh pakar.
- Evaluasi cross-validation yang ditampilkan menggunakan stratified 5-fold acak. Karena data bertanggal, evaluasi berbasis waktu sebaiknya ditambahkan sebagai pengujian lanjutan.
- Periksa sumber, lisensi, dan kelengkapan dataset sebelum publikasi.
