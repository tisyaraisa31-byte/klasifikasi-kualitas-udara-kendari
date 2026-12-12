# Klasifikasi Kualitas Udara Kota Kendari

Aplikasi Streamlit untuk proyek Final Kecerdasan Buatan (KB) yang membandingkan **Decision Tree** dan **Gaussian Naive Bayes**, serta menyediakan prototipe penalaran aturan menggunakan **Forward Chaining** dan **Certainty Factor (CF)**.

## Fitur

- Prediksi interaktif dengan Decision Tree dan Gaussian Naive Bayes.
- Delapan aturan IF–THEN yang dievaluasi dengan Forward Chaining dan CF.
- Evaluasi kronologis 80% data latih dan 20% data uji.
- Accuracy, precision, recall, F1-score, classification report, confusion matrix, dan TimeSeriesSplit.
- Tab Dataset: pratinjau, statistik, distribusi, tren waktu, korelasi, serta unduhan CSV.
- Catatan metode, keterbatasan, dan etika.

## Struktur berkas

```text
.
├── app.py
├── data_kualitas_udara_kendari.csv
├── requirements.txt
└── README.md
```

## Menjalankan lokal

Python 3.10–3.12 direkomendasikan.

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy ke Streamlit Community Cloud

1. Pastikan keempat berkas di atas berada di folder utama (root) repositori GitHub.
2. Pilih repositori dan branch yang benar di Streamlit Community Cloud.
3. Pilih `app.py` sebagai Main file path.
4. Setiap kali berkas di-commit ke branch yang terhubung, Streamlit Community Cloud biasanya mendeteksi perubahan dan membangun ulang aplikasi.
5. Sesudah deploy, buka tab **Dataset** untuk memastikan jumlah baris dan rentang tanggal sesuai dengan berkas CSV di repositori.

Aplikasi membaca `data_kualitas_udara_kendari.csv` dari folder yang sama dengan `app.py`. Jika berkas lokal tidak ada, aplikasi mencoba mengambil CSV dari URL raw GitHub repositori ini.

## Dataset dan pembersihan

Dataset versi ini berisi **751 baris dan 7 kolom**: `date`, `PM2.5`, `PM10`, `CO`, `NO2`, `SO2`, `O3`. Rentang tanggal catatan adalah 27 September 2023 sampai 25 November 2026.

Dari data awal 788 baris, 37 baris dikecualikan sementara karena keenam nilai polutan identik selama dua rentang tanggal berurutan (8–11 Februari 2025 dan 15 Maret–16 April 2025). Pola tersebut merupakan indikasi yang perlu diperiksa, bukan bukti pasti kesalahan pengukuran. Simpan berkas asli sebagai cadangan dan verifikasi dengan sumber data apabila memungkinkan.

Sumber yang dicatat dalam proyek: [AQICN – stasiun Kendari](https://aqicn.org/station/@416920/). Satuan dan periode perataan data harus dikonfirmasi melalui dokumentasi sumber sebelum membuat interpretasi ilmiah.

## Metodologi machine learning

- **Fitur prediktor:** `PM10`, `CO`, `NO2`, `SO2`, `O3`.
- **Target:** kategori relatif `Rendah`, `Sedang`, atau `Tinggi` yang dibentuk dari tertil `PM2.5`.
- **Pembagian data:** berdasarkan urutan tanggal (80% awal untuk latih dan 20% berikutnya untuk uji).
- **Model:** `DecisionTreeClassifier(max_depth=5, random_state=42)` dan `GaussianNB`.
- **Validasi silang:** `TimeSeriesSplit`; batas tertil dihitung ulang hanya dari data latih di setiap fold.
- Kinerja dihitung ulang saat aplikasi berjalan. Jangan menyalin skor lama ke laporan tanpa mencatat versi dataset dan prosedur evaluasi.

**Penting:** kategori relatif berdasarkan distribusi PM2.5 ini bukan ISPU resmi, dan tidak boleh diperlakukan sebagai kategori medis atau penetapan kualitas udara resmi.

## Forward Chaining dan Certainty Factor

Aplikasi memeriksa delapan aturan IF–THEN pada parameter input. CF gabungan dihitung dengan rumus CF positif berurutan, `CFcombine = CF1 + CF2 × (1 − CF1)`. Ambang dan bobot yang dipakai merupakan **asumsi prototipe proyek**, belum divalidasi oleh pakar, dan bukan standar resmi. Jika tidak ada aturan yang cocok, aplikasi tidak membuat kesimpulan aturan.

## Batasan, etika, dan SDGs

- Data yang hilang pada kalender tidak diisi otomatis; hari tanpa baris bukan berarti nilai polutan nol.
- Nilai yang berulang dan perubahan skala perlu dicocokkan dengan sumber asli sebelum dinyatakan benar atau salah.
- Satuan dan periode pengukuran belum diverifikasi oleh aplikasi.
- Prediksi adalah keluaran model untuk keperluan akademik; bukan pengganti pemantauan resmi atau saran kesehatan.
- Tema proyek berkaitan dengan SDG 3 (Kehidupan Sehat dan Sejahtera) dan SDG 11 (Kota dan Permukiman yang Berkelanjutan).

## Pernyataan penggunaan AI (sesuaikan dengan proses yang benar-benar dilakukan)

> Alat AI generatif digunakan sebagai bantuan dalam penyusunan dan peninjauan kode, dokumentasi, serta penjelasan metode. Penulis bertanggung jawab memeriksa, menjalankan, dan memvalidasi kode, sumber data, serta seluruh hasil yang dilaporkan. Bagian yang dibantu dan cara verifikasi harus disesuaikan dengan proses pengerjaan yang sebenarnya.
