from sklearn.base import clone

import streamlit as st
import pandas as pd
import numpy as np
from pathlib import Path

from sklearn.model_selection import TimeSeriesSplit
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


st.set_page_config(page_title="Klasifikasi Kualitas Udara Kendari", page_icon="🌿", layout="wide")
FEATURES = ["PM10", "CO", "NO2", "SO2", "O3"]
LABELS = ["Rendah", "Sedang", "Tinggi"]
DATA_PATH = Path(__file__).parent / "data_kualitas_udara_kendari.csv"


@st.cache_data
def load_data():
    # 1. Pastikan file dataset tersedia
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"File dataset tidak ditemukan: {DATA_PATH.name}"
        )

    # 2. Baca dataset
    df = pd.read_csv(DATA_PATH)

    # 3. Pastikan seluruh kolom wajib tersedia
    needed = ["date", "PM2.5", *FEATURES]
    missing_columns = [
        col for col in needed if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            "Kolom wajib tidak ditemukan: "
            + ", ".join(missing_columns)
        )

    # 4. Ambil kolom yang digunakan aplikasi
    df = df[needed].copy()
    jumlah_awal = len(df)

    # 5. Konversi tanggal dan nilai polutan
    df["date"] = pd.to_datetime(
        df["date"],
        errors="coerce"
    )

    numeric_columns = ["PM2.5", *FEATURES]

    for col in numeric_columns:
        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        )

    # 6. Hapus baris dengan tanggal atau nilai yang tidak valid
    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna(subset=needed).copy()

    jumlah_valid = len(df)
    jumlah_dibuang = jumlah_awal - jumlah_valid

    if df.empty:
        raise ValueError(
            "Dataset kosong setelah proses pembersihan."
        )

    # 7. Pastikan tanggal tidak memiliki duplikat
    jumlah_duplikat = int(df["date"].duplicated().sum())

    if jumlah_duplikat > 0:
        raise ValueError(
            f"Ditemukan {jumlah_duplikat} tanggal duplikat. "
            "Periksa dataset sumber sebelum melanjutkan."
        )

    # 8. Urutkan data berdasarkan tanggal
    df = df.sort_values("date").reset_index(drop=True)

    # 9. Pastikan nilai polutan tidak negatif
    if (df[numeric_columns] < 0).any().any():
        raise ValueError(
            "Dataset mengandung nilai polutan negatif. "
            "Periksa sumber data sebelum digunakan."
        )

    # 10. Simpan ringkasan pemeriksaan dataset
    ringkasan = {
        "jumlah_baris_awal": jumlah_awal,
        "jumlah_baris_valid": jumlah_valid,
        "jumlah_baris_dibuang": jumlah_dibuang,
        "jumlah_tanggal_duplikat": jumlah_duplikat
    }

    return df, ringkasan

@st.cache_resource
def train_models():
    df, ringkasan_dataset = load_data()

    # Urutkan data berdasarkan tanggal
    df = df.sort_values("date").reset_index(drop=True)

    # Bagi data secara kronologis: 80% awal untuk latih,
    # 20% terakhir untuk uji
    split_idx = int(len(df) * 0.80)

    train_df = df.iloc[:split_idx].copy()
    test_df = df.iloc[split_idx:].copy()

    # Tentukan batas kategori PM2.5 dari data latih saja
    batas_rendah = train_df["PM2.5"].quantile(1/3)
    batas_tinggi = train_df["PM2.5"].quantile(2/3)

    if batas_rendah >= batas_tinggi:
        raise ValueError("Batas kategori PM2.5 tidak dapat dibentuk.")

    # Terapkan batas yang sama pada data latih dan data uji
    bins = [-np.inf, batas_rendah, batas_tinggi, np.inf]

    train_df["Kategori"] = pd.cut(
        train_df["PM2.5"],
        bins=bins,
        labels=LABELS,
        include_lowest=True
    )

    test_df["Kategori"] = pd.cut(
        test_df["PM2.5"],
        bins=bins,
        labels=LABELS,
        include_lowest=True
    )

    # Siapkan fitur dan target
    X_train = train_df[FEATURES]
    y_train = train_df["Kategori"]

    X_test = test_df[FEATURES]
    y_test = test_df["Kategori"]

    # Latih model
    dt = DecisionTreeClassifier(max_depth=5, random_state=42)
    nb = GaussianNB()

    dt.fit(X_train, y_train)
    nb.fit(X_train, y_train)

    # Validasi silang berdasarkan urutan waktu
    cv = TimeSeriesSplit(n_splits=5)

    metrics = {}

    fold_features = []

    for fold, (train_idx, val_idx) in enumerate(cv.split(X_train), start=1):
        for fitur in FEATURES:
            fold_features.append({
                "Fold": fold,
                "Polutan": fitur,
                "Rata-rata Latih": X_train.iloc[train_idx][fitur].mean(),
                "Rata-rata Validasi": X_train.iloc[val_idx][fitur].mean(),
                "Min Validasi": X_train.iloc[val_idx][fitur].min(),
                "Max Validasi": X_train.iloc[val_idx][fitur].max()
            })

    fold_distribution = []

    for fold, (train_idx, val_idx) in enumerate(
        cv.split(X_train), start=1
    ):
        fold_train = train_df.iloc[train_idx].copy()
        fold_val = train_df.iloc[val_idx].copy()

        # Batas kategori dihitung hanya dari data latih fold
        batas_rendah_fold = fold_train["PM2.5"].quantile(1 / 3)
        batas_tinggi_fold = fold_train["PM2.5"].quantile(2 / 3)

        if batas_rendah_fold >= batas_tinggi_fold:
            raise ValueError(
                f"Batas kategori tidak valid pada fold {fold}"
            )

        bins_fold = [
            -np.inf,
            batas_rendah_fold,
            batas_tinggi_fold,
            np.inf
        ]

        # Terapkan batas yang sama pada data latih dan validasi
        y_fold_train = pd.cut(
            fold_train["PM2.5"],
            bins=bins_fold,
            labels=LABELS,
            include_lowest=True
        )

        y_fold_val = pd.cut(
            fold_val["PM2.5"],
            bins=bins_fold,
            labels=LABELS,
            include_lowest=True
        )

        fold_distribution.append({
            "Fold": fold,
            "Latih Rendah": int((y_fold_train == "Rendah").sum()),
            "Latih Sedang": int((y_fold_train == "Sedang").sum()),
            "Latih Tinggi": int((y_fold_train == "Tinggi").sum()),
            "Validasi Rendah": int((y_fold_val == "Rendah").sum()),
            "Validasi Sedang": int((y_fold_val == "Sedang").sum()),
            "Validasi Tinggi": int((y_fold_val == "Tinggi").sum())
        })

    for name, model in [
        ("Decision Tree", dt),
        ("Naive Bayes", nb)
    ]:
        # Evaluasi pada data uji kronologis 20% terakhir
        pred = model.predict(X_test)
        accuracy = accuracy_score(y_test, pred)

        # Cross-validation berdasarkan urutan waktu
        scores = []

        for fold, (train_idx, val_idx) in enumerate(
            cv.split(X_train), start=1
        ):
            fold_train = train_df.iloc[train_idx].copy()
            fold_val = train_df.iloc[val_idx].copy()

            # Batas kategori hanya dihitung dari data latih fold
            batas_rendah_fold = (
                fold_train["PM2.5"].quantile(1 / 3)
            )
            batas_tinggi_fold = (
                fold_train["PM2.5"].quantile(2 / 3)
            )

            if batas_rendah_fold >= batas_tinggi_fold:
                raise ValueError(
                    f"Batas kategori tidak valid pada fold {fold}."
                )

            bins_fold = [
                -np.inf,
                batas_rendah_fold,
                batas_tinggi_fold,
                np.inf
            ]

            y_fold_train = pd.cut(
                fold_train["PM2.5"],
                bins=bins_fold,
                labels=LABELS,
                include_lowest=True
            )

            y_fold_val = pd.cut(
                fold_val["PM2.5"],
                bins=bins_fold,
                labels=LABELS,
                include_lowest=True
            )

            # Pastikan tidak ada target kosong
            if y_fold_train.isna().any() or y_fold_val.isna().any():
                raise ValueError(
                    f"Ada label kosong pada fold {fold}."
                )

            # Latih model baru pada setiap fold
            model_fold = clone(model)
            model_fold.fit(
                fold_train[FEATURES],
                y_fold_train
            )

            pred_fold = model_fold.predict(
                fold_val[FEATURES]
            )

            skor_fold = accuracy_score(
                y_fold_val,
                pred_fold
            )
            scores.append(skor_fold)

        metrics[name] = {
            "accuracy": accuracy,
            "cv": float(np.mean(scores)),
            "cv_scores": scores,
            "fold_features": fold_features,
            "fold_distribution": fold_distribution,
            "report": classification_report(
                y_test,
                pred,
                labels=LABELS,
                output_dict=True,
                zero_division=0
            ),
            "matrix": confusion_matrix(
                y_test,
                pred,
                labels=LABELS
            )
        }


    # Batas kategori relatif untuk aturan Forward Chaining
    # dihitung dari data latih saja
    thresholds = {
        f: {
            "rendah": X_train[f].quantile(1/3),
            "tinggi": X_train[f].quantile(2/3)
        }
        for f in FEATURES
    }

    # Gabungkan kembali data untuk ditampilkan di aplikasi
    df = pd.concat([train_df, test_df]).sort_values("date")

    return df, dt, nb, metrics, thresholds, ringkasan_dataset

RULES = [
    ("R1", [("PM10", "tinggi"), ("NO2", "tinggi")], "Tinggi", 0.80),
    ("R2", [("PM10", "tinggi"), ("SO2", "tinggi")], "Tinggi", 0.75),
    ("R3", [("NO2", "tinggi"), ("CO", "tinggi")], "Tinggi", 0.70),
    ("R4", [("PM10", "rendah"), ("NO2", "rendah")], "Rendah", 0.80),
    ("R5", [("PM10", "rendah"), ("SO2", "rendah")], "Rendah", 0.70),
    ("R6", [("CO", "rendah"), ("NO2", "rendah")], "Rendah", 0.65),
    ("R7", [("PM10", "sedang"), ("NO2", "sedang")], "Sedang", 0.65),
    ("R8", [("SO2", "sedang"), ("O3", "sedang")], "Sedang", 0.60),
]

def run_rules(values, thresholds):
    facts = {}
    for f in FEATURES:
        if values[f] <= thresholds[f]["rendah"]:
            facts[f] = "rendah"
        elif values[f] <= thresholds[f]["tinggi"]:
            facts[f] = "sedang"
        else:
            facts[f] = "tinggi"
    active, combined = [], {label: 0.0 for label in LABELS}
    for code, conditions, conclusion, cf_rule in RULES:
        if all(facts[f] == category for f, category in conditions):
            active.append({
                "Aturan": code,
                "Kondisi": " DAN ".join(f"{f} {cat}" for f, cat in conditions),
                "Kesimpulan": conclusion,
                "CF aturan": cf_rule,
            })
            old = combined[conclusion]
            combined[conclusion] = old + cf_rule * (1 - old)
    if not active:
        return facts, active, "Belum dapat ditentukan", 0.0, combined
    conclusion = max(combined, key=combined.get)
    return facts, active, conclusion, combined[conclusion], combined

try:
    (
        data,
        model_dt,
        model_nb,
        metrics,
        thresholds,
        ringkasan_dataset
    ) = train_models()

except Exception as e:
    st.error(f"Data atau model gagal disiapkan: {e}")
    st.stop()

st.title("🌿 Klasifikasi Kualitas Udara Kota Kendari")
st.write("Prototipe penelitian menggunakan Decision Tree, Naive Bayes, Forward Chaining, dan Certainty Factor.")
st.warning("Kategori Rendah/Sedang/Tinggi dalam aplikasi ini adalah kategori relatif berdasarkan pembagian tertil PM2.5 pada dataset, bukan kategori ISPU resmi. Satuan dan periode rata-rata seluruh polutan perlu diverifikasi sebelum hasil digunakan untuk keputusan kesehatan.")

with st.sidebar:
    st.header("Tentang data")
    st.write(f"**Jumlah data:** {len(data):,} hari")
    st.write(f"**Rentang tanggal:** {data['date'].min().date()} – {data['date'].max().date()}")
    st.write("**Sumber:** data historis AQICN Kendari Mandonga yang disiapkan untuk proyek ini.")
    st.caption("Bobot CF adalah bobot awal prototipe dan belum divalidasi oleh pakar.")

tab_demo, tab_eval, tab_data, tab_method = st.tabs(["🔎 Coba Prediksi", "📊 Evaluasi Model", "🗃️ Dataset", "ℹ️ Metode & Batasan"])

with tab_demo:
    st.subheader("Masukkan nilai parameter polutan")
    st.caption("Nilai awal diisi dari contoh demo. Gunakan satuan dan skala yang sama dengan data sumber.")
    c1, c2, c3 = st.columns(3)
    defaults = {"PM10": 20.0, "CO": 1.5, "NO2": 25.0, "SO2": 3.0, "O3": 40.0}
    inputs = {}
    for i, f in enumerate(FEATURES):
        col = [c1, c2, c3][i % 3]
        low = float(data[f].min())
        high = float(data[f].max())
        val = min(max(defaults[f], low), high)
        inputs[f] = col.number_input(f, min_value=0.0, max_value=max(high * 2, 1.0), value=float(val), step=0.1, format="%.3f")
    if st.button("Analisis kualitas udara", type="primary", use_container_width=True):
        row = pd.DataFrame([inputs], columns=FEATURES)
        dt_pred = str(model_dt.predict(row)[0])
        nb_pred = str(model_nb.predict(row)[0])
        facts, active, cf_pred, cf_value, all_cf = run_rules(inputs, thresholds)
        st.markdown("### Hasil klasifikasi")
        a, b, c = st.columns(3)
        a.metric("Decision Tree", dt_pred)
        b.metric("Naive Bayes", nb_pred)
        c.metric("Forward Chaining + CF", cf_pred)
        if cf_pred != "Belum dapat ditentukan":
            st.metric("CF gabungan tertinggi", f"{cf_value:.0%}")
        else:
            st.info("Tidak ada aturan yang aktif. Sistem tidak memaksakan kesimpulan.")
        st.markdown("#### Fakta yang terbentuk")
        st.dataframe(pd.DataFrame([{"Parameter": k, "Nilai input": inputs[k], "Kategori relatif": v} for k, v in facts.items()]), hide_index=True, use_container_width=True)
        st.markdown("#### Aturan yang aktif")
        if active:
            st.dataframe(pd.DataFrame(active), hide_index=True, use_container_width=True)
        else:
            st.write("Tidak ada aturan yang aktif untuk kombinasi ini.")
        st.markdown("#### CF gabungan per kategori")
        st.dataframe(pd.DataFrame([{"Kategori": k, "CF": v, "CF (%)": f"{v:.1%}"} for k, v in all_cf.items()]), hide_index=True, use_container_width=True)
        st.caption("CF adalah nilai dukungan dari aturan prototipe, bukan probabilitas terkalibrasi atau pengukuran ISPU resmi.")

with tab_eval:
    st.subheader("Perbandingan model")
    eval_df = pd.DataFrame([{"Model": name, "Akurasi data uji": v["accuracy"], "CV 5-fold": v["cv"]} for name, v in metrics.items()])
    st.dataframe(eval_df.style.format({"Akurasi data uji": "{:.2%}", "CV 5-fold": "{:.2%}"}), hide_index=True, use_container_width=True)
    st.subheader("Hasil Cross-Validation Setiap Fold")
    st.subheader("Distribusi Kategori pada Setiap Fold")


    for name, hasil in metrics.items():
        st.write(f"**{name}**")
        
        st.write("Skor setiap fold:")
        fold_df = pd.DataFrame({
            "Fold": [1, 2, 3, 4, 5],
            "Akurasi": hasil["cv_scores"]
        })

        st.dataframe(
            fold_df.style.format({"Akurasi": "{:.2%}"}),
            hide_index=True,
            use_container_width=True
        )

        st.write(
            f"Rata-rata CV: {hasil['cv']:.2%}"
        )

    fold_info_df = pd.DataFrame(
        metrics["Decision Tree"]["fold_distribution"]
    )

    st.dataframe(
        fold_info_df,
        hide_index=True,
        use_container_width=True
    )    
    
    st.subheader("Perubahan Nilai Polutan Setiap Fold")

    fitur_df = pd.DataFrame(
        metrics["Decision Tree"]["fold_features"]
    )

    st.dataframe(
        fitur_df.style.format({
            "Rata-rata Latih": "{:.3f}",
            "Rata-rata Validasi": "{:.3f}",
            "Min Validasi": "{:.3f}",
            "Max Validasi": "{:.3f}"
        }),
        hide_index=True,
        use_container_width=True
    )

    
    for name, v in metrics.items():
        with st.expander(f"Detail evaluasi — {name}", expanded=(name == "Decision Tree")):
            report = pd.DataFrame(v["report"]).T
            st.dataframe(report.style.format(precision=3), use_container_width=True)
            cm = pd.DataFrame(v["matrix"], index=[f"Aktual {x}" for x in LABELS], columns=[f"Prediksi {x}" for x in LABELS])
            st.write("Confusion matrix")
            st.dataframe(cm, use_container_width=True)


with tab_data:
    st.subheader("Pratinjau Dataset Lengkap")

    # Pastikan data diurutkan berdasarkan tanggal
    data_tampil = data.sort_values("date").reset_index(drop=True)

    
    st.subheader("Pemeriksaan Kualitas Dataset")

    st.subheader("Pemeriksaan Kualitas Dataset")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Baris Awal",
        f"{ringkasan_dataset['jumlah_baris_awal']:,}"
    )

    col2.metric(
        "Baris Valid",
        f"{ringkasan_dataset['jumlah_baris_valid']:,}"
    )

    col3.metric(
        "Baris Dibuang",
        f"{ringkasan_dataset['jumlah_baris_dibuang']:,}"
    )

    st.caption(
        "Jumlah baris valid dihitung setelah konversi tipe data "
        "dan penghapusan baris dengan nilai yang tidak valid."
    )
    col1, col2, col3 = st.columns(3)

    col1.metric("Baris Awal", f"{jumlah_awal:,}")
    col2.metric("Baris Valid", f"{jumlah_valid:,}")
    col3.metric("Baris Dibuang", f"{jumlah_dibuang:,}")

    st.caption(
        "Baris valid adalah data setelah konversi tipe, "
        "pembersihan nilai kosong, dan pemeriksaan nilai tak hingga."
    )

    # Informasi jumlah data dan rentang tanggal
    col1, col2, col3 = st.columns(3)
    col1.metric("Jumlah Baris", f"{len(data_tampil):,}")
    col2.metric("Jumlah Kolom", f"{len(data_tampil.columns)}")
    col3.metric("Jumlah Parameter Polutan", "6")

    st.caption(
        f"Rentang tanggal: "
        f"{data_tampil['date'].min():%d-%m-%Y} sampai "
        f"{data_tampil['date'].max():%d-%m-%Y}"
    )

    # Tampilkan seluruh baris, bukan hanya 20 baris pertama
    st.dataframe(
        data_tampil,
        hide_index=True,
        use_container_width=True,
        height=500
    )

    st.download_button(
        "Unduh dataset CSV",
        data=data_tampil.to_csv(index=False).encode("utf-8"),
        file_name="dataset_kualitas_udara_kendari.csv",
        mime="text/csv"
    )

    st.subheader("Ringkasan Statistik Parameter")
    st.dataframe(
        data_tampil[FEATURES + ["PM2.5"]].describe().T,
        use_container_width=True
    )

with tab_method:
    st.subheader("Alur sistem")
    st.markdown("1. Data historis digabungkan berdasarkan tanggal.\n2. Label relatif dibentuk dari tiga kelompok nilai PM2.5.\n3. Decision Tree dan Gaussian Naive Bayes dilatih dan dibandingkan.\n4. Input pengguna diproses oleh dua model.\n5. Forward Chaining memeriksa delapan aturan IF–THEN dan menggabungkan CF untuk kesimpulan yang sama.")
    st.subheader("Etika, risiko, dan batasan")
    st.markdown("- Dataset berisi ringkasan historis dan satuan/periode rata-rata polutan belum diverifikasi sepenuhnya.\n- Kategori relatif tidak boleh disebut sebagai ISPU resmi atau dipakai untuk keputusan medis.\n- Kesalahan prediksi dapat menyesatkan; tampilkan batasan dan anjurkan pengguna memeriksa sumber pemantauan resmi.\n- Bobot CF adalah asumsi awal, bukan hasil konsultasi pakar.\n- Pengembangan selanjutnya perlu validasi pakar, pemeriksaan kualitas data, dan evaluasi berdasarkan pemisahan waktu.")
    st.markdown("**Kaitan SDGs:** SDG 3 (Kehidupan Sehat dan Sejahtera) dan SDG 11 (Kota dan Permukiman yang Berkelanjutan), sebagai dukungan informasi dan edukasi, bukan sistem peringatan resmi.")

st.divider()
st.caption("Proyek akademik Kecerdasan Buatan. Hasil bersifat eksploratif dan tidak menggantikan data resmi pemantauan kualitas udara.")
