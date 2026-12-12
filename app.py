
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from sklearn.base import clone
from sklearn.model_selection import TimeSeriesSplit
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)


# =========================================================
# 1. KONFIGURASI APLIKASI
# =========================================================

st.set_page_config(
    page_title="Klasifikasi Kualitas Udara Kendari",
    page_icon="🌿",
    layout="wide",
)

FEATURES = ["PM10", "CO", "NO2", "SO2", "O3"]
LABELS = ["Rendah", "Sedang", "Tinggi"]

DATA_PATH = (
    Path(__file__).parent
    / "data_kualitas_udara_kendari.csv"
)


# =========================================================
# 2. MEMUAT DAN MEMERIKSA DATASET
# =========================================================

@st.cache_data
def load_data():
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"File dataset tidak ditemukan: {DATA_PATH.name}"
        )

    df = pd.read_csv(DATA_PATH)

    required_columns = ["date", "PM2.5", *FEATURES]

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            "Kolom wajib tidak ditemukan: "
            + ", ".join(missing_columns)
        )

    # Gunakan kolom yang diperlukan aplikasi.
    df = df[required_columns].copy()
    jumlah_awal = len(df)

    # Konversi tanggal.
    df["date"] = pd.to_datetime(
        df["date"],
        errors="coerce",
    )

    # Konversi nilai polutan menjadi numerik.
    numeric_columns = ["PM2.5", *FEATURES]

    for col in numeric_columns:
        df[col] = pd.to_numeric(
            df[col],
            errors="coerce",
        )

    # Ubah nilai tak hingga menjadi nilai kosong.
    df = df.replace(
        [np.inf, -np.inf],
        np.nan,
    )

    # Hapus baris dengan tanggal atau nilai tidak valid.
    df = df.dropna(
        subset=required_columns
    ).copy()

    jumlah_valid = len(df)
    jumlah_dibuang = jumlah_awal - jumlah_valid

    if df.empty:
        raise ValueError(
            "Dataset kosong setelah proses pembersihan."
        )

    # Periksa tanggal duplikat.
    jumlah_duplikat = int(
        df["date"].duplicated().sum()
    )

    if jumlah_duplikat > 0:
        raise ValueError(
            f"Ditemukan {jumlah_duplikat} tanggal duplikat. "
            "Periksa dataset sumber sebelum melanjutkan."
        )

    # Urutkan data berdasarkan waktu.
    df = (
        df.sort_values("date")
        .reset_index(drop=True)
    )

    # Periksa nilai polutan negatif.
    if (df[numeric_columns] < 0).any().any():
        raise ValueError(
            "Dataset mengandung nilai polutan negatif."
        )

    # Ringkasan pemeriksaan dataset.
    ringkasan = {
        "jumlah_baris_awal": jumlah_awal,
        "jumlah_baris_valid": jumlah_valid,
        "jumlah_baris_dibuang": jumlah_dibuang,
        "jumlah_tanggal_duplikat": jumlah_duplikat,
    }

    return df, ringkasan


# =========================================================
# 3. MELATIH MODEL DAN MELAKUKAN EVALUASI
# =========================================================

@st.cache_resource
def train_models():
    df, ringkasan_dataset = load_data()

    df = (
        df.sort_values("date")
        .reset_index(drop=True)
    )

    # Pastikan data cukup untuk pembagian dan cross-validation.
    if len(df) < 10:
        raise ValueError(
            "Jumlah data terlalu sedikit untuk evaluasi model."
        )

    # Pembagian kronologis: 80% latih dan 20% uji.
    split_idx = int(len(df) * 0.80)

    train_df = df.iloc[:split_idx].copy()
    test_df = df.iloc[split_idx:].copy()

    if train_df.empty or test_df.empty:
        raise ValueError(
            "Data latih atau data uji kosong."
        )

    # Batas kategori PM2.5 dihitung dari data latih.
    batas_rendah = train_df["PM2.5"].quantile(1 / 3)
    batas_tinggi = train_df["PM2.5"].quantile(2 / 3)

    if batas_rendah >= batas_tinggi:
        raise ValueError(
            "Batas kategori PM2.5 tidak dapat dibentuk."
        )

    bins = [
        -np.inf,
        batas_rendah,
        batas_tinggi,
        np.inf,
    ]

    # Terapkan batas yang sama pada data latih dan data uji.
    train_df["Kategori"] = pd.cut(
        train_df["PM2.5"],
        bins=bins,
        labels=LABELS,
        include_lowest=True,
    )

    test_df["Kategori"] = pd.cut(
        test_df["PM2.5"],
        bins=bins,
        labels=LABELS,
        include_lowest=True,
    )

    if (
        train_df["Kategori"].isna().any()
        or test_df["Kategori"].isna().any()
    ):
        raise ValueError(
            "Terdapat label kategori kosong."
        )

    X_train = train_df[FEATURES]
    y_train = train_df["Kategori"]

    X_test = test_df[FEATURES]
    y_test = test_df["Kategori"]

    # Model klasifikasi.
    dt = DecisionTreeClassifier(
        max_depth=5,
        random_state=42,
    )

    nb = GaussianNB()

    dt.fit(X_train, y_train)
    nb.fit(X_train, y_train)

    # Cross-validation berdasarkan urutan waktu.
    cv = TimeSeriesSplit(n_splits=5)

    metrics = {}
    fold_features = []
    fold_distribution = []

    # -----------------------------------------------------
    # 3A. Ringkasan fitur pada setiap fold
    # -----------------------------------------------------

    for fold, (train_idx, val_idx) in enumerate(
        cv.split(X_train),
        start=1,
    ):
        X_fold_train = X_train.iloc[train_idx]
        X_fold_val = X_train.iloc[val_idx]

        for fitur in FEATURES:
            fold_features.append({
                "Fold": fold,
                "Polutan": fitur,
                "Rata-rata Latih": (
                    X_fold_train[fitur].mean()
                ),
                "Rata-rata Validasi": (
                    X_fold_val[fitur].mean()
                ),
                "Min Validasi": (
                    X_fold_val[fitur].min()
                ),
                "Max Validasi": (
                    X_fold_val[fitur].max()
                ),
            })

    # -----------------------------------------------------
    # 3B. Distribusi kategori setiap fold
    # -----------------------------------------------------

    for fold, (train_idx, val_idx) in enumerate(
        cv.split(X_train),
        start=1,
    ):
        fold_train = train_df.iloc[train_idx]
        fold_val = train_df.iloc[val_idx]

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
            np.inf,
        ]

        y_fold_train = pd.cut(
            fold_train["PM2.5"],
            bins=bins_fold,
            labels=LABELS,
            include_lowest=True,
        )

        y_fold_val = pd.cut(
            fold_val["PM2.5"],
            bins=bins_fold,
            labels=LABELS,
            include_lowest=True,
        )

        fold_distribution.append({
            "Fold": fold,
            "Latih Rendah": int(
                (y_fold_train == "Rendah").sum()
            ),
            "Latih Sedang": int(
                (y_fold_train == "Sedang").sum()
            ),
            "Latih Tinggi": int(
                (y_fold_train == "Tinggi").sum()
            ),
            "Validasi Rendah": int(
                (y_fold_val == "Rendah").sum()
            ),
            "Validasi Sedang": int(
                (y_fold_val == "Sedang").sum()
            ),
            "Validasi Tinggi": int(
                (y_fold_val == "Tinggi").sum()
            ),
        })

    # -----------------------------------------------------
    # 3C. Evaluasi Decision Tree dan Naive Bayes
    # -----------------------------------------------------

    for name, model in [
        ("Decision Tree", dt),
        ("Naive Bayes", nb),
    ]:
        # Evaluasi pada 20% data paling akhir.
        pred = model.predict(X_test)

        accuracy = accuracy_score(
            y_test,
            pred,
        )

        # Skor cross-validation.
        scores = []

        for fold, (train_idx, val_idx) in enumerate(
            cv.split(X_train),
            start=1,
        ):
            fold_train = train_df.iloc[train_idx]
            fold_val = train_df.iloc[val_idx]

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
                np.inf,
            ]

            y_fold_train = pd.cut(
                fold_train["PM2.5"],
                bins=bins_fold,
                labels=LABELS,
                include_lowest=True,
            )

            y_fold_val = pd.cut(
                fold_val["PM2.5"],
                bins=bins_fold,
                labels=LABELS,
                include_lowest=True,
            )

            if (
                y_fold_train.isna().any()
                or y_fold_val.isna().any()
            ):
                raise ValueError(
                    f"Ada label kosong pada fold {fold}."
                )

            model_fold = clone(model)

            model_fold.fit(
                fold_train[FEATURES],
                y_fold_train,
            )

            pred_fold = model_fold.predict(
                fold_val[FEATURES]
            )

            scores.append(
                accuracy_score(
                    y_fold_val,
                    pred_fold,
                )
            )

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
                zero_division=0,
            ),
            "matrix": confusion_matrix(
                y_test,
                pred,
                labels=LABELS,
            ),
        }

    # Batas kategori relatif untuk aturan FC.
    # Batas dihitung dari data latih, bukan seluruh dataset.
    thresholds = {
        fitur: {
            "rendah": X_train[fitur].quantile(1 / 3),
            "tinggi": X_train[fitur].quantile(2 / 3),
        }
        for fitur in FEATURES
    }

    # Gabungkan label untuk kebutuhan tampilan aplikasi.
    data_tampil = pd.concat(
        [train_df, test_df],
        ignore_index=True,
    )

    data_tampil = (
        data_tampil.sort_values("date")
        .reset_index(drop=True)
    )

    return (
        data_tampil,
        dt,
        nb,
        metrics,
        thresholds,
        ringkasan_dataset,
    )


# =========================================================
# 4. ATURAN FORWARD CHAINING DAN CERTAINTY FACTOR
# =========================================================

RULES = [
    (
        "R1",
        [("PM10", "tinggi"), ("NO2", "tinggi")],
        "Tinggi",
        0.80,
    ),
    (
        "R2",
        [("PM10", "tinggi"), ("SO2", "tinggi")],
        "Tinggi",
        0.75,
    ),
    (
        "R3",
        [("NO2", "tinggi"), ("CO", "tinggi")],
        "Tinggi",
        0.70,
    ),
    (
        "R4",
        [("PM10", "rendah"), ("NO2", "rendah")],
        "Rendah",
        0.80,
    ),
    (
        "R5",
        [("PM10", "rendah"), ("SO2", "rendah")],
        "Rendah",
        0.70,
    ),
    (
        "R6",
        [("CO", "rendah"), ("NO2", "rendah")],
        "Rendah",
        0.65,
    ),
    (
        "R7",
        [("PM10", "sedang"), ("NO2", "sedang")],
        "Sedang",
        0.65,
    ),
    (
        "R8",
        [("SO2", "sedang"), ("O3", "sedang")],
        "Sedang",
        0.60,
    ),
]


def run_rules(values, thresholds):
    facts = {}

    # Tentukan kategori relatif setiap parameter.
    for fitur in FEATURES:
        if values[fitur] <= thresholds[fitur]["rendah"]:
            facts[fitur] = "rendah"

        elif values[fitur] <= thresholds[fitur]["tinggi"]:
            facts[fitur] = "sedang"

        else:
            facts[fitur] = "tinggi"

    active = []
    combined = {
        label: 0.0
        for label in LABELS
    }

    # Periksa aturan IF-THEN.
    for code, conditions, conclusion, cf_rule in RULES:
        cocok = all(
            facts[fitur] == kategori
            for fitur, kategori in conditions
        )

        if cocok:
            active.append({
                "Aturan": code,
                "Kondisi": " DAN ".join(
                    f"{fitur} {kategori}"
                    for fitur, kategori in conditions
                ),
                "Kesimpulan": conclusion,
                "CF aturan": cf_rule,
            })

            # Kombinasi CF untuk kesimpulan yang sama.
            old = combined[conclusion]

            combined[conclusion] = (
                old + cf_rule * (1 - old)
            )

    if not active:
        return (
            facts,
            active,
            "Belum dapat ditentukan",
            0.0,
            combined,
        )

    # Pilih kesimpulan dengan CF terbesar.
    conclusion = max(
        LABELS,
        key=lambda label: combined[label],
    )

    return (
        facts,
        active,
        conclusion,
        combined[conclusion],
        combined,
    )


# =========================================================
# 5. MENYIAPKAN MODEL UNTUK APLIKASI
# =========================================================

try:
    (
        data,
        model_dt,
        model_nb,
        metrics,
        thresholds,
        ringkasan_dataset,
    ) = train_models()

except Exception as e:
    st.error(
        f"Data atau model gagal disiapkan: {e}"
    )
    st.stop()


# =========================================================
# 6. JUDUL DAN INFORMASI UMUM
# =========================================================

st.title("🌿 Klasifikasi Kualitas Udara Kota Kendari")

st.write(
    "Prototipe penelitian menggunakan Decision Tree, "
    "Naive Bayes, Forward Chaining, dan Certainty Factor."
)

st.warning(
    "Kategori Rendah, Sedang, dan Tinggi merupakan kategori "
    "relatif berdasarkan pembagian tertil PM2.5 pada data latih, "
    "bukan kategori ISPU resmi. Satuan dan periode rata-rata "
    "polutan perlu diverifikasi sebelum hasil digunakan untuk "
    "keputusan kesehatan."
)

with st.sidebar:
    st.header("Tentang Data")

    st.write(
        f"**Jumlah data:** {len(data):,} hari"
    )

    st.write(
        f"**Rentang tanggal:** "
        f"{data['date'].min().date()} – "
        f"{data['date'].max().date()}"
    )

    st.write(
        "**Sumber:** data historis AQICN "
        "Kendari Mandonga yang disiapkan untuk proyek ini."
    )

    st.caption(
        "Bobot Certainty Factor merupakan bobot awal prototipe "
        "dan belum divalidasi oleh pakar."
    )


# =========================================================
# 7. NAVIGASI TAB
# =========================================================

tab_demo, tab_eval, tab_data, tab_method = st.tabs([
    "🔎 Coba Prediksi",
    "📊 Evaluasi Model",
    "🗃️ Dataset",
    "ℹ️ Metode & Batasan",
])


# =========================================================
# 8. TAB COBA PREDIKSI
# =========================================================

with tab_demo:
    st.subheader("Masukkan Nilai Parameter Polutan")

    st.caption(
        "Nilai awal merupakan contoh demonstrasi. "
        "Gunakan satuan dan skala yang sama dengan data sumber."
    )

    c1, c2, c3 = st.columns(3)

    defaults = {
        "PM10": 20.0,
        "CO": 1.5,
        "NO2": 25.0,
        "SO2": 3.0,
        "O3": 40.0,
    }

    inputs = {}

    for i, fitur in enumerate(FEATURES):
        col = [c1, c2, c3][i % 3]

        nilai_min = float(data[fitur].min())
        nilai_max = float(data[fitur].max())

        nilai_awal = min(
            max(defaults[fitur], nilai_min),
            nilai_max,
        )

        inputs[fitur] = col.number_input(
            fitur,
            min_value=0.0,
            max_value=max(nilai_max * 2, 1.0),
            value=float(nilai_awal),
            step=0.1,
            format="%.3f",
        )

    if st.button(
        "Analisis Kualitas Udara",
        type="primary",
        use_container_width=True,
    ):
        row = pd.DataFrame(
            [inputs],
            columns=FEATURES,
        )

        # Prediksi menggunakan kedua model ML.
        dt_pred = str(
            model_dt.predict(row)[0]
        )

        nb_pred = str(
            model_nb.predict(row)[0]
        )

        # Prediksi berbasis aturan FC dan CF.
        (
            facts,
            active,
            cf_pred,
            cf_value,
            all_cf,
        ) = run_rules(inputs, thresholds)

        st.markdown("### Hasil Klasifikasi")

        a, b, c = st.columns(3)

        a.metric(
            "Decision Tree",
            dt_pred,
        )

        b.metric(
            "Naive Bayes",
            nb_pred,
        )

        c.metric(
            "Forward Chaining + CF",
            cf_pred,
        )

        if cf_pred != "Belum dapat ditentukan":
            st.metric(
                "CF Gabungan Tertinggi",
                f"{cf_value:.1%}",
            )
        else:
            st.info(
                "Tidak ada aturan yang aktif. "
                "Sistem tidak memaksakan kesimpulan."
            )

        # Fakta yang terbentuk.
        st.markdown("#### Fakta yang Terbentuk")

        fakta_df = pd.DataFrame([
            {
                "Parameter": fitur,
                "Nilai Input": inputs[fitur],
                "Kategori Relatif": kategori,
            }
            for fitur, kategori in facts.items()
        ])

        st.dataframe(
            fakta_df,
            hide_index=True,
            use_container_width=True,
        )

        # Aturan aktif.
        st.markdown("#### Aturan yang Aktif")

        if active:
            st.dataframe(
                pd.DataFrame(active),
                hide_index=True,
                use_container_width=True,
            )
        else:
            st.write(
                "Tidak ada aturan yang aktif "
                "untuk kombinasi nilai ini."
            )

        # CF per kategori.
        st.markdown("#### CF Gabungan per Kategori")

        cf_df = pd.DataFrame([
            {
                "Kategori": label,
                "CF": nilai,
                "CF (%)": f"{nilai:.1%}",
            }
            for label, nilai in all_cf.items()
        ])

        st.dataframe(
            cf_df,
            hide_index=True,
            use_container_width=True,
        )

        st.caption(
            "Nilai CF menunjukkan dukungan dari aturan prototipe, "
            "bukan probabilitas terkalibrasi atau pengukuran "
            "ISPU resmi."
        )


# =========================================================
# 9. TAB EVALUASI MODEL
# =========================================================

with tab_eval:
    st.subheader("Perbandingan Model")

    eval_df = pd.DataFrame([
        {
            "Model": name,
            "Akurasi Data Uji": hasil["accuracy"],
            "Rata-rata CV 5-Fold": hasil["cv"],
        }
        for name, hasil in metrics.items()
    ])

    st.dataframe(
        eval_df.style.format({
            "Akurasi Data Uji": "{:.2%}",
            "Rata-rata CV 5-Fold": "{:.2%}",
        }),
        hide_index=True,
        use_container_width=True,
    )

    # Skor cross-validation.
    st.subheader("Hasil Cross-Validation 5-Fold")

    for name, hasil in metrics.items():
        st.write(f"**{name}**")

        fold_df = pd.DataFrame({
            "Fold": range(
                1,
                len(hasil["cv_scores"]) + 1,
            ),
            "Akurasi": hasil["cv_scores"],
        })

        st.dataframe(
            fold_df.style.format({
                "Akurasi": "{:.2%}",
            }),
            hide_index=True,
            use_container_width=True,
        )

        st.caption(
            f"Rata-rata akurasi cross-validation: "
            f"{hasil['cv']:.2%}"
        )

    # Distribusi kategori.
    st.subheader(
        "Distribusi Kategori pada Setiap Fold"
    )

    fold_info_df = pd.DataFrame(
        metrics["Decision Tree"]["fold_distribution"]
    )

    st.dataframe(
        fold_info_df,
        hide_index=True,
        use_container_width=True,
    )

    # Perubahan nilai fitur.
    st.subheader(
        "Perubahan Nilai Polutan pada Setiap Fold"
    )

    fitur_df = pd.DataFrame(
        metrics["Decision Tree"]["fold_features"]
    )

    st.dataframe(
        fitur_df.style.format({
            "Rata-rata Latih": "{:.3f}",
            "Rata-rata Validasi": "{:.3f}",
            "Min Validasi": "{:.3f}",
            "Max Validasi": "{:.3f}",
        }),
        hide_index=True,
        use_container_width=True,
    )

    # Classification report dan confusion matrix.
    st.subheader("Detail Evaluasi Model")

    for name, hasil in metrics.items():
        with st.expander(
            f"Evaluasi {name}",
            expanded=(name == "Decision Tree"),
        ):
            st.write("**Classification Report**")

            report_df = pd.DataFrame(
                hasil["report"]
            ).T

            st.dataframe(
                report_df.style.format(precision=3),
                use_container_width=True,
            )

            st.write("**Confusion Matrix**")

            cm_df = pd.DataFrame(
                hasil["matrix"],
                index=[
                    f"Aktual {label}"
                    for label in LABELS
                ],
                columns=[
                    f"Prediksi {label}"
                    for label in LABELS
                ],
            )

            st.dataframe(
                cm_df,
                use_container_width=True,
            )


# =========================================================
# 10. TAB DATASET
# =========================================================

with tab_data:
    data_tampil = (
        data.sort_values("date")
        .reset_index(drop=True)
    )

    st.subheader("Pemeriksaan Kualitas Dataset")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Baris Awal",
        f"{ringkasan_dataset['jumlah_baris_awal']:,}",
    )

    col2.metric(
        "Baris Valid",
        f"{ringkasan_dataset['jumlah_baris_valid']:,}",
    )

    col3.metric(
        "Baris Dibuang",
        f"{ringkasan_dataset['jumlah_baris_dibuang']:,}",
    )

    st.caption(
        "Baris valid adalah data yang lolos pemeriksaan tanggal "
        "dan nilai polutan. Baris yang tidak valid akan dibuang."
    )

    st.subheader("Informasi Dataset")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Jumlah Baris",
        f"{len(data_tampil):,}",
    )

    col2.metric(
        "Jumlah Kolom",
        f"{len(data_tampil.columns)}",
    )

    col3.metric(
        "Jumlah Parameter Polutan",
        "6",
    )

    st.caption(
        f"Rentang tanggal: "
        f"{data_tampil['date'].min():%d-%m-%Y} sampai "
        f"{data_tampil['date'].max():%d-%m-%Y}"
    )

    st.subheader("Data Lengkap")

    st.dataframe(
        data_tampil,
        hide_index=True,
        use_container_width=True,
        height=500,
    )

    st.download_button(
        label="Unduh Dataset CSV",
        data=data_tampil.to_csv(
            index=False
        ).encode("utf-8"),
        file_name="dataset_kualitas_udara_kendari.csv",
        mime="text/csv",
    )

    st.subheader("Ringkasan Statistik Parameter")

    statistik = data_tampil[
        FEATURES + ["PM2.5"]
    ].describe().T

    st.dataframe(
        statistik,
        use_container_width=True,
    )


# =========================================================
# 11. TAB METODE DAN BATASAN
# =========================================================

with tab_method:
    st.subheader("Alur Sistem")

    st.markdown(
        """
        1. Data historis kualitas udara digabungkan berdasarkan tanggal.
        2. Data diperiksa dan diurutkan secara kronologis.
        3. Kategori relatif dibentuk dari tertil nilai PM2.5 pada data latih.
        4. Data dibagi menjadi 80% data latih dan 20% data uji berdasarkan waktu.
        5. Decision Tree dan Gaussian Naive Bayes dilatih dan dievaluasi.
        6. Cross-validation menggunakan TimeSeriesSplit dengan lima fold.
        7. Input pengguna diproses oleh kedua model klasifikasi.
        8. Forward Chaining memeriksa delapan aturan IF–THEN.
        9. Certainty Factor menggabungkan dukungan aturan yang menghasilkan
           kesimpulan kategori yang sama.
        """
    )

    st.subheader("Etika, Risiko, dan Batasan")

    st.markdown(
        """
        - Dataset berisi ringkasan historis; satuan dan periode rata-rata
          polutan belum diverifikasi sepenuhnya.
        - Kategori relatif bukan kategori ISPU resmi.
        - Hasil prediksi tidak boleh digunakan sebagai pengganti informasi
          resmi atau sebagai dasar keputusan medis.
        - Bobot Certainty Factor merupakan asumsi awal dan belum divalidasi
          oleh pakar.
        - Forward Chaining dan Certainty Factor menghasilkan kesimpulan
          berbasis aturan secara terpisah dari prediksi model ML.
        - Evaluasi berdasarkan urutan waktu digunakan untuk mengurangi
          risiko penggunaan informasi masa depan dalam pelatihan.
        - Pengembangan berikutnya memerlukan pemeriksaan kualitas data,
          validasi pakar, dan evaluasi lanjutan.
        """
    )

    st.subheader("Kaitan dengan SDGs")

    st.markdown(
        """
        **SDG 3 — Kehidupan Sehat dan Sejahtera:** mendukung edukasi
        mengenai kualitas udara.

        **SDG 11 — Kota dan Permukiman yang Berkelanjutan:** mendukung
        penyediaan informasi historis kualitas udara untuk pembelajaran
        dan eksplorasi data.
        """
    )


# =========================================================
# 12. CATATAN KAKI
# =========================================================

st.divider()

st.caption(
    "Proyek akademik Kecerdasan Buatan. Hasil bersifat eksploratif "
    "dan tidak menggantikan data resmi pemantauan kualitas udara."
)
