from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier

# ============================================================
# KONFIGURASI APLIKASI
# ============================================================
st.set_page_config(
    page_title="Klasifikasi Kualitas Udara Kota Kendari",
    page_icon="🌫️",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent
DATA_FILENAME = "data_kualitas_udara_kendari.csv"
DATA_FILE = BASE_DIR / DATA_FILENAME
OWNER = "tisyaraisa31-byte"
REPO = "klasifikasi-kualitas-udara-kendari"
# Nama alternatif dipakai hanya untuk membantu menemukan file jika pengguna
# mengunggah file bersih dengan nama versi sebelumnya.
DATA_FILENAMES = [
    DATA_FILENAME,
    "data_kualitas_udara_kendari_bersih_final.csv",
    "data_kualitas_udara_kendari_bersih.csv",
]
DATE_COL = "date"
TARGET_COL = "PM2.5"
POLLUTANTS = ["PM2.5", "PM10", "CO", "NO2", "SO2", "O3"]
FEATURES = ["PM10", "CO", "NO2", "SO2", "O3"]
CLASS_NAMES = ["Rendah", "Sedang", "Tinggi"]

# Warna tema navy-krem-oranye.
NAVY = "#142B4A"
CREAM = "#F5EBD7"
ORANGE = "#F29B38"
BLUE = "#4C78A8"

st.markdown(
    f"""
    <style>
      .stApp {{ background: #FAF8F2; }}
      h1, h2, h3 {{ color: {NAVY}; }}
      div[data-testid="stMetric"] {{
        background: #FFFFFF; border: 1px solid #E7DFD0;
        padding: 14px; border-radius: 12px;
      }}
      div[data-testid="stAlert"] {{ border-radius: 10px; }}
      .small-note {{ color: #596579; font-size: 0.91rem; }}
      .section-chip {{ color: {NAVY}; background: {CREAM}; padding: 4px 9px;
        border-radius: 8px; font-weight: 600; display: inline-block; }}
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# PEMBACAAN DAN VALIDASI DATA
# ============================================================
def find_local_dataset() -> Path | None:
    """Cari CSV di root dan subfolder umum agar unggahan bersarang tetap terdeteksi."""
    # Utamakan nama dan lokasi yang direkomendasikan: file CSV di samping app.py.
    for filename in DATA_FILENAMES:
        candidate = BASE_DIR / filename
        if candidate.is_file():
            return candidate

    # Lokasi umum jika CSV tanpa sengaja diunggah ke subfolder.
    for folder_name in ("data", "dataset", "datasets"):
        folder = BASE_DIR / folder_name
        if folder.is_dir():
            for filename in DATA_FILENAMES:
                candidate = folder / filename
                if candidate.is_file():
                    return candidate

    # Pemulihan tambahan: cari di subfolder repo, tidak masuk ke .git/.venv.
    ignored = {".git", ".venv", "venv", "__pycache__", ".streamlit"}
    matches = []
    for candidate in BASE_DIR.rglob("*.csv"):
        if any(part in ignored for part in candidate.parts):
            continue
        if candidate.name in DATA_FILENAMES:
            matches.append(candidate)
    if matches:
        matches.sort(key=lambda x: (DATA_FILENAMES.index(x.name), len(x.parts), str(x)))
        return matches[0]
    return None


@st.cache_data(show_spinner=False)
def load_dataset() -> tuple[pd.DataFrame, str]:
    """Baca CSV lokal terlebih dahulu; jika tak ada, coba beberapa URL GitHub Raw."""
    local_path = find_local_dataset()
    errors = []

    if local_path is not None:
        df = pd.read_csv(local_path)
        source = f"File repositori: {local_path.relative_to(BASE_DIR)}"
    else:
        # Coba branch dan folder umum untuk menghindari 404 akibat path/branch.
        urls = []
        for branch in ("main", "master"):
            for filename in DATA_FILENAMES:
                urls.append(f"https://raw.githubusercontent.com/{OWNER}/{REPO}/{branch}/{filename}")
                for folder in ("data", "dataset", "datasets"):
                    urls.append(f"https://raw.githubusercontent.com/{OWNER}/{REPO}/{branch}/{folder}/{filename}")
        df = None
        source = "GitHub Raw"
        for url in urls:
            try:
                df = pd.read_csv(url)
                source = f"GitHub Raw: {url.rsplit('/', 1)[-1]}"
                break
            except Exception as exc:
                errors.append(f"{url}: {exc}")
        if df is None:
            raise FileNotFoundError(
                "Dataset CSV tidak ditemukan. Letakkan file bernama "
                f"'{DATA_FILENAME}' di folder yang sama dengan app.py pada repositori GitHub. "
                "Pastikan file sudah di-commit ke branch yang dipakai Streamlit. "
                "Pencarian otomatis juga sudah mencoba subfolder data/dataset dan branch main/master. "
                "Periksa nama file, lokasi, dan branch GitHub; 404 berarti URL yang dicoba tidak menemukan file."
            )

    required = [DATE_COL] + POLLUTANTS
    missing_columns = [col for col in required if col not in df.columns]
    if missing_columns:
        raise ValueError("Kolom wajib tidak ditemukan: " + ", ".join(missing_columns))

    df = df[required].copy()
    df[DATE_COL] = pd.to_datetime(df[DATE_COL], errors="coerce")
    for col in POLLUTANTS:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df, source


def prepare_model_data(raw: pd.DataFrame) -> tuple[pd.DataFrame, int, int]:
    """Pilih baris yang memiliki tanggal dan nilai polutan valid untuk pemodelan."""
    valid = raw[DATE_COL].notna() & raw[POLLUTANTS].notna().all(axis=1)
    nonnegative = (raw[POLLUTANTS] >= 0).all(axis=1)
    valid = valid & nonnegative
    excluded = int((~valid).sum())
    usable = raw.loc[valid].copy()
    duplicate_dates = int(usable[DATE_COL].duplicated(keep=False).sum())
    usable = usable.sort_values(DATE_COL).reset_index(drop=True)
    return usable, excluded, duplicate_dates


def make_categories(values: pd.Series | np.ndarray, q1: float, q2: float) -> np.ndarray:
    """Bentuk kategori relatif berdasarkan dua batas kuantil dari data latih."""
    arr = np.asarray(values, dtype=float)
    return np.where(arr <= q1, "Rendah", np.where(arr <= q2, "Sedang", "Tinggi"))


def model_factories() -> dict[str, Any]:
    return {
        "Decision Tree": lambda: DecisionTreeClassifier(max_depth=5, random_state=42),
        "Naive Bayes": lambda: GaussianNB(),
    }


@st.cache_data(show_spinner="Menghitung evaluasi model dan validasi silang...")
def evaluate_models(df: pd.DataFrame) -> dict[str, Any]:
    """Evaluasi temporal 80/20 dan TimeSeriesSplit dengan batas label khusus per fold."""
    if len(df) < 30:
        raise ValueError("Data valid terlalu sedikit untuk evaluasi temporal yang stabil.")

    ordered = df.sort_values(DATE_COL).reset_index(drop=True)
    X = ordered[FEATURES].astype(float)
    pm25 = ordered[TARGET_COL].astype(float).to_numpy()
    split_idx = int(len(ordered) * 0.80)
    split_idx = max(2, min(split_idx, len(ordered) - 1))

    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train_pm25, y_test_pm25 = pm25[:split_idx], pm25[split_idx:]
    q1, q2 = np.quantile(y_train_pm25, [1 / 3, 2 / 3])
    if q1 >= q2:
        raise ValueError("Batas kategori PM2.5 sama; distribusi target perlu diperiksa.")

    y_train = make_categories(y_train_pm25, q1, q2)
    y_test = make_categories(y_test_pm25, q1, q2)

    summary_rows = []
    reports: dict[str, pd.DataFrame] = {}
    matrices: dict[str, pd.DataFrame] = {}
    predictions: dict[str, np.ndarray] = {}
    fitted_test_models: dict[str, Any] = {}
    factories = model_factories()

    for name, factory in factories.items():
        model = factory()
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        fitted_test_models[name] = model
        predictions[name] = pred

        summary_rows.append(
            {
                "Model": name,
                "Akurasi": accuracy_score(y_test, pred),
                "Precision macro": precision_score(y_test, pred, labels=CLASS_NAMES, average="macro", zero_division=0),
                "Recall macro": recall_score(y_test, pred, labels=CLASS_NAMES, average="macro", zero_division=0),
                "F1 macro": f1_score(y_test, pred, labels=CLASS_NAMES, average="macro", zero_division=0),
                "F1 weighted": f1_score(y_test, pred, labels=CLASS_NAMES, average="weighted", zero_division=0),
            }
        )

        report = classification_report(
            y_test,
            pred,
            labels=CLASS_NAMES,
            output_dict=True,
            zero_division=0,
        )
        reports[name] = pd.DataFrame(report).T
        cm = confusion_matrix(y_test, pred, labels=CLASS_NAMES)
        matrices[name] = pd.DataFrame(cm, index=CLASS_NAMES, columns=CLASS_NAMES)

    # Cross-validation: batas kuantil dihitung hanya dari bagian latih pada setiap fold.
    n_splits = 5 if len(ordered) >= 60 else max(2, min(3, len(ordered) // 10))
    splitter = TimeSeriesSplit(n_splits=n_splits)
    cv_rows = []
    pm25_series = ordered[TARGET_COL].astype(float).to_numpy()

    for fold_no, (tr_idx, val_idx) in enumerate(splitter.split(ordered), start=1):
        fold_train_pm25 = pm25_series[tr_idx]
        fold_q1, fold_q2 = np.quantile(fold_train_pm25, [1 / 3, 2 / 3])
        if fold_q1 >= fold_q2:
            continue
        y_fold_train = make_categories(fold_train_pm25, fold_q1, fold_q2)
        y_fold_val = make_categories(pm25_series[val_idx], fold_q1, fold_q2)
        X_fold_train = X.iloc[tr_idx]
        X_fold_val = X.iloc[val_idx]

        for name, factory in factories.items():
            fold_model = factory()
            fold_model.fit(X_fold_train, y_fold_train)
            fold_pred = fold_model.predict(X_fold_val)
            cv_rows.append(
                {
                    "Fold": fold_no,
                    "Model": name,
                    "Akurasi": accuracy_score(y_fold_val, fold_pred),
                    "F1 macro": f1_score(y_fold_val, fold_pred, labels=CLASS_NAMES, average="macro", zero_division=0),
                }
            )

    cv_df = pd.DataFrame(cv_rows)
    if not cv_df.empty:
        cv_summary = (
            cv_df.groupby("Model", as_index=False)
            .agg(
                **{
                    "Rata-rata akurasi CV": ("Akurasi", "mean"),
                    "SD akurasi CV": ("Akurasi", "std"),
                    "Rata-rata F1 macro CV": ("F1 macro", "mean"),
                }
            )
        )
    else:
        cv_summary = pd.DataFrame(columns=["Model", "Rata-rata akurasi CV", "SD akurasi CV", "Rata-rata F1 macro CV"])

    feature_importance = pd.DataFrame()
    tree_model = fitted_test_models["Decision Tree"]
    if hasattr(tree_model, "feature_importances_"):
        feature_importance = pd.DataFrame(
            {"Fitur": FEATURES, "Importance": tree_model.feature_importances_}
        ).sort_values("Importance", ascending=False)

    return {
        "metrics": pd.DataFrame(summary_rows),
        "reports": reports,
        "matrices": matrices,
        "predictions": predictions,
        "y_test": y_test,
        "test_dates": ordered[DATE_COL].iloc[split_idx:].reset_index(drop=True),
        "cv_folds": cv_df,
        "cv_summary": cv_summary,
        "feature_importance": feature_importance,
        "train_rows": split_idx,
        "test_rows": len(ordered) - split_idx,
        "q1_train": float(q1),
        "q2_train": float(q2),
        "test_start": ordered[DATE_COL].iloc[split_idx],
        "test_end": ordered[DATE_COL].iloc[-1],
    }


@st.cache_resource(show_spinner="Menyiapkan model klasifikasi interaktif...")
def train_final_models(df: pd.DataFrame) -> tuple[dict[str, Any], float, float]:
    """Latih model deployment pada seluruh data yang tersedia."""
    ordered = df.sort_values(DATE_COL).reset_index(drop=True)
    pm25 = ordered[TARGET_COL].astype(float).to_numpy()
    q1, q2 = np.quantile(pm25, [1 / 3, 2 / 3])
    if q1 >= q2:
        raise ValueError("Batas kategori PM2.5 sama; distribusi target perlu diperiksa.")
    y = make_categories(pm25, q1, q2)
    X = ordered[FEATURES].astype(float)
    models = {}
    for name, factory in model_factories().items():
        model = factory()
        model.fit(X, y)
        models[name] = model
    return models, float(q1), float(q2)


# ============================================================
# FORWARD CHAINING + CERTAINTY FACTOR
# Catatan: ambang dan bobot adalah prototipe proyek, bukan standar resmi.
# ============================================================
def get_rules() -> list[dict[str, Any]]:
    return [
        {
            "ID": "R1", "Kategori": "Tinggi", "CF": 0.80,
            "Kondisi": "PM10 ≥ 35 AND NO2 ≥ 50 AND SO2 ≥ 10",
            "check": lambda x: x["PM10"] >= 35 and x["NO2"] >= 50 and x["SO2"] >= 10,
        },
        {
            "ID": "R2", "Kategori": "Tinggi", "CF": 0.75,
            "Kondisi": "PM10 ≥ 35 AND NO2 ≥ 50 AND O3 ≥ 60",
            "check": lambda x: x["PM10"] >= 35 and x["NO2"] >= 50 and x["O3"] >= 60,
        },
        {
            "ID": "R3", "Kategori": "Tinggi", "CF": 0.70,
            "Kondisi": "PM10 ≥ 45 AND CO ≥ 2.5 AND NO2 ≥ 60 AND O3 ≤ 50",
            "check": lambda x: x["PM10"] >= 45 and x["CO"] >= 2.5 and x["NO2"] >= 60 and x["O3"] <= 50,
        },
        {
            "ID": "R4", "Kategori": "Rendah", "CF": 0.80,
            "Kondisi": "PM10 ≤ 10 AND CO ≤ 1 AND NO2 ≤ 20",
            "check": lambda x: x["PM10"] <= 10 and x["CO"] <= 1 and x["NO2"] <= 20,
        },
        {
            "ID": "R5", "Kategori": "Rendah", "CF": 0.75,
            "Kondisi": "PM10 ≤ 10 AND SO2 ≤ 3 AND O3 ≤ 30",
            "check": lambda x: x["PM10"] <= 10 and x["SO2"] <= 3 and x["O3"] <= 30,
        },
        {
            "ID": "R6", "Kategori": "Rendah", "CF": 0.58,
            "Kondisi": "PM10 ≤ 10 AND CO ≤ 1 AND SO2 ≤ 3",
            "check": lambda x: x["PM10"] <= 10 and x["CO"] <= 1 and x["SO2"] <= 3,
        },
        {
            "ID": "R7", "Kategori": "Sedang", "CF": 0.70,
            "Kondisi": "15 ≤ PM10 ≤ 30 AND CO ≤ 2 AND NO2 ≤ 40 AND SO2 ≤ 4",
            "check": lambda x: 15 <= x["PM10"] <= 30 and x["CO"] <= 2 and x["NO2"] <= 40 and x["SO2"] <= 4,
        },
        {
            "ID": "R8", "Kategori": "Sedang", "CF": 0.5333333333333333,
            "Kondisi": "15 ≤ PM10 ≤ 30 AND NO2 ≤ 40 AND 30 ≤ O3 ≤ 55",
            "check": lambda x: 15 <= x["PM10"] <= 30 and x["NO2"] <= 40 and 30 <= x["O3"] <= 55,
        },
    ]


def combine_cf(values: list[float]) -> float:
    result = 0.0
    for value in values:
        result = result + value * (1.0 - result)
    return float(result)


def forward_chain(input_values: dict[str, float]) -> dict[str, Any]:
    fired = [rule for rule in get_rules() if rule["check"](input_values)]
    if not fired:
        return {"conclusion": None, "cf": 0.0, "fired": [], "grouped": {}}

    grouped: dict[str, list[dict[str, Any]]] = {}
    for rule in fired:
        grouped.setdefault(rule["Kategori"], []).append(rule)
    certainty = {label: combine_cf([r["CF"] for r in rs]) for label, rs in grouped.items()}
    conclusion = max(certainty, key=certainty.get)
    return {"conclusion": conclusion, "cf": certainty[conclusion], "fired": fired, "grouped": certainty}


def format_percent(value: float) -> str:
    return f"{value * 100:.2f}%".replace(".", ",")


# ============================================================
# APLIKASI UTAMA
# ============================================================
st.title("🌫️ Klasifikasi Kualitas Udara Kota Kendari")
st.caption("Decision Tree · Gaussian Naive Bayes · Forward Chaining · Certainty Factor")
st.write(
    "Aplikasi ini membandingkan dua model machine learning dan menyediakan prototipe penalaran berbasis aturan. "
    "Kategori PM2.5 pada model ML bersifat **relatif terhadap distribusi dataset**, bukan kategori ISPU resmi."
)

try:
    raw_df, data_source = load_dataset()
except Exception as exc:
    st.error(f"Dataset tidak dapat dibaca: {exc}")
    st.info("Pastikan `data_kualitas_udara_kendari.csv` berada di folder yang sama dengan `app.py` pada GitHub.")
    st.stop()

usable_df, excluded_invalid, duplicate_dates = prepare_model_data(raw_df)
if usable_df.empty:
    st.error("Tidak ada baris valid untuk menjalankan aplikasi.")
    st.stop()

if excluded_invalid:
    st.warning(f"{excluded_invalid} baris tidak digunakan untuk pemodelan karena tanggal/nilai kosong atau nilai polutan negatif.")
if duplicate_dates:
    st.warning(f"Terdapat {duplicate_dates} baris dengan tanggal duplikat. Periksa sumber data sebelum menarik kesimpulan.")

flatline_mask = usable_df[POLLUTANTS].eq(usable_df[POLLUTANTS].shift(1)).all(axis=1)
flatline_rows = int(flatline_mask.sum())
if flatline_rows:
    st.warning(
        f"Terdeteksi {flatline_rows} baris yang memiliki keenam nilai polutan identik dengan baris sebelumnya. "
        "Periksa data sumber; nilai identik belum tentu salah."
    )

if len(usable_df) < 30:
    st.error("Dataset harus berisi setidaknya 30 baris valid untuk analisis ini.")
    st.stop()

with st.sidebar:
    st.header("Ringkasan dataset")
    st.metric("Baris yang digunakan", f"{len(usable_df):,}".replace(",", "."))
    st.metric("Parameter polutan", len(POLLUTANTS))
    st.caption(f"Periode: {usable_df[DATE_COL].min():%d-%m-%Y} – {usable_df[DATE_COL].max():%d-%m-%Y}")
    st.caption(data_source)
    st.divider()
    st.caption("Kategori model dihitung dari kuantil PM2.5 data latih; bukan ISPU resmi.")

try:
    analysis = evaluate_models(usable_df)
    final_models, final_q1, final_q2 = train_final_models(usable_df)
except Exception as exc:
    st.error(f"Model belum dapat dilatih: {exc}")
    st.stop()

# Tab aplikasi
(tab_predict, tab_evaluate, tab_dataset, tab_methods) = st.tabs(
    ["🔎 Coba Klasifikasi", "📊 Evaluasi Model", "🗂️ Dataset", "📘 Metode & Batasan"]
)

# ------------------------------
# TAB 1: COBA KLASIFIKASI
# ------------------------------
with tab_predict:
    st.subheader("Coba klasifikasi dari nilai polutan")
    st.write("Masukkan lima parameter masukan. PM2.5 menjadi target pembentukan kategori, sehingga tidak dimasukkan sebagai fitur input model.")

    median_values = usable_df[FEATURES].median()
    with st.form("prediction_form"):
        c1, c2, c3 = st.columns(3)
        input_values: dict[str, float] = {}
        control_cols = [c1, c2, c3, c1, c2]
        for i, feature in enumerate(FEATURES):
            with control_cols[i]:
                input_values[feature] = st.number_input(
                    feature,
                    min_value=0.0,
                    value=float(round(median_values[feature], 3)),
                    step=0.1,
                    format="%.3f",
                    help=f"Nilai {feature} dalam satuan yang tercatat pada dataset. Satuan/averaging period perlu diverifikasi dari sumber.",
                    key=f"input_{feature}",
                )
        submitted = st.form_submit_button("Jalankan Klasifikasi", type="primary", use_container_width=True)

    if submitted:
        input_df = pd.DataFrame([[input_values[f] for f in FEATURES]], columns=FEATURES)
        pred_cols = st.columns(2)
        for col, model_name in zip(pred_cols, ["Decision Tree", "Naive Bayes"]):
            model = final_models[model_name]
            pred_label = str(model.predict(input_df)[0])
            with col:
                st.markdown(f"#### {model_name}")
                st.metric("Kategori relatif", pred_label)
                if hasattr(model, "predict_proba"):
                    prob = float(np.max(model.predict_proba(input_df)[0]))
                    st.caption(f"Probabilitas kelas tertinggi menurut model: {format_percent(prob)} (bukan jaminan kebenaran klasifikasi).")

        st.divider()
        st.markdown("#### Forward Chaining + Certainty Factor")
        rule_result = forward_chain(input_values)
        if not rule_result["fired"]:
            st.info("Tidak ada aturan IF–THEN yang cocok dengan input ini, sehingga sistem aturan tidak memberikan kesimpulan.")
        else:
            result_cols = st.columns(2)
            result_cols[0].metric("Kesimpulan aturan", rule_result["conclusion"])
            result_cols[1].metric("Certainty Factor gabungan", f"{rule_result['cf']:.3f}".replace(".", ","))
            fired_df = pd.DataFrame(
                [{"Aturan": r["ID"], "Kesimpulan": r["Kategori"], "CF aturan": r["CF"], "Kondisi IF–THEN": r["Kondisi"]} for r in rule_result["fired"]]
            )
            st.write("Aturan yang aktif:")
            st.dataframe(fired_df, hide_index=True, use_container_width=True)
        st.caption("Ambang dan bobot CF adalah asumsi prototipe untuk demonstrasi; belum divalidasi pakar dan bukan alat diagnosis atau penetapan ISPU resmi.")

# ------------------------------
# TAB 2: EVALUASI MODEL
# ------------------------------
with tab_evaluate:
    st.subheader("Evaluasi data uji")
    st.caption(
        f"Pembagian kronologis: {analysis['train_rows']} baris latih dan {analysis['test_rows']} baris uji. "
        f"Periode data uji: {analysis['test_start']:%d-%m-%Y} – {analysis['test_end']:%d-%m-%Y}."
    )
    st.caption(
        "Kategori target dibentuk dari batas kuantil PM2.5 data latih saja. "
        "Dalam setiap fold cross-validation, batas kuantil dihitung ulang hanya dari bagian latih fold tersebut."
    )

    metrics_display = analysis["metrics"].copy()
    for col in ["Akurasi", "Precision macro", "Recall macro", "F1 macro", "F1 weighted"]:
        metrics_display[col] = metrics_display[col].map(format_percent)
    st.dataframe(metrics_display, hide_index=True, use_container_width=True)

    selected_model = st.selectbox("Pilih model untuk melihat detail", ["Decision Tree", "Naive Bayes"])
    left, right = st.columns(2)
    with left:
        st.markdown("##### Classification report")
        report_df = analysis["reports"][selected_model].copy()
        st.dataframe(report_df.round(4), use_container_width=True)
    with right:
        st.markdown("##### Confusion matrix")
        cm = analysis["matrices"][selected_model]
        fig_cm = px.imshow(
            cm,
            text_auto=True,
            x=cm.columns,
            y=cm.index,
            labels={"x": "Kelas hasil model", "y": "Label aktual", "color": "Jumlah"},
            color_continuous_scale=[[0, "#F5EBD7"], [1, NAVY]],
            aspect="auto",
        )
        fig_cm.update_layout(margin=dict(l=10, r=10, t=20, b=10), coloraxis_showscale=False)
        st.plotly_chart(fig_cm, use_container_width=True)

    st.divider()
    st.subheader("Validasi silang deret waktu (TimeSeriesSplit)")
    cv_df = analysis["cv_folds"].copy()
    if not cv_df.empty:
        summary_display = analysis["cv_summary"].copy()
        for col in ["Rata-rata akurasi CV", "SD akurasi CV", "Rata-rata F1 macro CV"]:
            summary_display[col] = summary_display[col].map(lambda v: format_percent(v) if pd.notna(v) else "—")
        st.dataframe(summary_display, hide_index=True, use_container_width=True)
        fig_cv = px.line(
            cv_df,
            x="Fold",
            y="Akurasi",
            color="Model",
            markers=True,
            title="Akurasi setiap fold",
            color_discrete_map={"Decision Tree": NAVY, "Naive Bayes": ORANGE},
        )
        fig_cv.update_yaxes(tickformat=".0%")
        fig_cv.update_layout(margin=dict(l=10, r=10, t=50, b=10))
        st.plotly_chart(fig_cv, use_container_width=True)
        cv_download = cv_df.to_csv(index=False).encode("utf-8")
        st.download_button("Unduh hasil cross-validation (CSV)", cv_download, "hasil_cross_validation.csv", "text/csv")
    else:
        st.warning("Validasi silang tidak menghasilkan fold yang valid; periksa distribusi target.")

    if not analysis["feature_importance"].empty:
        st.divider()
        st.subheader("Feature importance Decision Tree")
        fi = analysis["feature_importance"]
        fig_fi = px.bar(
            fi.sort_values("Importance"),
            x="Importance",
            y="Fitur",
            orientation="h",
            color_discrete_sequence=[ORANGE],
        )
        fig_fi.update_layout(margin=dict(l=10, r=10, t=15, b=10), yaxis_title="", xaxis_title="Importance")
        st.plotly_chart(fig_fi, use_container_width=True)

    st.caption("Hasil evaluasi dihitung saat aplikasi membaca dataset saat ini. Jangan salin angka lama ke laporan jika dataset atau prosedur evaluasinya berubah.")

# ------------------------------
# TAB 3: DATASET
# ------------------------------
with tab_dataset:
    st.subheader("Pemeriksaan dan pratinjau dataset")
    total_calendar_days = int((usable_df[DATE_COL].max() - usable_df[DATE_COL].min()).days + 1)
    observed_days = int(usable_df[DATE_COL].dt.normalize().nunique())
    calendar_gaps = max(0, total_calendar_days - observed_days)
    metric_cols = st.columns(4)
    metric_cols[0].metric("Baris dimuat", f"{len(raw_df):,}".replace(",", "."))
    metric_cols[1].metric("Baris valid model", f"{len(usable_df):,}".replace(",", "."))
    metric_cols[2].metric("Kolom", len(raw_df.columns))
    metric_cols[3].metric("Tanggal kalender tanpa catatan", f"{calendar_gaps:,}".replace(",", "."))

    qdate1, qdate2 = st.columns(2)
    with qdate1:
        st.write("**Rentang tanggal**")
        st.write(f"{usable_df[DATE_COL].min():%d-%m-%Y} sampai {usable_df[DATE_COL].max():%d-%m-%Y}")
    with qdate2:
        st.write("**Pemeriksaan cepat**")
        st.write(f"Sel kosong pada data dimuat: {int(raw_df.isna().sum().sum())}")
        st.write(f"Baris duplikat penuh: {int(raw_df.duplicated().sum())}")
        st.write(f"Tanggal duplikat (baris terkait): {duplicate_dates}")

    if calendar_gaps:
        st.info(
            f"Ada {calendar_gaps} tanggal kalender tanpa catatan dalam rentang pengamatan. "
            "Hari tanpa baris bukan otomatis nilai polutan nol; jangan mengisinya tanpa dasar sumber/metode."
        )
    st.write("**Pratinjau data**")
    st.dataframe(usable_df, use_container_width=True, hide_index=True)
    st.download_button(
        "Unduh dataset yang digunakan aplikasi (CSV)",
        usable_df.to_csv(index=False).encode("utf-8"),
        file_name="data_kualitas_udara_kendari_dipakai.csv",
        mime="text/csv",
    )

    st.divider()
    st.subheader("Statistik deskriptif polutan")
    desc = usable_df[POLLUTANTS].describe().T
    desc.index.name = "Parameter"
    st.dataframe(desc.round(4), use_container_width=True)

    st.subheader("Distribusi polutan")
    selected_pollutant = st.selectbox("Pilih parameter", POLLUTANTS, key="dist_pollutant")
    fig_hist = px.histogram(
        usable_df,
        x=selected_pollutant,
        nbins=30,
        title=f"Distribusi {selected_pollutant}",
        color_discrete_sequence=[BLUE],
    )
    fig_hist.update_layout(margin=dict(l=10, r=10, t=50, b=10), xaxis_title=selected_pollutant, yaxis_title="Frekuensi")
    st.plotly_chart(fig_hist, use_container_width=True)

    st.subheader("Tren waktu")
    selected_trend = st.selectbox("Polutan untuk tren waktu", POLLUTANTS, index=0, key="trend_pollutant")
    fig_time = px.line(
        usable_df,
        x=DATE_COL,
        y=selected_trend,
        title=f"Tren {selected_trend} menurut tanggal pengamatan",
        color_discrete_sequence=[NAVY],
    )
    fig_time.update_layout(margin=dict(l=10, r=10, t=50, b=10), xaxis_title="Tanggal", yaxis_title=selected_trend)
    st.plotly_chart(fig_time, use_container_width=True)

    st.subheader("Korelasi antarparameter")
    corr = usable_df[POLLUTANTS].corr(numeric_only=True)
    fig_corr = px.imshow(
        corr,
        text_auto=".2f",
        color_continuous_scale="RdBu",
        zmin=-1,
        zmax=1,
        aspect="auto",
        title="Matriks korelasi Pearson",
    )
    fig_corr.update_layout(margin=dict(l=10, r=10, t=50, b=10))
    st.plotly_chart(fig_corr, use_container_width=True)

    co_repeats = int((usable_df["CO"].round(6) == 2.61).sum())
    if co_repeats:
        st.warning(
            f"Nilai CO = 2,61 muncul pada {co_repeats} baris. Nilai berulang tidak otomatis salah, "
            "tetapi sumber, satuan, dan prosedur pengukurannya perlu diverifikasi."
        )

# ------------------------------
# TAB 4: METODE DAN BATASAN
# ------------------------------
with tab_methods:
    st.subheader("Arsitektur sistem")
    st.markdown(
        """
        **Alur machine learning**

        Dataset → pemeriksaan kualitas data → pembagian kronologis 80:20 → pembentukan label relatif PM2.5 dari data latih → Decision Tree dan Gaussian Naive Bayes → evaluasi.

        **Alur AI klasik**

        Input PM10, CO, NO2, SO2, dan O3 → fakta awal → Forward Chaining mencocokkan aturan IF–THEN → Certainty Factor menggabungkan bobot aturan yang aktif → hasil atau tidak ada kesimpulan.
        """
    )
    st.subheader("Delapan aturan IF–THEN")
    rules_table = pd.DataFrame(
        [{"Aturan": r["ID"], "Kategori konsekuen": r["Kategori"], "Bobot CF": r["CF"], "Kondisi IF": r["Kondisi"]} for r in get_rules()]
    )
    st.dataframe(rules_table, hide_index=True, use_container_width=True)

    st.subheader("Batasan dan etika")
    st.markdown(
        """
        - Label **Rendah, Sedang, Tinggi** pada ML dibuat menggunakan tertil PM2.5 pada dataset pelatihan. Label ini **bukan ISPU resmi** dan bukan kategori risiko kesehatan yang tervalidasi.
        - Dataset memiliki tanggal kalender tanpa catatan; absennya catatan tidak berarti konsentrasi polutan nol.
        - Satuan dan periode rata-rata pengukuran tiap polutan harus dipastikan dari dokumentasi sumber sebelum interpretasi substantif.
        - Bobot dan ambang aturan Forward Chaining/Certainty Factor merupakan asumsi prototipe dan belum divalidasi pakar.
        - Hasil klasifikasi tidak menggantikan pemantauan resmi, saran kesehatan, atau penetapan ISPU.
        - Untuk SDGs, sistem berkaitan dengan SDG 3 (Kehidupan Sehat dan Sejahtera) dan SDG 11 (Kota dan Permukiman yang Berkelanjutan), dengan catatan hasil harus dikomunikasikan secara bertanggung jawab.
        """
    )
    st.subheader("Informasi data dan sumber")
    st.markdown(
        "- Sumber yang dicatat dalam proyek: [AQICN – stasiun Kendari](https://aqicn.org/station/@416920/).\n"
        "- Dataset yang disertakan dalam repositori adalah versi bersih awal untuk analisis dengan 751 baris. Sebanyak 37 baris dari 788 baris awal dikecualikan sementara karena pola keenam polutan yang identik pada rentang berurutan; keputusan tersebut perlu didokumentasikan dan, jika memungkinkan, diverifikasi terhadap sumber asli.\n"
        "- Nilai satuan dan metode pengumpulan belum diverifikasi dalam aplikasi ini."
    )
    st.info("Untuk tugas akademik, simpan dataset asli sebagai cadangan dan tuliskan semua keputusan pembersihan data pada paper.")

st.divider()
st.caption("Proyek akademik Final KB · Klasifikasi Kualitas Udara Kota Kendari · Versi aplikasi berbasis dataset di repositori GitHub.")
