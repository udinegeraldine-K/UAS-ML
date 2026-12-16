from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


DATASETS = {
    "Matematika": "student-mat.csv",
    "Bahasa Portugis": "student-por.csv",
}
TARGET = "G3"


@st.cache_data
def load_data(filename: str) -> pd.DataFrame:
    path = Path(__file__).parent / filename
    return pd.read_csv(path, sep=";")


@st.cache_resource
def train_model(filename: str):
    data = load_data(filename)
    X = data.drop(columns=TARGET)
    y = data[TARGET]
    categorical = X.select_dtypes(include="object").columns.tolist()
    numeric = X.select_dtypes(exclude="object").columns.tolist()
    preprocessing = ColumnTransformer(
        [
            ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical),
            ("numeric", "passthrough", numeric),
        ]
    )
    model = Pipeline(
        [
            ("preprocessing", preprocessing),
            ("regressor", RandomForestRegressor(n_estimators=300, random_state=42)),
        ]
    )
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    metrics = {
        "MAE": mean_absolute_error(y_test, predictions),
        "RMSE": np.sqrt(mean_squared_error(y_test, predictions)),
        "R²": r2_score(y_test, predictions),
    }
    return model, metrics, y_test, predictions


def main():
    st.set_page_config(page_title="Student Performance", page_icon="🎓", layout="wide")
    st.title("🎓 Analisis Performa Siswa")
    st.write(
        "Jelajahi data Student Performance dari UCI, evaluasi model regresi, "
        "dan coba prediksi nilai akhir siswa."
    )

    selected_dataset = st.sidebar.selectbox("Pilih dataset", list(DATASETS))
    filename = DATASETS[selected_dataset]
    data = load_data(filename)
    model, metrics, y_test, predictions = train_model(filename)

    pages = st.sidebar.radio("Navigasi", ["Ringkasan & EDA", "Model & Prediksi"])
    if pages == "Ringkasan & EDA":
        st.header(f"Ringkasan — {selected_dataset}")
        first, second, third = st.columns(3)
        first.metric("Jumlah siswa", f"{len(data):,}")
        second.metric("Jumlah fitur", len(data.columns) - 1)
        third.metric("Nilai akhir rata-rata (G3)", f"{data[TARGET].mean():.2f}")

        st.subheader("Pratinjau data")
        st.dataframe(data.head(10), use_container_width=True)
        missing = int(data.isna().sum().sum())
        duplicates = int(data.duplicated().sum())
        st.caption(f"Nilai kosong: {missing} · Baris duplikat: {duplicates}")

        st.subheader("Distribusi nilai akhir (G3)")
        st.plotly_chart(
            px.histogram(data, x=TARGET, nbins=20, title="Distribusi nilai akhir"),
            use_container_width=True,
        )

        numeric_columns = data.select_dtypes(include=np.number).columns.tolist()
        st.subheader("Hubungan antar fitur numerik")
        correlation = data[numeric_columns].corr()
        st.plotly_chart(
            px.imshow(
                correlation,
                text_auto=".2f",
                color_continuous_scale="RdBu_r",
                zmin=-1,
                zmax=1,
                title="Matriks korelasi",
            ),
            use_container_width=True,
        )

        categorical_columns = data.select_dtypes(include="object").columns.tolist()
        if categorical_columns:
            category = st.selectbox("Lihat distribusi kategori", categorical_columns)
            counts = data[category].value_counts().rename_axis(category).reset_index(name="Jumlah")
            st.plotly_chart(
                px.bar(counts, x=category, y="Jumlah", title=f"Distribusi {category}"),
                use_container_width=True,
            )
    else:
        st.header(f"Model regresi — {selected_dataset}")
        st.write(
            "Random Forest memprediksi G3 (nilai akhir, skala 0–20) menggunakan "
            "fitur siswa lainnya. Evaluasi memakai data uji 20% yang dipisahkan "
            "secara acak dengan seed tetap."
        )
        columns = st.columns(3)
        for column, (name, value) in zip(columns, metrics.items()):
            column.metric(name, f"{value:.3f}")

        st.subheader("Nilai aktual dan prediksi")
        comparison = pd.DataFrame({"Aktual": y_test, "Prediksi": predictions})
        st.plotly_chart(
            px.scatter(
                comparison,
                x="Aktual",
                y="Prediksi",
                title="Performa pada data uji",
                range_x=[0, 20],
                range_y=[0, 20],
            ).add_shape(
                type="line",
                x0=0,
                y0=0,
                x1=20,
                y1=20,
                line={"dash": "dash", "color": "gray"},
            ),
            use_container_width=True,
        )
        st.caption("MAE/RMSE lebih kecil umumnya lebih baik; R² mendekati 1 lebih baik.")

        st.subheader("Coba prediksi")
        st.caption(
            "Isi karakteristik siswa. Nilai kategori dan rentang angka mengikuti dataset."
        )
        with st.form("prediction_form"):
            inputs = {}
            categorical = data.select_dtypes(include="object").columns.tolist()
            numeric = data.select_dtypes(exclude="object").drop(columns=TARGET).columns
            feature_columns = st.columns(3)
            for index, name in enumerate(categorical):
                choices = sorted(data[name].dropna().astype(str).unique().tolist())
                inputs[name] = feature_columns[index % 3].selectbox(
                    name, choices, key=f"input-{name}"
                )
            for index, name in enumerate(numeric):
                values = data[name]
                inputs[name] = feature_columns[index % 3].number_input(
                    name,
                    min_value=int(values.min()),
                    max_value=int(values.max()),
                    value=int(values.median()),
                    step=1,
                    key=f"input-{name}",
                )
            submitted = st.form_submit_button("Prediksi nilai G3")

        if submitted:
            prediction = model.predict(pd.DataFrame([inputs]))[0]
            st.success(f"Perkiraan nilai akhir: **{prediction:.1f} / 20**")
            st.caption(
                "Prediksi ini merupakan estimasi dari model, bukan penilaian resmi."
            )

    st.divider()
    st.caption(
        "Sumber data: Cortez et al. (2008), UCI Student Performance. "
        "Data bersifat edukatif dan hasil model bukan dasar tunggal pengambilan keputusan."
    )


if __name__ == "__main__":
    main()
