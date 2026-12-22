"""
app.py
Aplikasi Streamlit sederhana untuk EDA & Prediksi Risiko Dropout Mahasiswa.
Diadaptasi dari notebook: dropout-or-graduate-student-success-eda.ipynb

Cara menjalankan:
    streamlit run app.py
"""

import json
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from train_model import (
    MODEL_PATH,
    METRICS_PATH,
    CLASSES,
    load_dataset,
    add_engineered_features,
    train_and_evaluate,
    find_default_csv,
)

# ── Konfigurasi halaman & palet warna (sesuai notebook EDA) ──
st.set_page_config(
    page_title="Prediksi Dropout Mahasiswa",
    page_icon="🎓",
    layout="wide",
)

COLORS = {
    "Graduate": "#2ecc71",
    "Enrolled": "#f39c12",
    "Dropout": "#e74c3c",
}

REQUIRED_EDA_COLS = [
    "Target",
    "Age at enrollment",
    "Gender",
    "Scholarship holder",
    "Curricular units 1st sem (grade)",
    "Curricular units 2nd sem (grade)",
    "Curricular units 1st sem (approved)",
    "Curricular units 2nd sem (approved)",
]


def prepare_eda_df(df):
    """Menambahkan label yang mudah dibaca seperti pada notebook EDA."""
    out = df.copy()
    out.columns = out.columns.str.strip()
    out["Gender Label"] = out["Gender"].map({1: "Male", 0: "Female"})
    out["Scholarship Label"] = out["Scholarship holder"].map(
        {1: "Scholarship", 0: "No Scholarship"}
    )
    out["Age Group"] = pd.cut(
        out["Age at enrollment"],
        bins=[16, 20, 25, 30, 40, 75],
        labels=["17–20", "21–25", "26–30", "31–40", "41+"],
    )
    return out


@st.cache_resource
def load_saved_model():
    if MODEL_PATH.exists() and METRICS_PATH.exists():
        model = joblib.load(MODEL_PATH)
        with open(METRICS_PATH, "r", encoding="utf-8") as f:
            metrics = json.load(f)
        return model, metrics
    return None, None


# ── Header Utama ──
st.title("🎓 Sistem EDA & Prediksi Risiko Dropout Mahasiswa")
st.caption(
    "Diadaptasi dari notebook `dropout-or-graduate-student-success-eda.ipynb` "
    "| Dataset: UCI Student Dropout & Academic Success"
)

# ── Sidebar: Upload Dataset & Filter ──
with st.sidebar:
    st.header("📂 Sumber Data")
    uploaded_file = st.file_uploader(
        "Upload file CSV dataset (opsional jika file sudah ada di folder `data/`)",
        type=["csv"],
    )

    df_raw = None
    if uploaded_file is not None:
        try:
            df_raw = load_dataset(uploaded_file)
            st.success(f"Data terupload: {df_raw.shape[0]:,} baris × {df_raw.shape[1]} kolom")
        except Exception as exc:
            st.error(f"Gagal membaca CSV: {exc}")
    else:
        default_csv = find_default_csv()
        if default_csv is not None:
            df_raw = load_dataset(default_csv)
            st.info(f"Memakai file lokal: `{default_csv.name}`")
        else:
            st.warning(
                "Belum ada file CSV. Upload file dataset Kaggle/UCI di atas "
                "untuk melihat grafik EDA dan melatih model."
            )

    st.divider()
    st.markdown(
        "**Alur CRISP-DM di aplikasi ini:**\n"
        "1. 📊 **EDA** — Eksplorasi pola dari notebook\n"
        "2. 🤖 **Model & Evaluasi** — Bandingkan 3 algoritma + Tuning\n"
        "3. 🔮 **Prediksi** — Coba input data mahasiswa baru"
    )

tab_eda, tab_model, tab_pred = st.tabs([
    "📊 EDA (Eksplorasi Data)",
    "🤖 Model & Evaluasi",
    "🔮 Prediksi Mahasiswa",
])

# ==============================================================================
# TAB 1: EXPLORATORY DATA ANALYSIS (sesuai notebook yang diupload)
# ==============================================================================
with tab_eda:
    if df_raw is None:
        st.info("Silakan upload file CSV dataset di sidebar kiri untuk menampilkan dashboard EDA.")
    else:
        missing = [c for c in REQUIRED_EDA_COLS if c not in df_raw.columns]
        if missing:
            st.error(f"Kolom wajib untuk EDA tidak ditemukan: {missing}")
        else:
            df = prepare_eda_df(df_raw)

            # Filter ringan di atas halaman
            with st.expander("🔎 Filter Data EDA", expanded=False):
                fc1, fc2, fc3 = st.columns(3)
                sel_gender = fc1.multiselect(
                    "Gender",
                    options=["Female", "Male"],
                    default=["Female", "Male"],
                )
                sel_schol = fc2.multiselect(
                    "Status Beasiswa",
                    options=["Scholarship", "No Scholarship"],
                    default=["Scholarship", "No Scholarship"],
                )
                sel_age = fc3.multiselect(
                    "Kelompok Umur",
                    options=["17–20", "21–25", "26–30", "31–40", "41+"],
                    default=["17–20", "21–25", "26–30", "31–40", "41+"],
                )

            df_f = df[
                df["Gender Label"].isin(sel_gender)
                & df["Scholarship Label"].isin(sel_schol)
                & df["Age Group"].astype(str).isin(sel_age)
            ].copy()

            if df_f.empty:
                st.warning("Tidak ada data yang cocok dengan filter. Ubah filter di atas.")
            else:
                # ── Ringkasan Angka (KPI) ──
                total = len(df_f)
                pct_grad = (df_f["Target"] == "Graduate").mean() * 100
                pct_drop = (df_f["Target"] == "Dropout").mean() * 100
                pct_enr = (df_f["Target"] == "Enrolled").mean() * 100
                avg_age = df_f["Age at enrollment"].mean()

                m1, m2, m3, m4, m5 = st.columns(5)
                m1.metric("Total Mahasiswa", f"{total:,}")
                m2.metric("Graduate", f"{pct_grad:.1f}%")
                m3.metric("Dropout", f"{pct_drop:.1f}%")
                m4.metric("Enrolled", f"{pct_enr:.1f}%")
                m5.metric("Rata-rata Umur", f"{avg_age:.1f} th")

                st.divider()

                # ── Target Distribution & Age Distribution ──
                c1, c2 = st.columns(2)

                with c1:
                    target_counts = df_f["Target"].value_counts().reset_index()
                    target_counts.columns = ["Outcome", "Count"]
                    fig_target = px.pie(
                        target_counts,
                        names="Outcome",
                        values="Count",
                        color="Outcome",
                        color_discrete_map=COLORS,
                        hole=0.45,
                        title="🎯 Distribusi Status Akademik",
                    )
                    fig_target.update_traces(
                        texttemplate="%{label}<br>%{percent:.1%}",
                        textposition="outside",
                    )
                    fig_target.update_layout(height=420, legend_title="Outcome")
                    st.plotly_chart(fig_target, use_container_width=True)

                with c2:
                    fig_age = px.histogram(
                        df_f,
                        x="Age at enrollment",
                        color="Target",
                        color_discrete_map=COLORS,
                        nbins=30,
                        barmode="overlay",
                        opacity=0.75,
                        title="📅 Distribusi Umur Saat Masuk",
                        labels={
                            "Age at enrollment": "Umur saat masuk",
                            "count": "Jumlah mahasiswa",
                        },
                    )
                    fig_age.update_layout(height=420, legend_title="Outcome")
                    st.plotly_chart(fig_age, use_container_width=True)

                # ── Age Group (%) & Gender (%) ──
                c3, c4 = st.columns(2)

                with c3:
                    age_outcome = (
                        df_f.groupby(["Age Group", "Target"], observed=True)
                        .size()
                        .reset_index(name="Count")
                    )
                    totals_age = age_outcome.groupby("Age Group", observed=True)[
                        "Count"
                    ].transform("sum")
                    age_outcome["Percentage"] = (age_outcome["Count"] / totals_age * 100).round(1)

                    fig_age_grp = px.bar(
                        age_outcome,
                        x="Age Group",
                        y="Percentage",
                        color="Target",
                        color_discrete_map=COLORS,
                        barmode="stack",
                        text="Percentage",
                        title="📊 Persentase Hasil per Kelompok Umur",
                        labels={"Percentage": "% Mahasiswa", "Age Group": "Kelompok Umur"},
                    )
                    fig_age_grp.update_traces(texttemplate="%{text:.0f}%", textposition="inside")
                    fig_age_grp.update_layout(height=420, legend_title="Outcome")
                    st.plotly_chart(fig_age_grp, use_container_width=True)

                with c4:
                    gender_outcome = (
                        df_f.groupby(["Gender Label", "Target"])
                        .size()
                        .reset_index(name="Count")
                    )
                    totals_g = gender_outcome.groupby("Gender Label")["Count"].transform("sum")
                    gender_outcome["Percentage"] = (
                        gender_outcome["Count"] / totals_g * 100
                    ).round(1)

                    fig_gender = px.bar(
                        gender_outcome,
                        x="Gender Label",
                        y="Percentage",
                        color="Target",
                        color_discrete_map=COLORS,
                        barmode="group",
                        text="Percentage",
                        hover_data={"Count": True},
                        title="👥 Hasil Akademik Berdasarkan Gender (%)",
                        labels={"Gender Label": "Gender", "Percentage": "% Mahasiswa"},
                    )
                    fig_gender.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
                    fig_gender.update_layout(
                        height=420, yaxis=dict(range=[0, 75]), legend_title="Outcome"
                    )
                    st.plotly_chart(fig_gender, use_container_width=True)

                # ── Scholarship vs Dropout Rate ──
                st.subheader("🏅 Status Beasiswa vs Hasil Akademik")
                schol_outcome = (
                    df_f.groupby(["Scholarship Label", "Target"])
                    .size()
                    .reset_index(name="Count")
                )
                totals_s = schol_outcome.groupby("Scholarship Label")["Count"].transform("sum")
                schol_outcome["Percentage"] = (schol_outcome["Count"] / totals_s * 100).round(1)

                fig_schol = make_subplots(
                    rows=1,
                    cols=2,
                    specs=[[{"type": "pie"}, {"type": "pie"}]],
                    subplot_titles=["Penerima Beasiswa", "Non-Beasiswa"],
                )
                for idx, grp in enumerate(["Scholarship", "No Scholarship"]):
                    sub = schol_outcome[schol_outcome["Scholarship Label"] == grp]
                    if not sub.empty:
                        fig_schol.add_trace(
                            go.Pie(
                                labels=sub["Target"],
                                values=sub["Count"],
                                marker_colors=[COLORS[t] for t in sub["Target"]],
                                hole=0.4,
                                texttemplate="%{label}<br>%{percent:.1%}",
                            ),
                            row=1,
                            col=idx + 1,
                        )
                fig_schol.update_layout(height=400, showlegend=True)
                st.plotly_chart(fig_schol, use_container_width=True)

                # ── Semester Grades & Approved Units ──
                st.subheader("📈 Nilai & Mata Kuliah Lulus (Semester 1 & 2)")
                fig_grades = make_subplots(
                    rows=1,
                    cols=2,
                    subplot_titles=["Nilai Semester 1", "Nilai Semester 2"],
                )
                fig_units = make_subplots(
                    rows=1,
                    cols=2,
                    subplot_titles=["SKS/MK Lulus Semester 1", "SKS/MK Lulus Semester 2"],
                )
                for outcome in CLASSES:
                    sub = df_f[df_f["Target"] == outcome]
                    fig_grades.add_trace(
                        go.Box(
                            y=sub["Curricular units 1st sem (grade)"],
                            name=outcome,
                            marker_color=COLORS[outcome],
                            boxmean="sd",
                            showlegend=True,
                        ),
                        row=1,
                        col=1,
                    )
                    fig_grades.add_trace(
                        go.Box(
                            y=sub["Curricular units 2nd sem (grade)"],
                            name=outcome,
                            marker_color=COLORS[outcome],
                            boxmean="sd",
                            showlegend=False,
                        ),
                        row=1,
                        col=2,
                    )
                    fig_units.add_trace(
                        go.Box(
                            y=sub["Curricular units 1st sem (approved)"],
                            name=outcome,
                            marker_color=COLORS[outcome],
                            boxmean=True,
                            showlegend=True,
                        ),
                        row=1,
                        col=1,
                    )
                    fig_units.add_trace(
                        go.Box(
                            y=sub["Curricular units 2nd sem (approved)"],
                            name=outcome,
                            marker_color=COLORS[outcome],
                            boxmean=True,
                            showlegend=False,
                        ),
                        row=1,
                        col=2,
                    )

                fig_grades.update_layout(height=420, boxmode="group", legend_title="Outcome")
                fig_grades.update_yaxes(title_text="Nilai (skala 0–20)")
                st.plotly_chart(fig_grades, use_container_width=True)

                fig_units.update_layout(height=420, boxmode="group", legend_title="Outcome")
                fig_units.update_yaxes(title_text="Jumlah MK Lulus")
                st.plotly_chart(fig_units, use_container_width=True)

                # ── Tabel Ringkasan ──
                grade_summary = (
                    df_f.groupby("Target")
                    .agg(
                        Jumlah=("Target", "size"),
                        Rata2_Nilai_Sem1=("Curricular units 1st sem (grade)", "mean"),
                        Rata2_Nilai_Sem2=("Curricular units 2nd sem (grade)", "mean"),
                        Rata2_MK_Lulus_Sem1=("Curricular units 1st sem (approved)", "mean"),
                        Rata2_MK_Lulus_Sem2=("Curricular units 2nd sem (approved)", "mean"),
                    )
                    .round(2)
                    .reset_index()
                )
                st.dataframe(grade_summary, use_container_width=True, hide_index=True)

                with st.expander("🔍 Lihat Data Mentah (10 baris pertama)"):
                    st.dataframe(df_f.head(10), use_container_width=True)


# ==============================================================================
# TAB 2: PELATIHAN & PERBANDINGAN 3 MODEL (GRIDSEARCHCV)
# ==============================================================================
with tab_model:
    st.subheader("Perbandingan 3 Algoritma + GridSearchCV (5-Fold Stratified CV)")
    st.write(
        "Tahap ini melengkapi notebook EDA agar sesuai rubrik CRISP-DM: membandingkan "
        "**Logistic Regression**, **Decision Tree**, dan **Random Forest**, melakukan "
        "**feature engineering** (`sem1_approval_rate`, `sem2_approval_rate`, `grade_change`), "
        "dan memilih model terbaik berdasarkan **F1-Macro**."
    )

    model, metrics = load_saved_model()

    if df_raw is not None:
        if st.button("🚀 Latih & Simpan Model Terbaik Sekarang", type="primary"):
            with st.spinner("Sedang melatih 3 model dan melakukan tuning GridSearchCV..."):
                try:
                    best_est, summary = train_and_evaluate(df_raw)
                    joblib.dump(best_est, MODEL_PATH)
                    with open(METRICS_PATH, "w", encoding="utf-8") as f:
                        json.dump(summary, f, indent=2)
                    load_saved_model.clear()
                    model, metrics = best_est, summary
                    st.success(
                        f"Selesai! Model terbaik: **{summary['best_model']}** "
                        f"(Test F1-Macro: `{summary['best_f1_macro']:.4f}`)"
                    )
                except Exception as exc:
                    st.error(f"Terjadi kesalahan saat melatih model: {exc}")
    else:
        st.info("Upload dataset CSV di sidebar untuk melatih model langsung dari aplikasi.")

    if metrics is not None:
        st.markdown(f"### 🏆 Model Aktif: **{metrics['best_model']}**")
        comp_df = pd.DataFrame(metrics["comparison"])
        st.dataframe(
            comp_df.drop(columns=["Best Params"]),
            use_container_width=True,
            hide_index=True,
        )

        # Grafik perbandingan metrik
        chart_df = comp_df.melt(
            id_vars="Model",
            value_vars=["CV F1-Macro", "Test Accuracy", "Test F1-Macro", "Recall Dropout"],
            var_name="Metrik",
            value_name="Skor",
        )
        fig_comp = px.bar(
            chart_df,
            x="Model",
            y="Skor",
            color="Metrik",
            barmode="group",
            text="Skor",
            title="Perbandingan Performa 3 Algoritma",
        )
        fig_comp.update_traces(texttemplate="%{text:.3f}", textposition="outside")
        fig_comp.update_layout(yaxis=dict(range=[0, 1.05]), height=400)
        st.plotly_chart(fig_comp, use_container_width=True)

        # Confusion Matrix (untuk Error Analysis)
        cm = np.array(metrics["confusion_matrix"])
        fig_cm = px.imshow(
            cm,
            x=CLASSES,
            y=CLASSES,
            text_auto=True,
            color_continuous_scale="Blues",
            labels={"x": "Prediksi Model", "y": "Label Sebenarnya", "color": "Jumlah"},
            title=f"Confusion Matrix — {metrics['best_model']} (Bahan Error Analysis)",
        )
        fig_cm.update_layout(height=400)
        st.plotly_chart(fig_cm, use_container_width=True)

        with st.expander("⚙️ Hyperparameter Terbaik per Model"):
            for row in metrics["comparison"]:
                st.markdown(f"- **{row['Model']}**: `{row['Best Params']}`")
    else:
        st.warning(
            "Model belum tersedia. Klik tombol **Latih & Simpan Model Terbaik Sekarang** "
            "di atas (atau jalankan `python train_model.py` di terminal)."
        )


# ==============================================================================
# TAB 3: FORM PREDIKSI RISIKO DROPOUT (INPUT KONSISTEN)
# ==============================================================================
with tab_pred:
    st.subheader("🔮 Prediksi Status Akademik Mahasiswa")
    st.write(
        "Masukkan data mahasiswa di bawah. Fitur turunan dan preprocessing dijalankan "
        "menggunakan **pipeline yang sama persis** seperti saat pelatihan model."
    )

    model, metrics = load_saved_model()

    if model is None:
        st.warning(
            "Belum ada model yang tersimpan. Silakan buka tab **Model & Evaluasi** "
            "dan latih model terlebih dahulu (setelah upload CSV di sidebar)."
        )
    else:
        with st.form("prediction_form"):
            col_a, col_b, col_c = st.columns(3)

            with col_a:
                st.markdown("**👤 Profil & Finansial**")
                age = st.number_input("Umur saat masuk", min_value=17, max_value=70, value=20)
                gender_opt = st.selectbox("Gender", ["Female", "Male"])
                schol_opt = st.selectbox("Penerima Beasiswa?", ["Tidak", "Ya"])
                debtor_opt = st.selectbox("Memiliki Tunggakan/Hutang?", ["Tidak", "Ya"])
                tuition_opt = st.selectbox("Pembayaran UKT/SPP Lancar?", ["Ya", "Tidak"])
                admission_grade = st.number_input(
                    "Nilai Masuk (95–190)", min_value=95.0, max_value=190.0, value=127.0, step=0.5
                )

            with col_b:
                st.markdown("**📘 Semester 1**")
                s1_enrolled = st.number_input(
                    "Jumlah MK diambil (Sem 1)", min_value=0, max_value=26, value=6
                )
                s1_approved = st.number_input(
                    "Jumlah MK lulus (Sem 1)", min_value=0, max_value=26, value=5
                )
                s1_grade = st.number_input(
                    "Rata-rata nilai Sem 1 (0–20)",
                    min_value=0.0,
                    max_value=20.0,
                    value=12.0,
                    step=0.1,
                )

            with col_c:
                st.markdown("**📗 Semester 2**")
                s2_enrolled = st.number_input(
                    "Jumlah MK diambil (Sem 2)", min_value=0, max_value=23, value=6
                )
                s2_approved = st.number_input(
                    "Jumlah MK lulus (Sem 2)", min_value=0, max_value=20, value=5
                )
                s2_grade = st.number_input(
                    "Rata-rata nilai Sem 2 (0–20)",
                    min_value=0.0,
                    max_value=20.0,
                    value=12.0,
                    step=0.1,
                )

            submitted = st.form_submit_button("Prediksi Status", type="primary")

        if submitted:
            # Validasi konsistensi input
            errors = []
            if s1_approved > s1_enrolled:
                errors.append("Jumlah MK lulus Semester 1 tidak boleh melebihi MK diambil.")
            if s2_approved > s2_enrolled:
                errors.append("Jumlah MK lulus Semester 2 tidak boleh melebihi MK diambil.")

            if errors:
                for err in errors:
                    st.error(err)
            else:
                input_df = pd.DataFrame([{
                    "Age at enrollment": age,
                    "Gender": 1 if gender_opt == "Male" else 0,
                    "Scholarship holder": 1 if schol_opt == "Ya" else 0,
                    "Debtor": 1 if debtor_opt == "Ya" else 0,
                    "Tuition fees up to date": 1 if tuition_opt == "Ya" else 0,
                    "Admission grade": admission_grade,
                    "Curricular units 1st sem (enrolled)": s1_enrolled,
                    "Curricular units 1st sem (approved)": s1_approved,
                    "Curricular units 1st sem (grade)": s1_grade,
                    "Curricular units 2nd sem (enrolled)": s2_enrolled,
                    "Curricular units 2nd sem (approved)": s2_approved,
                    "Curricular units 2nd sem (grade)": s2_grade,
                }])

                X_input = add_engineered_features(input_df)
                pred_label = model.predict(X_input)[0]
                probs = model.predict_proba(X_input)[0]
                prob_dict = dict(zip(model.classes_, probs))

                if pred_label == "Dropout":
                    st.error(
                        f"### ⚠️ Prediksi: **Dropout** (Berisiko Putus Kuliah) "
                        f"— Keyakinan {prob_dict.get('Dropout', 0)*100:.1f}%"
                    )
                    st.info(
                        "Saran tindak lanjut: Lakukan konseling akademik, evaluasi kendala "
                        "biaya/UKT, dan pantau progres mata kuliah mahasiswa."
                    )
                elif pred_label == "Enrolled":
                    st.warning(
                        f"### ⏳ Prediksi: **Enrolled** (Masih Aktif / Perlu Dipantau) "
                        f"— Keyakinan {prob_dict.get('Enrolled', 0)*100:.1f}%"
                    )
                else:
                    st.success(
                        f"### ✅ Prediksi: **Graduate** (Berpotensi Lulus) "
                        f"— Keyakinan {prob_dict.get('Graduate', 0)*100:.1f}%"
                    )

                prob_df = pd.DataFrame({
                    "Status": list(prob_dict.keys()),
                    "Probabilitas (%)": [round(v * 100, 1) for v in prob_dict.values()],
                })
                fig_prob = px.bar(
                    prob_df,
                    x="Status",
                    y="Probabilitas (%)",
                    color="Status",
                    color_discrete_map=COLORS,
                    text="Probabilitas (%)",
                    title="Probabilitas Prediksi per Kelas",
                )
                fig_prob.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
                fig_prob.update_layout(yaxis=dict(range=[0, 105]), height=340, showlegend=False)
                st.plotly_chart(fig_prob, use_container_width=True)

                with st.expander("🧾 Fitur Turunan yang Dihitung Otomatis"):
                    st.dataframe(
                        X_input[["sem1_approval_rate", "sem2_approval_rate", "grade_change"]].round(3),
                        use_container_width=True,
                        hide_index=True,
                    )
