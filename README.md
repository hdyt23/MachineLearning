# Aplikasi Streamlit: EDA & Prediksi Risiko Dropout Mahasiswa

Aplikasi sederhana berbasis **Python + Streamlit** yang diadaptasi dari notebook `dropout-or-graduate-student-success-eda.ipynb` dan dilengkapi alur **CRISP-DM** (EDA → Feature Engineering → Perbandingan 3 Model & Tuning → Evaluasi → Prediksi).

## Struktur Folder
```text
student-dropout-app/
├── app.py               # Aplikasi web Streamlit (3 tab: EDA, Model & Evaluasi, Prediksi)
├── train_model.py       # Script training 3 algoritma + GridSearchCV + simpan model
├── requirements.txt     # Daftar library Python yang dibutuhkan
├── README.md            # Panduan penggunaan
└── data/                # (Opsional) taruh file CSV dataset di sini
```

## Cara Menjalankan (Windows / VS Code Terminal)

1. **Install Python** (versi 3.10–3.12) jika belum ada, centang *"Add python.exe to PATH"* saat instalasi.
2. **Masuk ke folder proyek**, lalu install library:
   ```bash
   pip install -r requirements.txt
   ```
3. **Siapkan dataset CSV**:
   - Download *Predict Students' Dropout and Academic Success* dari Kaggle/UCI.
   - Simpan sebagai `data/student_dropout_academic_success.csv`, **atau** langsung upload lewat sidebar aplikasi nanti.
4. **(Opsional) Latih model dari terminal:**
   ```bash
   python train_model.py
   ```
   Perintah ini menghasilkan `model_dropout.joblib` dan `model_metrics.json`.
   *(Kamu juga bisa melatih model langsung lewat tombol di tab **Model & Evaluasi** di dalam aplikasi.)*
5. **Jalankan aplikasi Streamlit:**
   ```bash
   streamlit run app.py
   ```
   Browser akan terbuka otomatis di `http://localhost:8501`.

## Algoritma yang Dibandingkan
1. Logistic Regression
2. Decision Tree
3. Random Forest

Semua menggunakan `Pipeline` (`SimpleImputer` + `StandardScaler` untuk Logistic Regression), **Stratified 5-Fold Cross-Validation**, `GridSearchCV` dengan skor **F1-Macro**, serta fitur turunan:
- `sem1_approval_rate`: rasio MK lulus / MK diambil (Semester 1)
- `sem2_approval_rate`: rasio MK lulus / MK diambil (Semester 2)
- `grade_change`: perubahan rata-rata nilai Semester 2 − Semester 1
