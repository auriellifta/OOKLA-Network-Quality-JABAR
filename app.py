"""
Aplikasi Interaktif: Sistem Prediksi dan Simulasi Kualitas Jaringan Internet
Mata Kuliah: Probabilitas dan Statistika (INF12107) - Teknik Informatika
Studi Kasus: 27 Kabupaten/Kota di Provinsi Jawa Barat (Dataset Ookla Speedtest)
"""

import os
import json
import pickle
import re
from base64 import b64encode
from math import ceil
from pathlib import Path
import pandas as pd
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns

# Konfigurasi Halaman Streamlit
st.set_page_config(
    page_title="Prediksi Kualitas Jaringan Internet Jabar",
    layout="wide",
    initial_sidebar_state="auto"
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, 'dataset_cleaned.csv')
MODEL_PKL_PATH = os.path.join(BASE_DIR, 'model_regresi.pkl')
PARAM_JSON_PATH = os.path.join(BASE_DIR, 'model_regresi_parameters.json')
VIS_DIR = os.path.join(BASE_DIR, 'visualisasi')

# 1. Memuat Data dan Parameter Model
@st.cache_data
def load_data():
    if os.path.exists(DATA_PATH):
        return pd.read_csv(DATA_PATH)
    return None

@st.cache_data
def load_model_params():
    if os.path.exists(PARAM_JSON_PATH):
        with open(PARAM_JSON_PATH, 'r') as f:
            return json.load(f)
    return None


def _prediction_chart(data, slope, intercept, speed, prediction, actual):
    x_data = data["kecepatan_mobile_mean"]
    y_data = data["kecepatan_fixed_mean"]
    step = 25
    x_max = step * ceil(max(x_data.max(), speed, 100) / step)
    y_max = step * ceil(max(y_data.max(), intercept + slope * x_max, prediction) / step)
    left, right, top, bottom = 42, 460, 12, 180

    def x(value):
        return left + value / x_max * (right - left)

    def y(value):
        return bottom - value / y_max * (bottom - top)

    y_ticks = "".join(
        f'<path class="plot-grid" d="M{left} {y(tick):g}H{right}"/>'
        f'<text x="{left - 8}" y="{y(tick):g}" text-anchor="end" dominant-baseline="middle">{tick}</text>'
        for tick in range(0, y_max + 1, step)
    )
    x_ticks = "".join(
        f'<text x="{x(tick):g}" y="{bottom + 20}" text-anchor="middle">{tick}</text>'
        for tick in range(0, x_max + 1, step)
    )
    observations = "".join(
        f'<circle cx="{x(mobile):.2f}" cy="{y(fixed):.2f}" r="2.2"/>'
        for mobile, fixed in zip(x_data, y_data)
    )
    mark_x, mark_y = x(speed), y(prediction)
    actual_mark = ""
    if actual is not None:
        actual_y = y(actual)
        actual_mark = (
            f'<path class="plot-gap" d="M{mark_x:.2f} {mark_y:.2f}V{actual_y:.2f}"/>'
            f'<circle class="plot-actual" cx="{mark_x:.2f}" cy="{actual_y:.2f}" r="5"/>'
        )

    # st.html sanitizes inline SVG, so render the standalone plot as an image.
    svg = f"""
    <svg xmlns="http://www.w3.org/2000/svg" width="480" height="208" viewBox="0 0 480 208">
        <style>
            :root {{
                --tick: #525852;
                --grid: #e2e3dc;
                --accent: #253d39;
                --point: #8ba69a;
                --surface: #fffefb;
            }}
            @media (prefers-color-scheme: dark) {{
                :root {{
                    --tick: #b8c6bf;
                    --grid: #41544a;
                    --accent: #b7d8c7;
                    --point: #77988a;
                    --surface: #212e29;
                }}
            }}
            text {{ font: 13px system-ui, sans-serif; fill: var(--tick); }}
            .plot-grid {{ stroke: var(--grid); }}
            .plot-trend {{ stroke: var(--accent); stroke-width: 1.75; }}
            .plot-gap {{ stroke: var(--accent); stroke-dasharray: 2 2; }}
            .plot-observations {{ fill: var(--point); }}
            .plot-predicted {{ fill: var(--accent); stroke: var(--surface); stroke-width: 1.5; }}
            .plot-actual {{ fill: var(--surface); stroke: var(--accent); stroke-width: 1.5; }}
        </style>
        {y_ticks}{x_ticks}
        <g class="plot-observations">{observations}</g>
        <path class="plot-trend" d="M{x(max(0, -intercept / slope)):.2f} {y(max(0, intercept)):.2f}L{right} {y(intercept + slope * x_max):.2f}"/>
        {actual_mark}
        <circle class="plot-predicted" cx="{mark_x:.2f}" cy="{mark_y:.2f}" r="5"/>
    </svg>
    """
    image = b64encode(svg.encode()).decode("ascii")

    return f"""
    <figure id="grafik-prediksi" class="prediction-figure">
        <figcaption>
            <h3>Grafik prediksi</h3>
            <p>{len(data)} pengukuran Ookla Speedtest di Jawa Barat</p>
            <ul class="plot-legend">
                <li><i class="plot-dot"></i> Pengukuran historis</li>
                <li><i class="plot-line"></i> Model regresi</li>
                <li><i class="plot-predicted"></i> Prediksi saat ini</li>
                {'<li><i class="plot-actual"></i> Fixed terukur</li>' if actual is not None else ''}
            </ul>
        </figcaption>
        <div class="plot-area">
            <p>Fixed broadband (Mbps)</p>
            <img src="data:image/svg+xml;base64,{image}" width="480" height="208"
                 alt="Diagram pencar kecepatan unduh mobile dan fixed, dengan garis regresi dan posisi prediksi saat ini">
            <p>Mobile (Mbps)</p>
        </div>
    </figure>
    """

def _plain_cell(value):
    """Format one cell as text and escape markdown, which st.table would interpret."""
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    return re.sub(r"([\\`*_>~|\[\]])", r"\\\1", str(value))


def _data_table(frame, key):
    """Render a table whose headers can be centered (st.dataframe draws on a canvas)."""
    plain = frame.map(_plain_cell)
    plain.columns = [_plain_cell(column) for column in frame.columns]
    with st.container(key=f"data-table-{key}"):
        st.table(plain, border="horizontal", hide_index=True)


df = load_data()
params = load_model_params()

if os.path.exists(MODEL_PKL_PATH):
    with open(MODEL_PKL_PATH, 'rb') as f:
        model = pickle.load(f)
else:
    model = None

st.html(Path(BASE_DIR) / ".streamlit" / "dashboard.css")

st.html("""
<header class="dashboard-intro">
    <div>
        <p class="dashboard-kicker">Ookla Speedtest</p>
        <h1>Kualitas jaringan internet</h1>
    </div>
    <p class="dashboard-scope">Jawa Barat <span>27 kabupaten dan kota</span></p>
</header>
""")

st.sidebar.html("""
<div class="sidebar-brand">
    <p>Analisis Ookla</p>
    <p>Jawa Barat</p>
</div>
""")
PREDIKSI, EVALUASI, STATISTIK, PROBABILITAS, GALERI = (
    "Kalkulator prediksi",
    "Evaluasi model",
    "Statistik dan korelasi",
    "Probabilitas dan hipotesis",
    "Galeri grafik",
)
menu = st.sidebar.radio(
    "Halaman", (PREDIKSI, EVALUASI, STATISTIK, PROBABILITAS, GALERI),
    width="stretch",
)

# ==============================================================================
# MENU 1: KALKULATOR & PREDIKSI INTERAKTIF
# ==============================================================================
if menu == PREDIKSI:
    st.header(PREDIKSI)

    col_input, col_result = st.columns([1, 1.2], gap="large")
    
    with col_input:
        st.subheader("Data masukan")
        mode_input = st.radio(
            "Sumber data",
            ["Data kabupaten/kota", "Kecepatan kustom"],
            horizontal=True,
        )
        
        if mode_input == "Data kabupaten/kota" and df is not None:
            with st.container(key="prediction-filters"):
                region, period = st.columns([1.65, 1])
                kab_pilihan = region.selectbox("Kabupaten/kota", sorted(df['kabupaten_kota'].unique()))
                df_kab = df[df['kabupaten_kota'] == kab_pilihan].sort_values('tahun')
                tahun_pilihan = period.selectbox("Tahun", sorted(df_kab['tahun'].unique(), reverse=True))
            
            row_selected = df_kab[df_kab['tahun'] == tahun_pilihan].iloc[0]
            input_speed = float(row_selected['kecepatan_mobile_mean'])
            actual_fixed = float(row_selected['kecepatan_fixed_mean'])
            st.html(f"""
            <dl class="reading-grid reading-grid--observed">
                <div><dt>Mobile terukur</dt><dd>{input_speed:.2f} Mbps</dd></div>
                <div><dt>Fixed terukur</dt><dd>{actual_fixed:.2f} Mbps</dd></div>
            </dl>
            """)
        else:
            actual_fixed = None
            input_speed = st.slider(
                "Kecepatan unduh mobile (Mbps)",
                min_value=5.0,
                max_value=100.0,
                value=25.0,
                step=0.5
            )

        # Rumus: Y = a + b * X
        a = params['intercept_a'] if params else -0.9905
        b = params['slope_b'] if params else 1.1995
        pred_fixed = a + b * input_speed
        mae = params["mae_test"]

        with st.expander("Rumus dan galat model"):
            st.latex(rf"\hat{{Y}} = {a:.4f} + {b:.4f} \cdot X")
            st.latex(rf"\hat{{Y}} = ({a:.4f}) + ({b:.4f}) \times ({input_speed:.2f}) = \mathbf{{{pred_fixed:.2f}\text{{ Mbps}}}}")
            st.caption(f"MAE pada data uji: {mae:.2f} Mbps")

    with col_result:
        st.subheader("Hasil prediksi")

        if pred_fixed < 20:
            kategori = "Cukup / Standar Rendah"
        elif pred_fixed < 40:
            kategori = "Sedang / Memadai"
        elif pred_fixed < 70:
            kategori = "Cepat"
        else:
            kategori = "Sangat Cepat"

        st.html(f"""
        <div class="prediction-result">
            <div>
                <p class="dashboard-kicker">Unduh fixed broadband</p>
                <p class="prediction-value">{pred_fixed:.2f} <span>Mbps</span></p>
            </div>
            <div class="prediction-range">
                <p><strong>{kategori}</strong></p>
                <p>{max(0, pred_fixed - mae):.2f}–{pred_fixed + mae:.2f} Mbps</p>
                <p class="prediction-range-label">Prediksi ± MAE uji</p>
            </div>
        </div>
        """)

        if df is not None:
            st.html(_prediction_chart(df, b, a, input_speed, pred_fixed, actual_fixed))

        if actual_fixed is not None:
            selisih = abs(pred_fixed - actual_fixed)
            akurasi_kasus = max(0, 100 - (selisih / actual_fixed * 100))
            st.html(f"""
            <dl class="reading-grid">
                <div><dt>Galat absolut</dt><dd>{selisih:.2f} Mbps</dd></div>
                <div><dt>Aktual − prediksi</dt><dd>{actual_fixed - pred_fixed:+.2f} Mbps</dd></div>
                <div><dt>Kecocokan estimasi</dt><dd>{akurasi_kasus:.1f}%</dd></div>
            </dl>
            """)

# ==============================================================================
# MENU 2: LOGIKA TRAINING & TESTING (MODEL EVALUATION)
# ==============================================================================
elif menu == EVALUASI:
    st.header(EVALUASI)
    st.write("""
    Dataset 216 observasi dibagi menjadi **80% Data Latih (Training)** dan **20% Data Uji (Testing)** 
    menggunakan `train_test_split(..., test_size=0.20, random_state=42)` untuk melatih model dan menguji kemampuannya pada data independen.
    """)
    
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total observasi", f"{params['n_train'] + params['n_test']}")
    m2.metric("Data latih (80%)", f"{params['n_train']}")
    m3.metric("Data uji (20%)", f"{params['n_test']}")
    m4.metric("R² data uji", f"{params['r2_test']*100:.2f}%")

    st.subheader("Performa pada data latih dan uji")
    eval_table = pd.DataFrame([
        (
            "R²",
            f"{params['r2_train']:.4f} ({params['r2_train']*100:.2f}%)",
            f"{params['r2_test']:.4f} ({params['r2_test']*100:.2f}%)",
            "Proporsi variansi yang dijelaskan",
        ),
        (
            "MAE",
            "6.62 Mbps",
            f"{params['mae_test']:.2f} Mbps",
            "Rata-rata galat absolut",
        ),
        (
            "RMSE",
            "9.46 Mbps",
            f"{params['rmse_test']:.2f} Mbps",
            "Akar rata-rata kuadrat galat",
        ),
    ], columns=["Metrik", "Latih (80%)", "Uji (20%)", "Keterangan"])
    _data_table(eval_table, "evaluation")

    col_kiri, col_kanan = st.columns([1, 1.35], gap="large")
    with col_kiri:
        st.markdown("""
        **Evaluasi Kinerja dan Stabilitas Model:**

        1. **Bebas Overfitting**: Nilai $R^2$ pada data testing (**87.22%**) tidak anjlok dibandingkan data training (**72.71%**).
        2. **Generalisasi Model Terbukti**: Rata-rata margin kesalahan tebakan (MAE) pada data pengujian baru hanya **5.93 Mbps**, membuktikan logika model regresi ini sangat handal dan stabil.
        """)
        
    with col_kanan:
        st.subheader("Sebaran data dan garis regresi")
        img_reg_path = os.path.join(VIS_DIR, '07_model_regresi_train_test.png')
        if os.path.exists(img_reg_path):
            st.image(img_reg_path, caption="Grafik Sebaran Data Training (Biru), Data Testing (Oranye), dan Garis Regresi Model (Merah)")

# ==============================================================================
# MENU 3: STATISTIK DESKRIPTIF & KORELASI
# ==============================================================================
elif menu == STATISTIK:
    st.header(STATISTIK)

    tab_stat, tab_corr = st.tabs(["Statistik deskriptif", "Korelasi Pearson"])
    
    with tab_stat:
        desc_path = os.path.join(BASE_DIR, 'tabel_statistik_deskriptif.csv')
        if os.path.exists(desc_path):
            df_desc = pd.read_csv(desc_path)
            with st.container(border=True):
                st.subheader("Ringkasan pengukuran")
                st.caption("216 observasi di Jawa Barat")
                _data_table(
                    df_desc[["Variabel", "N", "Mean", "Median", "Std Dev"]].rename(
                        columns={"Mean": "Rata-rata", "Std Dev": "Simpangan baku"}
                    ),
                    "summary",
                )
                with st.expander("Tabel lengkap: rentang, kuartil, dan distribusi"):
                    _data_table(df_desc, "full-statistics")

        with st.container(key="statistics-notes"):
            st.subheader("Yang terlihat dari data")
            st.markdown("""
            **Rata-rata.** Kecepatan fixed broadband (31.15 Mbps) lebih tinggi daripada mobile (26.43 Mbps).

            **Sebaran.** Simpangan baku fixed broadband (18.92 Mbps) lebih besar daripada mobile (13.55 Mbps), menunjukkan kesenjangan infrastruktur serat optik antarkota.

            **Bentuk distribusi.** Skewness positif (+0.78 untuk mobile dan +1.42 untuk fixed) menunjukkan bahwa sebagian besar pengukuran berada di kecepatan menengah ke bawah, dengan ekor ditarik oleh kota metropolitan berkecepatan tinggi.
            """)
        
    with tab_corr:
        st.subheader("Hasil Uji Korelasi Pearson (Uji Hipotesis)")
        c1, c2, c3 = st.columns(3)
        c1.metric("Koefisien korelasi (r)", "+0.8758")
        c1.caption("Positif, sangat kuat")
        c2.metric("Koefisien determinasi (R²)", "76.70%")
        c2.caption("Varians terjelaskan")
        c3.metric("Nilai p", "1.26e-69")
        c3.caption("Signifikan (p < 0.001)")
        
        st.markdown("""
        **Keputusan Uji Statistik (Tingkat Signifikansi $\\alpha = 0.05$):**

        1. Karena $p\\text{-value} < 0.001 < 0.05$ dan $t_{\\text{hitung}} = 26.54 > t_{\\text{tabel}} = 1.97$, maka **Tolak $H_0$**.
        2. **Kesimpulan**: Terdapat hubungan linear positif yang **sangat kuat dan signifikan** antara kecepatan internet mobile dan fixed broadband di Provinsi Jawa Barat.
        """)
        
        heatmap_path = os.path.join(VIS_DIR, '06_heatmap_korelasi_pearson.png')
        if os.path.exists(heatmap_path):
            st.image(heatmap_path, width=700, caption="Matriks Heatmap Korelasi Pearson Seluruh Variabel")

# ==============================================================================
# MENU 4: SIMULASI PROBABILITAS & UJI HIPOTESIS
# ==============================================================================
elif menu == PROBABILITAS:
    st.header(PROBABILITAS)
    st.write("""
    Bagian ini menyajikan analisis karakteristik distribusi probabilitas, estimasi selang kepercayaan (*confidence interval*) 
    parameter populasi, simulasi numerik Monte Carlo, serta pengujian hipotesis komparatif antara mobile broadband dan fixed broadband.
    """)
    
    tab_est, tab_hip, tab_sim = st.tabs(["Estimasi parameter", "Uji hipotesis", "Simulasi Monte Carlo"])
    
    with tab_est:
        st.subheader("Estimasi parameter dan interval kepercayaan")
        est_file = os.path.join(BASE_DIR, 'tabel_estimasi_parameter.csv')
        if os.path.exists(est_file):
            df_est = pd.read_csv(est_file)
            _data_table(df_est, "estimation")
            
        st.markdown("""
        **Interpretasi Estimasi Parameter:**

        1. **Mobile Broadband**: Rata-rata populasi diestimasi sebesar **26.43 Mbps** dengan margin standar error **0.922 Mbps**. Kami yakin 95% bahwa rata-rata kecepatan mobile sebenarnya di Jawa Barat berada pada rentang **[24.61, 28.25] Mbps**.
        2. **Fixed Broadband**: Rata-rata populasi diestimasi sebesar **31.15 Mbps** dengan standar error **1.287 Mbps**. Dengan tingkat kepercayaan 95%, rata-rata fixed broadband berada pada rentang **[28.61, 33.69] Mbps**.
        """)
        
    with tab_hip:
        st.subheader("Uji t berpasangan")
        st.markdown(r"""
        **Rumusan Hipotesis:**

        1. $H_0: \mu_{\text{fixed}} - \mu_{\text{mobile}} = 0$ (Tidak terdapat perbedaan rata-rata kecepatan antara Fixed dan Mobile broadband)
        2. $H_1: \mu_{\text{fixed}} - \mu_{\text{mobile}} > 0$ (Kecepatan Fixed Broadband secara signifikan lebih tinggi dibanding Mobile Broadband)
        """)
        
        hip_file = os.path.join(BASE_DIR, 'tabel_pengujian_hipotesis.csv')
        if os.path.exists(hip_file):
            df_hip = pd.read_csv(hip_file)
            _data_table(df_hip, "hypothesis")
            
        c_t1, c_t2, c_t3 = st.columns(3)
        c_t1.metric("Nilai t hitung", "7.2067")
        c_t1.caption("Derajat bebas: 215")
        c_t2.metric("Nilai p", "4.79e-12")
        c_t2.caption("Signifikan (p < 0.001)")
        c_t3.metric("Ukuran efek (Cohen's d)", "0.4904")
        c_t3.caption("Efek sedang")

        st.markdown(r"""
        **Keputusan Uji ($\alpha = 0.05$): Tolak $H_0$**.  
        Terdapat bukti empiris yang sangat kuat bahwa kecepatan Fixed Broadband secara signifikan lebih tinggi sebesar rata-rata **4.72 Mbps** dibandingkan Mobile Broadband di Jawa Barat.
        """)

    with tab_sim:
        st.subheader("Simulasi Monte Carlo (10.000 iterasi)")
        st.write("Simulasi menggunakan pembangkitan bilangan acak NumPy berdasarkan parameter distribusi empiris data Jawa Barat.")
        
        sim_file = os.path.join(BASE_DIR, 'tabel_simulasi_probabilitas.csv')
        if os.path.exists(sim_file):
            df_sim = pd.read_csv(sim_file)
            _data_table(df_sim, "simulation")
            
        threshold_user = st.slider("Coba Simulasi Ambang Batas Kecepatan (Mbps):", min_value=10, max_value=80, value=30, step=5)
        if df is not None:
            p_mob_emp = (df['kecepatan_mobile_mean'] >= threshold_user).mean() * 100
            p_fix_emp = (df['kecepatan_fixed_mean'] >= threshold_user).mean() * 100
            
            col_s1, col_s2 = st.columns(2)
            col_s1.metric(f"Peluang Mobile >= {threshold_user} Mbps", f"{p_mob_emp:.2f}%")
            col_s2.metric(f"Peluang Fixed >= {threshold_user} Mbps", f"{p_fix_emp:.2f}%")

# ==============================================================================
# MENU 5: GALERI VISUALISASI (EDA & SIMULASI)
# ==============================================================================
elif menu == GALERI:
    st.header(GALERI)
    st.write("Visualisasi resolusi tinggi (300 DPI) mencakup seluruh tahapan analisis dari eksplorasi, model regresi, hingga simulasi probabilitas.")
    
    pilihan_grafik = st.selectbox(
        "Pilih Visualisasi yang Ingin Ditampilkan:",
        [
            "1. Bar Chart Perbandingan Rata-rata 27 Kabupaten/Kota",
            "2. Histogram & Kurva Distribusi (KDE)",
            "3. Boxplot Sebaran & Deteksi Outlier",
            "4. Scatter Plot Hubungan Mobile vs Fixed",
            "5. Line Chart Tren Pertumbuhan Tahunan (2019 - 2026)",
            "6. Heatmap Matriks Korelasi Pearson",
            "7. Model Regresi Linear (Train vs Test)",
            "8. Residual Plot (Analisis Galat Sisaan)",
            "9. Fitting Distribusi Probabilitas (Normal vs Lognormal)",
            "10. Simulasi Probabilitas Monte Carlo (CDF)"
        ]
    )
    
    file_map = {
        "1. Bar Chart Perbandingan Rata-rata 27 Kabupaten/Kota": ("01_bar_chart_perbandingan_wilayah.png", "Menampilkan ranking kecepatan 27 kabupaten/kota di Jawa Barat. Kota Depok, Bogor, Bekasi, dan Bandung menempati posisi teratas."),
        "2. Histogram & Kurva Distribusi (KDE)": ("02_histogram_distribusi.png", "Menunjukkan bentuk distribusi data yang condong ke kanan (right-skewed) dengan ekor memanjang ke kecepatan tinggi."),
        "3. Boxplot Sebaran & Deteksi Outlier": ("03_boxplot_outlier.png", "Menampilkan kuartil data serta titik outlier merah di kota megapolitan pada tahun 2025-2026."),
        "4. Scatter Plot Hubungan Mobile vs Fixed": ("04_scatter_plot_hubungan.png", "Diagram pencar yang membuktikan adanya formasi linear positif yang kuat antara kedua variabel."),
        "5. Line Chart Tren Pertumbuhan Tahunan (2019 - 2026)": ("05_line_chart_tren_tahunan.png", "Lonjakan pertumbuhan kecepatan download lebih dari 4 kali lipat dari tahun 2019 hingga 2026."),
        "6. Heatmap Matriks Korelasi Pearson": ("06_heatmap_korelasi_pearson.png", "Matriks korelasi Pearson menunjukkan korelasi sangat kuat r = 0.876 antara mobile dan fixed broadband."),
        "7. Model Regresi Linear (Train vs Test)": ("07_model_regresi_train_test.png", "Garis regresi linear Y = -0.9905 + 1.1995X dilatih pada data training 80% dan diuji pada data testing 20% (R² test = 87.22%)."),
        "8. Residual Plot (Analisis Galat Sisaan)": ("08_residual_plot.png", "Menunjukkan sebaran galat (residuals) yang menyebar secara acak di sekitar garis nol (memenuhi asumsi homoskedastisitas)."),
        "9. Fitting Distribusi Probabilitas (Normal vs Lognormal)": ("09_fitting_distribusi_probabilitas.png", "Pencocokan distribusi empiris dengan kurva teoretis Normal dan Lognormal. Distribusi Lognormal terbukti lebih cocok untuk data kecepatan internet."),
        "10. Simulasi Probabilitas Monte Carlo (CDF)": ("10_simulasi_probabilitas_monte_carlo.png", "Fungsi distribusi kumulatif (CDF) dari 10.000 iterasi simulasi Monte Carlo untuk memprediksi probabilitas tercapainya target kecepatan internet di Jawa Barat.")
    }
    
    fname, caption = file_map[pilihan_grafik]
    fpath = os.path.join(VIS_DIR, fname)
    if os.path.exists(fpath):
        st.image(fpath, caption=caption, use_container_width=True)
    else:
        st.write(f"Grafik belum tersedia: {fname}")

st.html("""
<footer class="dashboard-footer">
    <span>Probabilitas dan Statistika (INF12107)</span>
    <span>Teknik Informatika</span>
</footer>
""")
