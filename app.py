import json
from datetime import date

import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

FEATURES = ["ph", "kelembapan", "suhu", "N", "P", "K"]
st.set_page_config(page_title="Smart Soil Monitoring", page_icon="🌱", layout="wide")

st.markdown(
    """
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

        html, body, [class*="css"] {
            font-family: 'Plus Jakarta Sans', sans-serif !important;
        }

        .stApp {
            background: linear-gradient(180deg, #F3F7F4 0%, #F8FAF9 100%);
            color: #13221A;
        }

        /* Sembunyikan elemen bawaan Streamlit agar lebih mirip web app modern */
        header[data-testid="stHeader"],
        div[data-testid="stToolbar"],
        div[data-testid="stDecoration"],
        #MainMenu,
        footer {
            display: none !important;
        }

        .block-container {
            padding-top: 1.5rem !important;
            padding-bottom: 3rem !important;
            max-width: 1220px;
        }

        /* Topbar modern */
        .app-topbar {
            display: flex;
            flex-wrap: wrap;
            justify-content: space-between;
            align-items: center;
            gap: 1rem;
            background: #FFFFFF;
            border: 1px solid #E2ECE6;
            border-radius: 18px;
            padding: 1.15rem 1.5rem;
            margin-bottom: 1.25rem;
            box-shadow: 0 8px 24px rgba(19, 34, 26, 0.04);
        }

        .app-title {
            font-size: 1.4rem;
            font-weight: 800;
            letter-spacing: -0.02em;
            color: #13221A;
            margin: 0;
        }

        .app-subtitle {
            font-size: 0.88rem;
            color: #566B60;
            margin: 0.2rem 0 0 0;
        }

        .eco-badge {
            display: inline-flex;
            align-items: center;
            gap: 0.45rem;
            background: #E8F5EE;
            color: #1B6B43;
            border: 1px solid #C5E4D3;
            font-size: 0.8rem;
            font-weight: 700;
            padding: 0.45rem 0.9rem;
            border-radius: 999px;
        }

        /* Pill tabs ala dashboard modern */
        div[data-baseweb="tab-list"] {
            background: #E8EFEA;
            padding: 0.35rem;
            border-radius: 14px;
            gap: 0.3rem;
            border-bottom: none !important;
            margin-bottom: 1.1rem;
        }

        button[data-baseweb="tab"] {
            border-radius: 10px !important;
            padding: 0.52rem 1.15rem !important;
            font-weight: 600 !important;
            font-size: 0.9rem !important;
            color: #495E53 !important;
            background: transparent !important;
            border: none !important;
        }

        button[data-baseweb="tab"][aria-selected="true"] {
            background: #FFFFFF !important;
            color: #13221A !important;
            box-shadow: 0 3px 10px rgba(19, 34, 26, 0.07) !important;
        }

        div[data-baseweb="tab-highlight"] {
            display: none !important;
        }

        /* Metric cards */
        div[data-testid="stMetric"] {
            background: #FFFFFF;
            border: 1px solid #E2ECE6;
            border-top: 4px solid #2D6A4F;
            border-radius: 16px;
            padding: 1rem 1.15rem;
            box-shadow: 0 6px 18px rgba(19, 34, 26, 0.03);
        }

        div[data-testid="stMetricLabel"] {
            color: #566B60 !important;
            font-weight: 600 !important;
            font-size: 0.82rem !important;
        }

        div[data-testid="stMetricValue"] {
            color: #13221A !important;
            font-weight: 800 !important;
            font-size: 1.65rem !important;
        }

        /* Section card helper */
        .section-card {
            background: #FFFFFF;
            border: 1px solid #E2ECE6;
            border-radius: 18px;
            padding: 1.15rem 1.35rem;
            margin-bottom: 1rem;
            box-shadow: 0 6px 18px rgba(19, 34, 26, 0.03);
        }

        .section-heading {
            font-size: 1.02rem;
            font-weight: 700;
            color: #13221A;
            margin: 0 0 0.75rem 0;
        }

        .rec-box {
            background: #F4F9F6;
            border: 1px solid #D5E7DC;
            border-left: 4px solid #2D6A4F;
            border-radius: 14px;
            padding: 1rem 1.2rem;
            margin-top: 0.75rem;
        }

        .rec-box ul {
            margin: 0.4rem 0 0 0;
            padding-left: 1.2rem;
        }

        .rec-box li {
            margin-bottom: 0.3rem;
            color: #1E3328;
        }

        .stButton > button,
        .stDownloadButton > button,
        div[data-testid="stFormSubmitButton"] > button {
            background: linear-gradient(135deg, #1B4332 0%, #2D6A4F 100%) !important;
            color: #FFFFFF !important;
            border: none !important;
            border-radius: 11px !important;
            padding: 0.52rem 1.15rem !important;
            font-weight: 600 !important;
            box-shadow: 0 4px 12px rgba(27, 67, 50, 0.16) !important;
        }

        .stButton > button:hover,
        .stDownloadButton > button:hover,
        div[data-testid="stFormSubmitButton"] > button:hover {
            filter: brightness(1.07);
        }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_model():
    try:
        return joblib.load("models/model.pkl")
    except Exception:
        from sklearn.tree import DecisionTreeClassifier

        df_train = pd.read_csv("data/soil_data.csv")
        features = ["ph", "kelembapan", "suhu", "N", "P", "K"]
        target_col = "status" if "status" in df_train.columns else df_train.columns[-1]

        clf = DecisionTreeClassifier(random_state=42)
        clf.fit(df_train[features], df_train[target_col])
        return clf


@st.cache_data
def load_data():
    data = pd.read_csv("data/soil_data.csv")
    data["tanggal"] = pd.to_datetime(data["tanggal"], errors="coerce")
    return data


def rekomendasi(r):
    out = []
    if r["kelembapan"] < 40:
        out.append("Tanah kering: irigasi tetes/sore hari agar hemat air.")
    elif r["kelembapan"] > 70:
        out.append("Tanah terlalu basah: perbaiki drainase, tunda penyiraman.")
    if r["ph"] < 6.0:
        out.append("pH asam: tambahkan kapur pertanian (dolomit) secukupnya.")
    elif r["ph"] > 7.0:
        out.append("pH basa: tambahkan bahan organik/kompos.")
    if r["N"] < 40:
        out.append("Nitrogen rendah: beri pupuk N/kompos sesuai dosis.")
    if r["P"] < 25:
        out.append("Fosfor rendah: beri pupuk P secukupnya.")
    if r["K"] < 40:
        out.append("Kalium rendah: beri pupuk K secukupnya.")
    return out or ["Kondisi baik: pertahankan, pantau berkala."]


def style_plotly(fig, height=290, y_title=""):
    fig.update_layout(
        height=height,
        margin=dict(l=12, r=12, t=20, b=12),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Plus Jakarta Sans, sans-serif", color="#1E3328", size=12),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0,
            title_text="",
        ),
    )
    fig.update_xaxes(showgrid=False, linecolor="#DCE6E0")
    fig.update_yaxes(
        showgrid=True,
        gridcolor="#EDF2EF",
        zeroline=False,
        title_text=y_title,
    )
    return fig


model = load_model()
if "df" not in st.session_state:
    st.session_state.df = load_data().copy()
df = st.session_state.df
df["tanggal"] = pd.to_datetime(df["tanggal"], errors="coerce")


def classify(d):
    return model.predict(d[FEATURES])


st.markdown(
    """
    <div class="app-topbar">
        <div>
            <div class="app-title">🌱 Smart Soil Monitoring</div>
            <div class="app-subtitle">Pemantauan kesehatan tanah berbasis AI ringan • Green Computing &amp; Sustainable AI</div>
        </div>
        <div class="eco-badge">● Sustainable AI • Low-Carbon Inference</div>
    </div>
    """,
    unsafe_allow_html=True,
)

t1, t2, t3, t4, t5 = st.tabs(["Dashboard", "Data", "Prediksi AI", "Laporan", "Green Metrics"])

with t1:
    df_valid = df.dropna(subset=["tanggal"])
    latest = df_valid.sort_values("tanggal").groupby("lokasi").tail(1)
    c = st.columns(4)
    c[0].metric("Lokasi terpantau", df["lokasi"].nunique())
    c[1].metric("Rata-rata kelembapan", f"{df['kelembapan'].mean():.1f}%")
    c[2].metric("Rata-rata pH", f"{df['ph'].mean():.2f}")
    c[3].metric("Lokasi kritis (terbaru)", int((latest["status"] == "Kritis").sum()))

    st.markdown("<div class='section-card'><div class='section-heading'>Tren kelembapan tanah</div>", unsafe_allow_html=True)
    trend_df = (
        df_valid.groupby(["tanggal", "lokasi"], as_index=False)["kelembapan"]
        .mean()
        .sort_values("tanggal")
    )
    fig_trend = px.line(
        trend_df,
        x="tanggal",
        y="kelembapan",
        color="lokasi",
        markers=True,
        color_discrete_sequence=["#1B4332", "#40916C", "#74C69D", "#E07A5F", "#3D5A80"],
    )
    st.plotly_chart(style_plotly(fig_trend, height=300, y_title="Kelembapan (%)"), use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)

    a, b = st.columns(2)
    with a:
        st.markdown("<div class='section-card'><div class='section-heading'>Distribusi status tanah</div>", unsafe_allow_html=True)
        status_df = df["status"].value_counts().reset_index()
        status_df.columns = ["status", "jumlah"]
        fig_status = px.bar(
            status_df,
            x="status",
            y="jumlah",
            color="status",
            color_discrete_map={"Baik": "#2D6A4F", "Perlu Perhatian": "#E9A825", "Kritis": "#D64550"},
        )
        fig_status.update_layout(showlegend=False)
        st.plotly_chart(style_plotly(fig_status, height=250, y_title="Jumlah data"), use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with b:
        st.markdown("<div class='section-card'><div class='section-heading'>Rata-rata NPK per lokasi</div>", unsafe_allow_html=True)
        npk_df = df.groupby("lokasi", as_index=False)[["N", "P", "K"]].mean().melt(
            id_vars="lokasi", var_name="unsur", value_name="nilai"
        )
        fig_npk = px.bar(
            npk_df,
            x="lokasi",
            y="nilai",
            color="unsur",
            barmode="group",
            color_discrete_sequence=["#2D6A4F", "#52B788", "#95D5B2"],
        )
        st.plotly_chart(style_plotly(fig_npk, height=250, y_title="Rata-rata kadar"), use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

with t2:
    st.markdown("<div class='section-card'><div class='section-heading'>Tambah data pengukuran</div>", unsafe_allow_html=True)
    with st.form("tambah"):
        c = st.columns(4)
        lok = c[0].text_input("Lokasi", "Lahan A")
        tgl = c[1].date_input("Tanggal", date.today())
        ph = c[2].number_input("pH", 3.0, 10.0, 6.5)
        kel = c[3].number_input("Kelembapan (%)", 0.0, 100.0, 50.0)
        c = st.columns(4)
        su = c[0].number_input("Suhu (°C)", 0.0, 50.0, 27.0)
        n = c[1].number_input("N", 0.0, 200.0, 50.0)
        p = c[2].number_input("P", 0.0, 200.0, 30.0)
        k = c[3].number_input("K", 0.0, 200.0, 50.0)
        if st.form_submit_button("Simpan"):
            row = pd.DataFrame(
                [
                    {
                        "tanggal": pd.to_datetime(tgl),
                        "lokasi": lok,
                        "ph": ph,
                        "kelembapan": kel,
                        "suhu": su,
                        "N": n,
                        "P": p,
                        "K": k,
                    }
                ]
            )
            row["status"] = classify(row)
            st.session_state.df = pd.concat([df, row], ignore_index=True)
            st.rerun()

    up = st.file_uploader("Atau unggah CSV (kolom: tanggal, lokasi, ph, kelembapan, suhu, N, P, K)", type="csv")
    if up and st.button("Impor CSV"):
        new = pd.read_csv(up)
        new["tanggal"] = pd.to_datetime(new["tanggal"], errors="coerce")
        new["status"] = classify(new)
        st.session_state.df = pd.concat([df, new], ignore_index=True)
        st.rerun()
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("<div class='section-card'><div class='section-heading'>Dataset pengukuran tanah</div>", unsafe_allow_html=True)
    st.dataframe(df.sort_values("tanggal", ascending=False, na_position="last"), use_container_width=True)
    if st.button("Reset ke data demo"):
        st.session_state.df = load_data().copy()
        st.rerun()
    st.markdown("</div>", unsafe_allow_html=True)

with t3:
    st.markdown("<div class='section-card'><div class='section-heading'>Klasifikasi kesehatan tanah + rekomendasi</div>", unsafe_allow_html=True)
    c = st.columns(3)
    r = {
        "ph": c[0].slider("pH", 3.0, 10.0, 6.5, 0.1),
        "kelembapan": c[1].slider("Kelembapan (%)", 0, 100, 50),
        "suhu": c[2].slider("Suhu (°C)", 5, 45, 27),
        "N": c[0].slider("Nitrogen", 0, 150, 50),
        "P": c[1].slider("Fosfor", 0, 100, 30),
        "K": c[2].slider("Kalium", 0, 150, 50),
    }
    X = pd.DataFrame([r])
    pred = model.predict(X)[0]
    proba = model.predict_proba(X)[0]

    {"Baik": st.success, "Perlu Perhatian": st.warning, "Kritis": st.error}[pred](f"Status tanah: **{pred}**")

    proba_df = pd.DataFrame({"Kelas": model.classes_, "Probabilitas": proba})
    fig_proba = go.Figure(
        go.Bar(
            x=proba_df["Kelas"],
            y=proba_df["Probabilitas"],
            text=[f"{val:.0%}" for val in proba_df["Probabilitas"]],
            textposition="outside",
            marker_color="#2D6A4F",
        )
    )
    fig_proba.update_yaxes(range=[0, 1.15])
    st.plotly_chart(style_plotly(fig_proba, height=240, y_title="Probabilitas"), use_container_width=True)

    items_html = "".join(f"<li>{item}</li>" for item in rekomendasi(r))
    st.markdown(f"<div class='rec-box'><strong>Rekomendasi tindakan:</strong><ul>{items_html}</ul></div>", unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)

with t4:
    st.markdown("<div class='section-card'><div class='section-heading'>Laporan ringkasan</div>", unsafe_allow_html=True)
    df_valid = df.dropna(subset=["tanggal"])
    latest = df_valid.sort_values("tanggal").groupby("lokasi").tail(1).copy()
    latest["rekomendasi"] = latest.apply(lambda x: " ".join(rekomendasi(x)), axis=1)
    st.dataframe(latest[["lokasi", "tanggal", "status", "ph", "kelembapan", "rekomendasi"]], use_container_width=True)
    st.download_button("Unduh laporan (CSV)", latest.to_csv(index=False).encode(), "laporan_tanah.csv", "text/csv")
    st.markdown("</div>", unsafe_allow_html=True)

with t5:
    st.markdown("<div class='section-card'><div class='section-heading'>Efisiensi komputasi</div>", unsafe_allow_html=True)
    with open("models/metrics.json", "r", encoding="utf-8") as f:
        m = json.load(f)
    st.write(f"Model terpilih: **{m['model_terpilih']}** (model ringan, tanpa GPU).")
    st.dataframe(pd.DataFrame({k: v for k, v in m.items() if isinstance(v, dict)}).T, use_container_width=True)

    emisi = m.get("emisi_training_kgCO2e")
    if emisi is not None:
        st.info(
            f"Emisi training (CodeCarbon): {emisi:.2e} kgCO2e "
            f"(diukur saat proses training model)."
        )
    else:
        st.info("Emisi training (CodeCarbon): belum tercatat.")

    st.markdown(
        "**Upaya hemat energi:** model kecil & terkompresi, training dilakukan sekali (offline), "
        "aplikasi hanya melakukan inferensi, data & model di-cache."
    )
    st.markdown(
        "**Manfaat lingkungan:** irigasi tepat waktu (hemat air), pupuk tepat dosis (kurangi pencemaran), "
        "pencegahan degradasi lahan."
    )
    st.markdown("</div>", unsafe_allow_html=True)
