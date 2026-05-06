import streamlit as st
import numpy as np
import joblib
from datetime import datetime
import time

# ─── Page Config ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="CardioScan AI | Heart Disease Risk Analysis",
    page_icon="🫀",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─── Custom CSS — White / Light Clean Medical Theme ──────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700;800&family=Instrument+Serif:ital@0;1&display=swap');

*, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }

html, body, .stApp {
    background: #f4f6fb !important;
    font-family: 'Plus Jakarta Sans', sans-serif;
    color: #1a1d2e;
}

/* ── Sidebar ── */
section[data-testid="stSidebar"] {
    background: #ffffff !important;
    border-right: 1px solid #e4e8f0;
    padding-top: 0 !important;
    box-shadow: 2px 0 12px rgba(0,0,0,0.04);
}
section[data-testid="stSidebar"] > div {
    padding-top: 0 !important;
}

.sidebar-brand {
    background: linear-gradient(135deg, #1a56db 0%, #0e3fa8 100%);
    padding: 28px 24px 22px;
    margin-bottom: 8px;
    position: relative;
    overflow: hidden;
}
.sidebar-brand::before {
    content: '';
    position: absolute;
    bottom: -20px; right: -20px;
    width: 90px; height: 90px;
    background: rgba(255,255,255,0.08);
    border-radius: 50%;
}
.sidebar-brand::after {
    content: '';
    position: absolute;
    top: -30px; right: 30px;
    width: 60px; height: 60px;
    background: rgba(255,255,255,0.06);
    border-radius: 50%;
}
.sidebar-brand h1 {
    font-family: 'Plus Jakarta Sans', sans-serif;
    font-size: 20px;
    font-weight: 800;
    color: white;
    letter-spacing: -0.3px;
    margin-bottom: 4px;
}
.sidebar-brand p {
    font-size: 10px;
    color: rgba(255,255,255,0.65);
    letter-spacing: 2px;
    text-transform: uppercase;
}

.nav-section {
    padding: 16px 20px 8px;
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 2px;
    text-transform: uppercase;
    color: #94a3b8;
}

.patient-card {
    background: #f8faff;
    border: 1px solid #e2e8f5;
    border-radius: 12px;
    padding: 16px;
    margin: 12px 16px;
}
.patient-card .label {
    font-size: 10px;
    text-transform: uppercase;
    letter-spacing: 1.5px;
    color: #94a3b8;
    margin-bottom: 4px;
    font-weight: 600;
}
.patient-card .value {
    font-size: 14px;
    font-weight: 600;
    color: #1e293b;
}

/* ── Main Header ── */
.main-header {
    background: #ffffff;
    border-bottom: 1px solid #e4e8f0;
    padding: 24px 40px 22px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    box-shadow: 0 1px 8px rgba(0,0,0,0.05);
}
.main-header-title {
    font-family: 'Plus Jakarta Sans', sans-serif;
    font-size: 24px;
    font-weight: 800;
    color: #0f172a;
    letter-spacing: -0.5px;
}
.main-header-sub {
    font-size: 13px;
    color: #64748b;
    margin-top: 4px;
}
.badge {
    background: #eff6ff;
    border: 1px solid #bfdbfe;
    color: #1d4ed8;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 1px;
    padding: 6px 14px;
    border-radius: 20px;
    text-transform: uppercase;
}

/* ── Section Cards ── */
.section-card {
    background: #ffffff;
    border: 1px solid #e4e8f0;
    border-radius: 16px;
    padding: 24px 28px;
    margin-bottom: 20px;
    box-shadow: 0 1px 6px rgba(0,0,0,0.04);
}
.section-title {
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 2px;
    text-transform: uppercase;
    color: #64748b;
    margin-bottom: 20px;
    display: flex;
    align-items: center;
    gap: 8px;
}
.section-title::before {
    content: '';
    display: inline-block;
    width: 3px;
    height: 14px;
    background: linear-gradient(180deg, #1a56db, #0ea5e9);
    border-radius: 2px;
}

/* ── Inputs ── */
.stTextInput > div > div > input,
.stNumberInput > div > div > input,
.stSelectbox > div > div {
    background: #f8faff !important;
    border: 1.5px solid #e2e8f5 !important;
    border-radius: 10px !important;
    color: #1e293b !important;
    font-family: 'Plus Jakarta Sans', sans-serif !important;
    font-size: 14px !important;
    padding: 10px 14px !important;
    transition: all 0.2s;
}
.stTextInput > div > div > input:focus,
.stNumberInput > div > div > input:focus {
    border-color: #1a56db !important;
    box-shadow: 0 0 0 3px rgba(26,86,219,0.1) !important;
    background: #ffffff !important;
}
label[data-testid="stWidgetLabel"] {
    font-size: 11px !important;
    font-weight: 700 !important;
    letter-spacing: 1px !important;
    text-transform: uppercase !important;
    color: #64748b !important;
    margin-bottom: 6px !important;
}

/* ── Button ── */
.stButton > button {
    width: 100% !important;
    background: linear-gradient(135deg, #1a56db, #0e3fa8) !important;
    color: white !important;
    font-family: 'Plus Jakarta Sans', sans-serif !important;
    font-size: 14px !important;
    font-weight: 700 !important;
    letter-spacing: 1px !important;
    text-transform: uppercase !important;
    padding: 16px !important;
    border: none !important;
    border-radius: 12px !important;
    cursor: pointer !important;
    transition: all 0.2s !important;
    box-shadow: 0 4px 16px rgba(26,86,219,0.35) !important;
}
.stButton > button:hover {
    transform: translateY(-1px) !important;
    box-shadow: 0 8px 24px rgba(26,86,219,0.45) !important;
}

/* ── Result Cards ── */
.result-high {
    background: linear-gradient(135deg, #fff5f5, #fef2f2);
    border: 1.5px solid #fca5a5;
    border-radius: 16px;
    padding: 28px 32px;
    text-align: center;
    box-shadow: 0 4px 20px rgba(239,68,68,0.1);
}
.result-low {
    background: linear-gradient(135deg, #f0f9ff, #eff6ff);
    border: 1.5px solid #93c5fd;
    border-radius: 16px;
    padding: 28px 32px;
    text-align: center;
    box-shadow: 0 4px 20px rgba(26,86,219,0.08);
}
.result-icon { font-size: 48px; margin-bottom: 12px; }
.result-title {
    font-family: 'Plus Jakarta Sans', sans-serif;
    font-size: 20px;
    font-weight: 800;
    margin-bottom: 8px;
    letter-spacing: -0.3px;
}
.result-title.danger { color: #dc2626; }
.result-title.safe   { color: #1a56db; }
.result-sub { font-size: 13px; color: #64748b; line-height: 1.6; }

/* ── Metric Chips ── */
.metric-chip {
    background: #ffffff;
    border: 1.5px solid #e2e8f5;
    border-radius: 12px;
    padding: 16px 18px;
    text-align: center;
    margin-bottom: 12px;
    box-shadow: 0 1px 4px rgba(0,0,0,0.04);
    transition: all 0.2s;
}
.metric-chip:hover {
    border-color: #93c5fd;
    box-shadow: 0 4px 12px rgba(26,86,219,0.08);
}
.metric-chip .m-val {
    font-size: 26px;
    font-weight: 800;
    color: #0f172a;
}
.metric-chip .m-lab {
    font-size: 9px;
    letter-spacing: 1.5px;
    text-transform: uppercase;
    color: #94a3b8;
    margin-top: 4px;
    font-weight: 600;
}

/* ── Risk Bar ── */
.risk-bar-wrap { margin: 20px 0; }
.risk-bar-bg {
    background: #f1f5f9;
    border-radius: 50px;
    height: 8px;
    overflow: hidden;
    border: 1px solid #e2e8f0;
}
.risk-bar-fill {
    height: 100%;
    border-radius: 50px;
    transition: width 1s ease;
}

/* ── Disclaimer ── */
.disclaimer {
    background: #fffbeb;
    border: 1px solid #fde68a;
    border-radius: 10px;
    padding: 14px 18px;
    font-size: 12px;
    color: #92400e;
    line-height: 1.6;
    margin-top: 16px;
}

/* ── Footer ── */
.footer {
    text-align: center;
    padding: 24px;
    font-size: 11px;
    color: #94a3b8;
    letter-spacing: 0.5px;
    margin-top: 12px;
    font-weight: 500;
}

/* ── Divider ── */
hr { border-color: #e4e8f0 !important; margin: 20px 0 !important; }

/* ── Progress Bar ── */
.stProgress > div > div {
    background: linear-gradient(90deg, #1a56db, #0ea5e9) !important;
    border-radius: 50px !important;
}
.stProgress > div {
    background: #e2e8f0 !important;
    border-radius: 50px !important;
}

/* hide streamlit defaults */
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding: 0 !important; max-width: 100% !important; }
</style>
""", unsafe_allow_html=True)


# ─── Load Model ─────────────────────────────────────────────────────────────
@st.cache_resource
def load_assets():
    try:
        m = joblib.load('heart_disease_model.pkl')
        s = joblib.load('scaler.pkl')
        return m, s
    except:
        return None, None

model, scaler = load_assets()


# ─── Sidebar ────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div class="sidebar-brand">
        <h1>🫀 CARDIOSCAN AI</h1>
        <p>Clinical Decision Support</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="nav-section">Patient Information</div>', unsafe_allow_html=True)

    patient_name = st.text_input("Full Name", placeholder="e.g. Ali Hassan", value="")
    patient_id   = st.text_input("Patient ID", placeholder="e.g. PKR-2026-0042", value="")

    col_g, col_a = st.columns(2)
    with col_g:
        patient_gender = st.selectbox("Gender", ["Male", "Female"])
    with col_a:
        patient_age_sb = st.number_input("Age", min_value=1, max_value=120, value=45, label_visibility="visible")

    doctor_name = st.text_input("Referring Doctor", placeholder="e.g. Dr. Fatima Malik", value="")
    hospital    = st.text_input("Hospital / Clinic", placeholder="e.g. Services Hospital", value="")

    st.markdown('<div class="nav-section" style="margin-top:16px;">Report Info</div>', unsafe_allow_html=True)

    report_date = datetime.now().strftime("%d %b %Y")
    report_time = datetime.now().strftime("%I:%M %p")

    st.markdown(f"""
    <div class="patient-card">
        <div class="label">Report Date</div>
        <div class="value">{report_date} &nbsp;·&nbsp; {report_time}</div>
    </div>
    """, unsafe_allow_html=True)

    if not model:
        st.markdown("""
        <div style="background:#fff5f5;border:1px solid #fca5a5;
        border-radius:10px;padding:12px 14px;margin:12px 16px;font-size:12px;color:#dc2626;font-weight:600;">
        ⚠️ Model not loaded.<br><span style="font-weight:400;color:#ef4444;">Add <b>heart_disease_model.pkl</b> &amp; <b>scaler.pkl</b> to run directory.</span>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown("""
        <div style="background:#f0fdf4;border:1px solid #86efac;
        border-radius:10px;padding:12px 14px;margin:12px 16px;font-size:12px;color:#15803d;font-weight:600;">
        ✅ Model loaded &amp; ready
        </div>
        """, unsafe_allow_html=True)

    st.markdown("""
    <div class="footer">
        CardioScan AI v2.0<br>© 2026 Clinical Support Tool
    </div>
    """, unsafe_allow_html=True)


# ─── Main Area ──────────────────────────────────────────────────────────────
st.markdown("""
<div class="main-header">
    <div>
        <div class="main-header-title">CARDIOVASCULAR RISK ANALYSIS</div>
        <div class="main-header-sub">Enter clinical parameters below to generate a diagnostic report</div>
    </div>
    <div class="badge">⬡ AI-POWERED</div>
</div>
""", unsafe_allow_html=True)

# padding
st.markdown("<div style='height:24px'></div>", unsafe_allow_html=True)

# ── Section 1: Vital Signs ──────────────────────────────────────────────────
with st.container():
    st.markdown("""
    <div class="section-card">
        <div class="section-title">Vital Signs & Demographics</div>
    </div>
    """, unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        age = st.number_input("Age (years)", min_value=1, max_value=120, value=patient_age_sb)
    with c2:
        sex_sel = st.selectbox("Biological Sex", ["Male (1)", "Female (0)"])
    with c3:
        resting_bp = st.number_input("Resting BP (mmHg)", min_value=60, max_value=250, value=120)
    with c4:
        max_hr = st.number_input("Max Heart Rate (bpm)", min_value=50, max_value=250, value=150)

# ── Section 2: Cardiac Indicators ──────────────────────────────────────────
st.markdown("""
<div class="section-card">
    <div class="section-title">Cardiac Indicators</div>
</div>
""", unsafe_allow_html=True)

c1, c2, c3, c4 = st.columns(4)
with c1:
    chest_pain = st.selectbox("Chest Pain Type", [
        "ATA — Atypical Angina (0)",
        "NAP — Non-Anginal Pain (1)",
        "ASY — Asymptomatic (2)",
        "TA  — Typical Angina (3)"
    ])
with c2:
    cholesterol = st.number_input("Cholesterol (mg/dL)", min_value=0, max_value=700, value=200)
with c3:
    oldpeak = st.number_input("ST Depression (Oldpeak)", min_value=-5.0, max_value=10.0, value=0.0, step=0.1, format="%.1f")
with c4:
    st_slope = st.selectbox("ST Slope", ["Upsloping (0)", "Flat (1)", "Downsloping (2)"])

# ── Section 3: Diagnostics ──────────────────────────────────────────────────
st.markdown("""
<div class="section-card">
    <div class="section-title">Diagnostic Tests</div>
</div>
""", unsafe_allow_html=True)

c1, c2, c3 = st.columns(3)
with c1:
    fasting_bs = st.selectbox("Fasting Blood Sugar > 120 mg/dL", ["No (0)", "Yes (1)"])
with c2:
    resting_ecg = st.selectbox("Resting ECG Result", ["Normal (0)", "ST-T Abnormality (1)", "LVH (2)"])
with c3:
    exercise_angina = st.selectbox("Exercise-Induced Angina", ["No (0)", "Yes (1)"])

# ── Metric Summary Row ──────────────────────────────────────────────────────
st.markdown("""
<div class="section-card">
    <div class="section-title">Parameter Summary</div>
</div>
""", unsafe_allow_html=True)

mc1, mc2, mc3, mc4, mc5, mc6 = st.columns(6)
metrics = [
    (age, "Age"), (resting_bp, "BP mmHg"),
    (cholesterol, "Cholesterol"), (max_hr, "Max HR"),
    (oldpeak, "Oldpeak"), ("—" if not patient_name else patient_name.split()[0], "Patient")
]
cols = [mc1, mc2, mc3, mc4, mc5, mc6]
for col, (val, lab) in zip(cols, metrics):
    col.markdown(f"""
    <div class="metric-chip">
        <div class="m-val">{val}</div>
        <div class="m-lab">{lab}</div>
    </div>
    """, unsafe_allow_html=True)

st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)

# ── Generate Button ─────────────────────────────────────────────────────────
btn_col = st.columns([1, 2, 1])[1]
with btn_col:
    generate = st.button("🔍  Generate Diagnostic Report")

# ── Results ─────────────────────────────────────────────────────────────────
if generate:
    name_display = patient_name if patient_name else "Patient"
    pid_display  = patient_id  if patient_id  else "N/A"
    doc_display  = doctor_name if doctor_name else "N/A"
    hosp_display = hospital    if hospital    else "N/A"

    if model:
        with st.spinner("Running cardiovascular risk model..."):
            time.sleep(1.2)

        # Parse selections
        sex_val     = int(sex_sel[-2])
        cp_val      = int(chest_pain.split("(")[1].replace(")", ""))
        fbs_val     = int(fasting_bs[-2])
        ecg_val     = int(resting_ecg.split("(")[1].replace(")", ""))
        ea_val      = int(exercise_angina[-2])
        slope_val   = int(st_slope.split("(")[1].replace(")", ""))

        input_array = np.array([[
            age, sex_val, cp_val, resting_bp,
            cholesterol, fbs_val, ecg_val,
            max_hr, ea_val, oldpeak, slope_val
        ]])

        scaled_input = scaler.transform(input_array)
        prediction   = model.predict(scaled_input)[0]
        prob         = model.predict_proba(scaled_input)[0][1]
        prob_pct     = prob * 100

        st.markdown("<hr>", unsafe_allow_html=True)

        # ── Report Header ──
        st.markdown(f"""
        <div style="background:rgba(14,10,26,0.9);border:1px solid rgba(139,92,246,0.2);
        border-radius:16px;padding:20px 28px;margin-bottom:20px;
        display:flex;justify-content:space-between;align-items:center;
        box-shadow:0 0 30px rgba(139,92,246,0.08);">
            <div>
                <div style="font-family:'Orbitron',monospace;font-size:16px;font-weight:700;
                color:white;letter-spacing:1px;">DIAGNOSTIC REPORT</div>
                <div style="font-size:12px;color:rgba(192,132,252,0.4);margin-top:6px;">
                    Patient: <b style="color:rgba(192,132,252,0.75)">{name_display}</b> &nbsp;·&nbsp;
                    ID: <b style="color:rgba(192,132,252,0.75)">{pid_display}</b> &nbsp;·&nbsp;
                    Ref. Dr: <b style="color:rgba(192,132,252,0.75)">{doc_display}</b> &nbsp;·&nbsp;
                    {hosp_display}
                </div>
            </div>
            <div style="font-family:'Orbitron',monospace;font-size:10px;color:rgba(139,92,246,0.4);letter-spacing:1px;">
                {report_date} &nbsp;|&nbsp; {report_time}
            </div>
        </div>
        """, unsafe_allow_html=True)

        # ── Result Card ──
        res_col, detail_col = st.columns([1.1, 1])

        with res_col:
            if prediction == 1:
                bar_color = f"background: linear-gradient(90deg, #f87171, #dc2626); width:{prob_pct:.0f}%"
                st.markdown(f"""
                <div class="result-high">
                    <div class="result-icon">⚠️</div>
                    <div class="result-title danger">HIGH RISK DETECTED</div>
                    <div style="font-family:'Orbitron',monospace;font-size:42px;font-weight:800;
                    color:#f87171;margin:12px 0;text-shadow:0 0 20px rgba(248,113,113,0.4);">{prob_pct:.1f}%</div>
                    <div class="result-sub">
                        Significant cardiovascular risk indicators found.<br>
                        Immediate clinical consultation is strongly advised.
                    </div>
                    <div class="risk-bar-wrap">
                        <div style="font-size:10px;letter-spacing:1.5px;text-transform:uppercase;
                        color:rgba(255,255,255,0.3);margin-bottom:8px;">Risk Probability</div>
                        <div class="risk-bar-bg">
                            <div class="risk-bar-fill" style="{bar_color}"></div>
                        </div>
                    </div>
                </div>
                """, unsafe_allow_html=True)
            else:
                bar_color = f"background: linear-gradient(90deg, #7c3aed, #c084fc); width:{prob_pct:.0f}%"
                st.markdown(f"""
                <div class="result-low">
                    <div class="result-icon">✅</div>
                    <div class="result-title safe">LOW RISK</div>
                    <div style="font-family:'Orbitron',monospace;font-size:42px;font-weight:800;
                    color:#c084fc;margin:12px 0;text-shadow:0 0 20px rgba(192,132,252,0.5);">{prob_pct:.1f}%</div>
                    <div class="result-sub">
                        No immediate cardiac risk factors detected<br>
                        based on the provided clinical parameters.
                    </div>
                    <div class="risk-bar-wrap">
                        <div style="font-size:10px;letter-spacing:1.5px;text-transform:uppercase;
                        color:rgba(255,255,255,0.3);margin-bottom:8px;">Risk Probability</div>
                        <div class="risk-bar-bg">
                            <div class="risk-bar-fill" style="{bar_color}"></div>
                        </div>
                    </div>
                </div>
                """, unsafe_allow_html=True)

        with detail_col:
            st.markdown(f"""
            <div style="background:rgba(14,10,26,0.9);border:1px solid rgba(139,92,246,0.15);
            border-radius:16px;padding:22px 24px;height:100%;">
                <div class="section-title">INPUT SUMMARY</div>
                <table style="width:100%;border-collapse:collapse;font-size:13px;">
                    <tr style="border-bottom:1px solid rgba(139,92,246,0.08)">
                        <td style="padding:8px 0;color:rgba(192,132,252,0.45);">Age</td>
                        <td style="padding:8px 0;color:#e8e0ff;text-align:right;font-weight:500;font-family:'Orbitron',monospace;font-size:12px;">{age} yrs</td>
                    </tr>
                    <tr style="border-bottom:1px solid rgba(139,92,246,0.08)">
                        <td style="padding:8px 0;color:rgba(192,132,252,0.45);">Sex</td>
                        <td style="padding:8px 0;color:#e8e0ff;text-align:right;font-weight:500;font-family:'Orbitron',monospace;font-size:12px;">{"Male" if sex_val==1 else "Female"}</td>
                    </tr>
                    <tr style="border-bottom:1px solid rgba(139,92,246,0.08)">
                        <td style="padding:8px 0;color:rgba(192,132,252,0.45);">Resting BP</td>
                        <td style="padding:8px 0;color:#e8e0ff;text-align:right;font-weight:500;font-family:'Orbitron',monospace;font-size:12px;">{resting_bp} mmHg</td>
                    </tr>
                    <tr style="border-bottom:1px solid rgba(139,92,246,0.08)">
                        <td style="padding:8px 0;color:rgba(192,132,252,0.45);">Cholesterol</td>
                        <td style="padding:8px 0;color:#e8e0ff;text-align:right;font-weight:500;font-family:'Orbitron',monospace;font-size:12px;">{cholesterol} mg/dL</td>
                    </tr>
                    <tr style="border-bottom:1px solid rgba(139,92,246,0.08)">
                        <td style="padding:8px 0;color:rgba(192,132,252,0.45);">Max Heart Rate</td>
                        <td style="padding:8px 0;color:#e8e0ff;text-align:right;font-weight:500;font-family:'Orbitron',monospace;font-size:12px;">{max_hr} bpm</td>
                    </tr>
                    <tr style="border-bottom:1px solid rgba(139,92,246,0.08)">
                        <td style="padding:8px 0;color:rgba(192,132,252,0.45);">Oldpeak</td>
                        <td style="padding:8px 0;color:#e8e0ff;text-align:right;font-weight:500;font-family:'Orbitron',monospace;font-size:12px;">{oldpeak}</td>
                    </tr>
                    <tr style="border-bottom:1px solid rgba(139,92,246,0.08)">
                        <td style="padding:8px 0;color:rgba(192,132,252,0.45);">Fasting BS</td>
                        <td style="padding:8px 0;color:#e8e0ff;text-align:right;font-weight:500;font-family:'Orbitron',monospace;font-size:12px;">{"High" if fbs_val==1 else "Normal"}</td>
                    </tr>
                    <tr>
                        <td style="padding:8px 0;color:rgba(192,132,252,0.45);">Ex. Angina</td>
                        <td style="padding:8px 0;color:#e8e0ff;text-align:right;font-weight:500;font-family:'Orbitron',monospace;font-size:12px;">{"Yes" if ea_val==1 else "No"}</td>
                    </tr>
                </table>
            </div>
            """, unsafe_allow_html=True)

        # ── Recommendations ──
        st.markdown("<div style='height:16px'></div>", unsafe_allow_html=True)
        if prediction == 1:
            recs = [
                ("🏥", "Cardiology Referral", "Immediate referral to a cardiologist is recommended for comprehensive evaluation."),
                ("📋", "Advanced Testing", "Consider stress ECG, echocardiogram, or coronary angiography as clinically indicated."),
                ("💊", "Medication Review", "Evaluate current medications; consider antiplatelet, statin, or antihypertensive therapy."),
                ("🚫", "Lifestyle Modification", "Strict dietary changes, cessation of smoking, and supervised physical activity advised."),
            ]
        else:
            recs = [
                ("📅", "Routine Follow-Up", "Schedule annual cardiovascular screening to monitor risk factors over time."),
                ("🥗", "Healthy Lifestyle", "Maintain a heart-healthy diet rich in vegetables, whole grains, and lean protein."),
                ("🏃", "Regular Exercise", "Aim for 150 minutes of moderate-intensity aerobic exercise per week."),
                ("📊", "Monitor Vitals", "Keep track of blood pressure, cholesterol, and blood sugar levels regularly."),
            ]

        st.markdown("""
        <div style="background:rgba(14,10,26,0.9);border:1px solid rgba(139,92,246,0.15);
        border-radius:16px;padding:22px 28px;">
            <div class="section-title">CLINICAL RECOMMENDATIONS</div>
        """, unsafe_allow_html=True)

        rc1, rc2 = st.columns(2)
        for i, (icon, title, desc) in enumerate(recs):
            col = rc1 if i % 2 == 0 else rc2
            col.markdown(f"""
            <div style="background:rgba(139,92,246,0.06);border:1px solid rgba(139,92,246,0.15);
            border-radius:10px;padding:14px 16px;margin-bottom:12px;
            transition:border-color 0.2s;">
                <div style="font-size:20px;margin-bottom:8px;">{icon}</div>
                <div style="font-family:'Orbitron',monospace;font-size:11px;font-weight:700;
                color:#c084fc;margin-bottom:5px;letter-spacing:0.5px;">{title}</div>
                <div style="font-size:12px;color:rgba(221,224,240,0.4);line-height:1.55;">{desc}</div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("</div>", unsafe_allow_html=True)

        # ── Disclaimer ──
        st.markdown("""
        <div class="disclaimer">
        ⚕️ <b>Medical Disclaimer:</b> This tool is intended for clinical decision support only and does not
        replace professional medical judgment. All results must be interpreted by a qualified healthcare
        provider in conjunction with a full clinical assessment. CardioScan AI is not a substitute for
        diagnosis, treatment, or professional medical advice.
        </div>
        """, unsafe_allow_html=True)

    else:
        st.markdown("""
        <div style="background:rgba(139,92,246,0.06);border:1px solid rgba(139,92,246,0.25);
        border-radius:14px;padding:24px;text-align:center;margin-top:20px;">
            <div style="font-size:32px;margin-bottom:12px;">⚠️</div>
            <div style="font-family:'Orbitron',monospace;font-size:16px;font-weight:700;
            color:#c084fc;margin-bottom:8px;letter-spacing:1px;">MODEL FILES NOT FOUND</div>
            <div style="font-size:13px;color:rgba(192,132,252,0.4);">
                Please ensure <code>heart_disease_model.pkl</code> and <code>scaler.pkl</code>
                are placed in the same directory as this script.
            </div>
        </div>
        """, unsafe_allow_html=True)

# ── Footer ──
st.markdown("""
<div class="footer">
    CardioScan AI™ v2.0 &nbsp;|&nbsp; Enterprise Clinical Decision Support
    &nbsp;|&nbsp; © 2026 CardioScan Diagnostics &nbsp;|&nbsp; For Clinical Use Only
</div>
""", unsafe_allow_html=True)