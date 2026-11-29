"""
ML Studio — one Streamlit app for three machine-learning projects
  1. Insurance Cost   (Polynomial Regression)
  2. SMS Spam Guard   (TF-IDF + Linear SVM)
  3. Fruit Vision     (HOG + Logistic Regression  /  Color Histogram + K-Means)
"""
import html
import re
import string
import warnings
from pathlib import Path

import cv2
import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from PIL import Image
from skimage.feature import hog
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

warnings.filterwarnings("ignore")

st.set_page_config(page_title="ML Studio", page_icon="🧪", layout="wide", initial_sidebar_state="collapsed")

BASE = Path(__file__).parent
MODELS_DIR = BASE / "models"
DATA_DIR = BASE / "data"

# ──────────────────────────────────────────────────────────────────────────────
# Themes
# ──────────────────────────────────────────────────────────────────────────────
PAGES = {
    "home": dict(label="Home", icon="🧪", rgb="167,139,250", accent="#A78BFA", accent2="#38BDF8", accent_text="#7C3AED"),
    "insurance": dict(label="Insurance Cost", icon="🩺", rgb="45,212,191", accent="#2DD4BF", accent2="#38BDF8", accent_text="#0F766E"),
    "spam": dict(label="SMS Spam Guard", icon="🛡️", rgb="251,191,36", accent="#FBBF24", accent2="#FB7185", accent_text="#B45309"),
    "fruits": dict(label="Fruit Vision", icon="🍒", rgb="251,113,133", accent="#FB7185", accent2="#FDBA74", accent_text="#E11D48"),
}
DARK = dict(bg="#0B1020", surface="#131A2E", surface2="#1A2340", line="rgba(255,255,255,.09)",
            text="#E8ECF5", muted="#93A0BD", grid="rgba(255,255,255,.07)", mark_s="#FFD1D8", mark_h="#C7F5E3", glow=".20")
LIGHT = dict(bg="#F3F5FA", surface="#FFFFFF", surface2="#EEF1F8", line="rgba(15,23,42,.10)",
             text="#0F172A", muted="#5B6785", grid="rgba(15,23,42,.09)", mark_s="#9F1239", mark_h="#065F46", glow=".16")

if "page" not in st.session_state:
    st.session_state.page = "home"


def go_to(page_key: str):
    st.session_state.page = page_key


def is_light() -> bool:
    return bool(st.session_state.get("light_mode", False))


def T() -> dict:
    return LIGHT if is_light() else DARK


CSS = """
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;600;700&family=Inter:wght@400;500;600&display=swap');
:root{--bg:__BG__;--surface:__SURFACE__;--surface2:__SURFACE2__;--line:__LINE__;--text:__TEXT__;--muted:__MUTED__;
--accent:__ACCENT__;--accent2:__ACCENT2__;--accent-text:__ACCENT_TEXT__;--rgb:__RGB__;--glow:__GLOW__;
--mark-s:__MARK_S__;--mark-h:__MARK_H__;}
html, body, .stApp, [class*="css"]{font-family:'Inter',system-ui,sans-serif;}
.stApp{color:var(--text);
 background:radial-gradient(900px 480px at 88% -8%, rgba(var(--rgb),var(--glow)), transparent 60%),
 radial-gradient(700px 400px at -5% 105%, rgba(var(--rgb),calc(var(--glow) / 2)), transparent 60%), var(--bg);}
h1,h2,h3,h4{font-family:'Space Grotesk','Inter',sans-serif !important;letter-spacing:-.02em;}
[data-testid="stMarkdownContainer"], [data-testid="stWidgetLabel"], [data-testid="stWidgetLabel"] p,
.stApp label, .stApp label p, .stApp h1, .stApp h2, .stApp h3, .stApp h4{color:var(--text) !important;}
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] *{color:var(--muted) !important;}
#MainMenu, footer{visibility:hidden;}
[data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"], [data-testid="collapsedControl"]{display:none !important;}
header[data-testid="stHeader"]{background:transparent;}
header[data-testid="stHeader"] *{color:var(--text) !important;}
.block-container{padding-top:2rem;padding-bottom:4rem;max-width:1180px;}

/* brand */
.brand{display:flex;gap:.7rem;align-items:center;margin:.1rem 0;}
.brand .logo{width:38px;height:38px;border-radius:12px;display:grid;place-items:center;font-size:1.25rem;
 background:linear-gradient(135deg,var(--accent),var(--accent2));box-shadow:0 6px 20px rgba(var(--rgb),.35);}
.brand b{font-family:'Space Grotesk','Inter',system-ui,sans-serif;font-size:1.15rem;color:var(--text);}
.brand small{display:block;color:var(--muted);margin-top:-2px;}

/* hero */
.hero{border:1px solid var(--line);border-radius:24px;padding:2rem 2.2rem;margin:.6rem 0 1.4rem;
 background:linear-gradient(135deg, rgba(var(--rgb),.18), rgba(var(--rgb),.03) 60%);position:relative;overflow:hidden;}
.hero:after{content:attr(data-emoji);position:absolute;right:1.6rem;top:50%;transform:translateY(-50%) rotate(-8deg);
 font-size:6.5rem;opacity:.22;}
.hero h1{margin:.2rem 0 .4rem;font-size:2.35rem;line-height:1.1;}
.hero p{color:var(--muted);max-width:640px;margin:0;font-size:1.02rem;}
.pill{display:inline-block;padding:.2rem .7rem;border-radius:999px;font-size:.78rem;font-weight:600;
 color:var(--accent-text);background:rgba(var(--rgb),.14);border:1px solid rgba(var(--rgb),.38);margin-right:.4rem;}

/* panels */
[class*="st-key-panel"]{background:var(--surface);border:1px solid var(--line) !important;border-radius:20px;padding:1.1rem 1.3rem;}

/* result cards */
.result{border-radius:22px;padding:1.6rem 1.8rem;margin-bottom:1.2rem;border:1px solid rgba(var(--rgb),.4);
 background:linear-gradient(135deg, rgba(var(--rgb),.24), rgba(var(--rgb),.05));}
.result .k{color:var(--muted);font-size:.82rem;text-transform:uppercase;letter-spacing:.09em;font-weight:600;}
.result .v{font-family:'Space Grotesk','Inter',system-ui,sans-serif;font-size:3.1rem;font-weight:700;line-height:1.1;margin:.2rem 0;color:var(--text);}
.result .s{color:var(--muted);font-size:.95rem;}
.stat{background:var(--surface);border:1px solid var(--line);border-radius:16px;padding:.9rem 1.1rem;margin-bottom:.4rem;}
.stat .k{color:var(--muted);font-size:.74rem;text-transform:uppercase;letter-spacing:.08em;font-weight:600;}
.stat .v{font-family:'Space Grotesk','Inter',system-ui,sans-serif;font-size:1.55rem;font-weight:700;margin-top:.1rem;}
.stat .n{color:var(--muted);font-size:.9rem;}

.verdict{border-radius:22px;padding:1.5rem 1.8rem;margin:.4rem 0 1.2rem;display:flex;gap:1.2rem;align-items:center;}
.verdict.spam{background:linear-gradient(135deg, rgba(251,113,133,.28), rgba(251,113,133,.05));border:1px solid rgba(251,113,133,.55);}
.verdict.ham{background:linear-gradient(135deg, rgba(52,211,153,.26), rgba(52,211,153,.05));border:1px solid rgba(52,211,153,.55);}
.verdict .big{font-size:3rem;}
.verdict h2{margin:0;font-size:1.9rem;}
.verdict p{margin:.1rem 0 0;color:var(--muted);}
.meter{height:10px;border-radius:999px;background:rgba(127,127,127,.25);margin-top:.9rem;overflow:hidden;}
.meter .fill{height:100%;border-radius:999px;}
.meter-labels{display:flex;justify-content:space-between;font-size:.7rem;color:var(--muted);letter-spacing:.08em;margin-top:.25rem;}
.msgbox{background:var(--surface2);border:1px solid var(--line);border-radius:14px;padding:1rem 1.2rem;line-height:1.9;
 font-size:1.02rem;word-wrap:break-word;color:var(--text);}
.msgbox mark.s{background:rgba(251,113,133,.30);color:var(--mark-s);padding:.05rem .35rem;border-radius:6px;}
.msgbox mark.h{background:rgba(52,211,153,.24);color:var(--mark-h);padding:.05rem .35rem;border-radius:6px;}

.fruitcard{border-radius:22px;padding:1.4rem 1.6rem;border:1px solid var(--line);background:var(--surface);}
.fruitcard .tag{color:var(--muted);font-size:.78rem;text-transform:uppercase;letter-spacing:.09em;font-weight:600;}
.fruitcard .name{font-family:'Space Grotesk','Inter',system-ui,sans-serif;font-size:2.2rem;font-weight:700;margin:.2rem 0;color:var(--text);}
.fruitcard .em{font-size:3.2rem;float:right;}
.banner{border-radius:14px;padding:.8rem 1.1rem;margin:.4rem 0 1rem;font-weight:500;color:var(--text);}
.banner.ok{background:rgba(52,211,153,.16);border:1px solid rgba(52,211,153,.45);}
.banner.warn{background:rgba(251,191,36,.14);border:1px solid rgba(251,191,36,.5);}

/* home cards */
.pcard{border-radius:22px;padding:1.5rem;border:1px solid var(--line);background:var(--surface);height:320px;
 margin-bottom:1.6rem;position:relative;overflow:hidden;}
.pcard:before{content:"";position:absolute;inset:0 0 auto 0;height:4px;background:linear-gradient(90deg, rgb(var(--c)), transparent);}
.pcard .ico{font-size:2.2rem;}
.pcard h3{margin:.5rem 0 .2rem;font-size:1.3rem;}
.pcard p{color:var(--muted);font-size:.93rem;margin:.2rem 0 .8rem;}
.chip{display:inline-block;padding:.18rem .6rem;border-radius:8px;font-size:.76rem;margin:0 .3rem .3rem 0;
 background:rgba(127,127,127,.12);color:var(--text);border:1px solid var(--line);}

/* inputs */
.stButton > button, .stDownloadButton > button{border-radius:12px;border:1px solid rgba(var(--rgb),.5);
 background:rgba(var(--rgb),.12);color:var(--text);font-weight:600;transition:.15s;min-height:2.7rem;}
.stButton > button:hover{background:rgba(var(--rgb),.28);border-color:var(--accent);color:var(--text);}
.stButton > button p{color:inherit !important;}
.stButton > button[kind="primary"], [data-testid="stBaseButton-primary"]{background:linear-gradient(135deg,var(--accent),var(--accent2)) !important;
 color:#0B1020 !important;border:none !important;}
[data-testid="stBaseButton-primary"] p{color:#0B1020 !important;}
[data-baseweb="textarea"], [data-baseweb="textarea"] textarea, [data-baseweb="input"], [data-baseweb="base-input"],
[data-baseweb="base-input"] input{background:var(--surface2) !important;color:var(--text) !important;}
[data-baseweb="textarea"], [data-baseweb="input"]{border-color:var(--line) !important;}
textarea::placeholder, input::placeholder{color:var(--muted) !important;opacity:.8;}
.stTextArea [data-baseweb="textarea"]:focus-within{border-color:var(--accent) !important;box-shadow:0 0 0 1px var(--accent) !important;}
[data-baseweb="select"] > div{background:var(--surface2) !important;color:var(--text) !important;border-color:var(--line) !important;}
[data-baseweb="select"] *{color:var(--text) !important;}
[data-baseweb="popover"] ul, [data-baseweb="popover"] [role="listbox"]{background:var(--surface) !important;}
[data-baseweb="popover"] li{background:var(--surface) !important;color:var(--text) !important;}
[data-baseweb="popover"] li:hover{background:var(--surface2) !important;}
[data-testid="stNumberInput"] button{background:var(--surface2) !important;color:var(--text) !important;border-color:var(--line) !important;}
[data-testid="stSliderThumbValue"], [data-testid="stTickBarMin"], [data-testid="stTickBarMax"]{color:var(--text) !important;}
div[data-baseweb="slider"] div[role="slider"]{background:var(--accent) !important;box-shadow:none !important;}
[data-testid="stFileUploaderDropzone"]{border:1.5px dashed rgba(var(--rgb),.55);border-radius:16px;background:rgba(var(--rgb),.06);}
[data-testid="stFileUploaderDropzone"] *{color:var(--text) !important;}
[data-testid="stFileUploaderDropzone"] small{color:var(--muted) !important;}
[data-testid="stFileUploaderDropzone"] button{background:var(--surface2) !important;border:1px solid var(--line) !important;}
.stTabs [data-baseweb="tab"]{font-weight:600;color:var(--muted) !important;}
.stTabs [aria-selected="true"]{color:var(--accent-text) !important;}
.stTabs [data-baseweb="tab-highlight"]{background-color:var(--accent) !important;}
.stTabs [data-baseweb="tab-border"]{background-color:var(--line) !important;}
[data-testid="stExpander"]{border:1px solid var(--line);border-radius:14px;background:var(--surface);}
[data-testid="stExpander"] summary, [data-testid="stExpander"] summary *{color:var(--text) !important;}
[data-testid="stCode"], [data-testid="stCode"] pre{background:var(--surface2) !important;}
[data-testid="stCode"] *{color:var(--text) !important;}
[data-testid="stImageCaption"]{color:var(--muted) !important;}
/* newer-Streamlit widget hooks (no baseweb attributes) */
[data-testid="stTextAreaRootElement"], [data-testid="stTextInputRootElement"], [data-testid="stNumberInputContainer"],
[data-testid="stSelectbox"] [role="group"]{background:var(--surface2) !important;border:1px solid var(--line) !important;border-radius:12px !important;}
[data-testid="stTextAreaRootElement"]:focus-within{border-color:var(--accent) !important;box-shadow:0 0 0 1px var(--accent) !important;}
[data-testid="stTextAreaRootElement"] textarea, [data-testid="stNumberInputField"], [data-testid="stSelectbox"] input,
[data-testid="stSelectbox"] [role="group"] *{color:var(--text) !important;-webkit-text-fill-color:var(--text) !important;}
[data-testid="stSelectbox"] svg{fill:var(--muted) !important;}
[role="listbox"]{background:var(--surface) !important;}
[role="option"]{background:var(--surface) !important;color:var(--text) !important;}
[role="option"]:hover, [role="option"][aria-selected="true"]{background:var(--surface2) !important;}
[data-testid="stRadioOption"]:not(:has(input:checked)) > div:first-of-type > div{background-color:var(--surface2) !important;border-color:var(--muted) !important;}
[data-testid="stCheckbox"] label input + div{background:rgba(127,127,127,.38) !important;}
[data-testid="stCheckbox"] label input:checked + div{background:var(--accent) !important;}
[data-testid="stCheckbox"] label input + div > div{background:#FFFFFF !important;box-shadow:0 1px 3px rgba(0,0,0,.4);}
[data-testid="stCaptionContainer"]{opacity:1 !important;}
[data-testid="stFileUploaderFile"], [data-testid="stFileChip"]{background:var(--surface2) !important;border-radius:10px;}
[data-testid="stFileUploaderFile"] *, [data-testid="stFileChip"] *{color:var(--text) !important;}
"""



def inject_css(page_theme: dict):
    t = T()
    vals = dict(
        BG=t["bg"], SURFACE=t["surface"], SURFACE2=t["surface2"], LINE=t["line"], TEXT=t["text"], MUTED=t["muted"],
        ACCENT=page_theme["accent"], ACCENT2=page_theme["accent2"],
        ACCENT_TEXT=page_theme["accent_text"] if is_light() else page_theme["accent"],
        RGB=page_theme["rgb"], GLOW=t["glow"], MARK_S=t["mark_s"], MARK_H=t["mark_h"],
    )
    css = CSS
    for k, v in vals.items():
        css = css.replace(f"__{k}__", v)
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


# ──────────────────────────────────────────────────────────────────────────────
# UI helpers
# ──────────────────────────────────────────────────────────────────────────────
def topbar(back: bool = True):
    left, mid, right = st.columns([4, 1.4, 1.5], vertical_alignment="center")
    left.markdown(
        "<div class='brand'><div class='logo'>🧪</div><div><b>ML Studio</b><small>3 models · 1 app</small></div></div>",
        unsafe_allow_html=True,
    )
    mid.toggle("☀️ Light mode", key="light_mode")
    if back:
        right.button("← Back to Home", key=f"back_{st.session_state.page}", on_click=go_to, args=("home",), width="stretch")


def hero(theme_key: str, title: str, subtitle: str, pills: list[str]):
    t = PAGES[theme_key]
    pills_html = "".join(f"<span class='pill'>{p}</span>" for p in pills)
    st.markdown(
        f"<div class='hero' data-emoji='{t['icon']}'>{pills_html}<h1>{title}</h1><p>{subtitle}</p></div>",
        unsafe_allow_html=True,
    )


def style_fig(fig: go.Figure, height=340) -> go.Figure:
    t = T()
    fig.update_layout(
        height=height, margin=dict(l=10, r=10, t=58, b=10),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, system-ui, sans-serif", color=t["text"]),
        title=dict(font=dict(size=15, family="Space Grotesk, Inter, system-ui, sans-serif", color=t["text"]), x=0.02, y=0.96),
        legend=dict(orientation="h", y=1.0, yanchor="bottom", x=1, xanchor="right", font=dict(color=t["text"])),
        hoverlabel=dict(font=dict(family="Inter, sans-serif")),
    )
    axis = dict(automargin=True, gridcolor=t["grid"], zerolinecolor=t["grid"], linecolor=t["grid"],
                tickfont=dict(color=t["muted"]), title=dict(font=dict(color=t["muted"])))
    fig.update_xaxes(**axis)
    fig.update_yaxes(**axis)
    return fig


def chart(col, key: str, fig: go.Figure, height=340):
    with col.container(border=True, key=f"panel_{key}"):
        st.plotly_chart(style_fig(fig, height), width="stretch", theme=None, config={"displayModeBar": False}, key=f"pc_{key}")


def stat_card(label: str, value: str, color: str = "var(--text)", note: str = "") -> str:
    n = f"<div class='n'>{note}</div>" if note else ""
    return f"<div class='stat'><div class='k'>{label}</div><div class='v' style='color:{color}'>{value}</div>{n}</div>"


@st.cache_resource(show_spinner=False)
def load_model(name: str):
    path = MODELS_DIR / name
    return joblib.load(path) if path.exists() else None


page = st.session_state.page
inject_css(PAGES[page])


# ══════════════════════════════════════════════════════════════════════════════
# HOME
# ══════════════════════════════════════════════════════════════════════════════
def page_home():
    topbar(back=False)
    hero(
        "home", "Machine learning, made tangible.",
        "Three trained models from your notebooks, packed into one interactive app. "
        "Pick a project, feed it real input, and see what the model sees.",
        ["Regression", "NLP", "Computer Vision", "Clustering"],
    )
    cards = [
        ("insurance", "45,212,191", "🩺", "Insurance Cost",
         "Estimate yearly medical charges from age, BMI, smoking status and more.",
         ["Polynomial Regression", "Regression"]),
        ("spam", "251,191,36", "🛡️", "SMS Spam Guard",
         "Paste any text message and find out whether it is spam, and which words gave it away.",
         ["TF-IDF + Linear SVM", "NLP"]),
        ("fruits", "251,113,133", "🍒", "Fruit Vision",
         "Upload a photo of a cherry, peach, pepper or tomato and compare two different models.",
         ["HOG + Logistic Regression", "Color Histogram + K-Means"]),
    ]
    cols = st.columns(3, gap="large")
    for col, (key, rgb, icon, title, desc, chips) in zip(cols, cards):
        with col:
            chips_html = "".join(f"<span class='chip'>{c}</span>" for c in chips)
            st.markdown(
                f"<div class='pcard' style='--c:{rgb}'><div class='ico'>{icon}</div><h3>{title}</h3>"
                f"<p>{desc}</p>{chips_html}</div>",
                unsafe_allow_html=True,
            )
            st.button(f"Open {title}", key=f"open_{key}", on_click=go_to, args=(key,), width="stretch")

    st.markdown("<div style='height:1.2rem'></div>", unsafe_allow_html=True)
    with st.container(border=True, key="panel_how"):
        st.markdown("#### How it works")
        a, b, c = st.columns(3)
        a.markdown("**1 · Input**  \nSliders, text or an image — whatever the model was trained on.")
        b.markdown("**2 · Same preprocessing as the notebook**  \nScaling, cleaning, HOG and histograms are replicated exactly.")
        c.markdown("**3 · Explain**  \nCharts, contributing words and model comparisons, not just a label.")


# ══════════════════════════════════════════════════════════════════════════════
# INSURANCE
# ══════════════════════════════════════════════════════════════════════════════
def predict_insurance(pkg: dict, frame: pd.DataFrame) -> np.ndarray:
    xn = pkg["scaler"].transform(frame[pkg["num_cols"]])
    xc = pkg["encoder"].transform(frame[pkg["cat_cols"]])
    xp = pkg["poly"].transform(np.hstack([xn, xc]))
    return np.clip(pkg["model"].predict(xp), 0, None)


def bmi_category(b: float) -> str:
    return "Underweight" if b < 18.5 else "Normal" if b < 25 else "Overweight" if b < 30 else "Obese"


@st.cache_data(show_spinner=False)
def load_insurance_df():
    import base64, gzip, io
    for p in (DATA_DIR / "insurance.csv", BASE / "insurance.csv", Path.cwd() / "insurance.csv", Path.cwd() / "data" / "insurance.csv"):
        if p.exists():
            return pd.read_csv(p).drop_duplicates()
    # fallback: copy of the dataset embedded in this file, so no extra file is needed
    return pd.read_csv(io.BytesIO(gzip.decompress(base64.b64decode(_INSURANCE_B64)))).drop_duplicates()


@st.cache_data(show_spinner=False)
def insurance_eval(df):
    """Re-creates the notebook's split and compares Linear / Polynomial / KNN."""
    from sklearn.linear_model import LinearRegression
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    from sklearn.model_selection import train_test_split
    from sklearn.neighbors import KNeighborsRegressor
    from sklearn.preprocessing import OneHotEncoder, PolynomialFeatures, StandardScaler

    if df is None:
        return None
    X, y = df.drop(columns="charges"), df["charges"]
    Xtr, Xt, ytr, yt = train_test_split(X, y, test_size=0.3, random_state=42)
    Xv, Xte, yv, yte = train_test_split(Xt, yt, test_size=0.5, random_state=42)
    num, cat = ["age", "bmi", "children"], ["sex", "smoker", "region"]
    sc = StandardScaler().fit(Xtr[num])
    enc = OneHotEncoder(drop="first", sparse_output=False).fit(Xtr[cat])
    prep = lambda d: np.hstack([sc.transform(d[num]), enc.transform(d[cat])])
    Ptr, Pv, Pte = prep(Xtr), prep(Xv), prep(Xte)
    poly = PolynomialFeatures(2, include_bias=False).fit(Ptr)
    lin = LinearRegression().fit(Ptr, ytr)
    pol = LinearRegression().fit(poly.transform(Ptr), ytr)
    rmse = lambda a, b: float(np.sqrt(mean_squared_error(a, b)))
    ks = list(range(1, 31))
    tr_err, va_err = [], []
    for k in ks:
        m = KNeighborsRegressor(k).fit(Ptr, ytr)
        tr_err.append(rmse(ytr, m.predict(Ptr)))
        va_err.append(rmse(yv, m.predict(Pv)))
    bk = ks[int(np.argmin(va_err))]
    knn = KNeighborsRegressor(bk).fit(Ptr, ytr)
    preds = {
        "Linear": lin.predict(Pte),
        "Polynomial (deg 2)": pol.predict(poly.transform(Pte)),
        f"KNN (K={bk})": knn.predict(Pte),
    }
    table = pd.DataFrame({
        n: dict(MAE=mean_absolute_error(yte, p), RMSE=rmse(yte, p), R2=r2_score(yte, p)) for n, p in preds.items()
    }).T
    return dict(table=table, ks=ks, tr=tr_err, va=va_err, best_k=bk, y_test=yte.values, y_pred=preds["Polynomial (deg 2)"])


def page_insurance():
    topbar()
    hero(
        "insurance", "Medical Insurance Cost Estimator",
        "A polynomial regression model trained on the classic insurance dataset predicts yearly medical charges.",
        ["Polynomial Regression", "Degree 2"],
    )
    pkg = load_model("Insurance_Prediction.pkl")
    if not isinstance(pkg, dict):
        st.error(
            "`Insurance_Prediction.pkl` does not contain a usable model. In the notebook, "
            "`joblib.dump(best_model_name, ...)` saved only the model **name**. See the README for the correct save cell."
        )
        return
    t = T()

    left, right = st.columns([1, 1.3], gap="large")
    with left.container(border=True, key="panel_in"):
        st.markdown("#### Your profile")
        age = st.slider("Age", 18, 64, 35)
        bmi = st.slider("BMI", 15.0, 55.0, 27.0, 0.1)
        st.caption(f"BMI category: **{bmi_category(bmi)}**")
        c1, c2 = st.columns(2)
        sex = c1.radio("Sex", ["female", "male"], horizontal=True)
        children = c2.number_input("Children", 0, 5, 0)
        region = st.selectbox("Region", ["southwest", "southeast", "northwest", "northeast"])
        smoker = st.toggle("Smoker", value=False)

    me = dict(age=age, sex=sex, bmi=bmi, children=children, smoker="yes" if smoker else "no", region=region)
    price = float(predict_insurance(pkg, pd.DataFrame([me]))[0])
    price_flip = float(predict_insurance(pkg, pd.DataFrame([dict(me, smoker="no" if smoker else "yes")]))[0])
    diff = price_flip - price

    with right:
        st.markdown(
            f"<div class='result'><div class='k'>Estimated yearly charges</div><div class='v'>${price:,.0f}</div>"
            f"<div class='s'>≈ ${price/12:,.0f} per month</div></div>",
            unsafe_allow_html=True,
        )
        who = "if this person did not smoke" if smoker else "if this person smoked"
        st.markdown(
            stat_card("What-if", f"{'−' if diff < 0 else '+'}${abs(diff):,.0f}",
                      "#34D399" if diff < 0 else "#FB7185", f"estimated change {who}"),
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height:1rem'></div>", unsafe_allow_html=True)
    tab1, tab2, tab3 = st.tabs(["🎯 Your estimate", "📊 Explore the data", "🧠 Model quality"])

    # ── tab 1 ────────────────────────────────────────────────────────────────
    with tab1:
        ages = np.arange(18, 65)
        base = pd.DataFrame([me] * len(ages)).assign(age=ages)
        f1 = go.Figure()
        f1.add_trace(go.Scatter(x=ages, y=predict_insurance(pkg, base.assign(smoker="yes")), name="Smoker",
                                line=dict(color="#FB7185", width=3)))
        f1.add_trace(go.Scatter(x=ages, y=predict_insurance(pkg, base.assign(smoker="no")), name="Non-smoker",
                                line=dict(color="#2DD4BF", width=3)))
        f1.add_trace(go.Scatter(x=[age], y=[price], name="You", mode="markers",
                                marker=dict(size=14, color=t["text"], line=dict(color=t["bg"], width=3))))
        f1.update_layout(title="Predicted charges by age", xaxis_title="Age", yaxis_title="Charges ($)")

        bmis = np.round(np.arange(15, 55.5, 0.5), 1)
        bb = pd.DataFrame([me] * len(bmis)).assign(bmi=bmis)
        f2 = go.Figure()
        f2.add_trace(go.Scatter(x=bmis, y=predict_insurance(pkg, bb.assign(smoker="yes")), name="Smoker",
                                line=dict(color="#FB7185", width=3)))
        f2.add_trace(go.Scatter(x=bmis, y=predict_insurance(pkg, bb.assign(smoker="no")), name="Non-smoker",
                                line=dict(color="#2DD4BF", width=3)))
        f2.add_trace(go.Scatter(x=[bmi], y=[price], name="You", mode="markers",
                                marker=dict(size=14, color=t["text"], line=dict(color=t["bg"], width=3))))
        f2.add_vrect(x0=30, x1=55, fillcolor="rgba(251,113,133,.08)", line_width=0)
        f2.update_layout(title="Predicted charges by BMI (shaded = obese)", xaxis_title="BMI", yaxis_title="Charges ($)")

        c1, c2 = st.columns(2, gap="large")
        chart(c1, "age", f1, 360)
        chart(c2, "bmi", f2, 360)

        regs = ["southwest", "southeast", "northwest", "northeast"]
        rr = pd.DataFrame([me] * 4).assign(region=regs)
        f3 = go.Figure()
        for s_, col_, nm in [("no", "#2DD4BF", "Non-smoker"), ("yes", "#FB7185", "Smoker")]:
            f3.add_trace(go.Bar(x=regs, y=predict_insurance(pkg, rr.assign(smoker=s_)), name=nm, marker_color=col_))
        f3.update_layout(barmode="group", title="Same profile, different region", yaxis_title="Charges ($)")
        kids = list(range(0, 6))
        kk = pd.DataFrame([me] * 6).assign(children=kids)
        f4 = go.Figure(go.Bar(x=kids, y=predict_insurance(pkg, kk), marker_color=PAGES["insurance"]["accent"]))
        f4.update_layout(title="Same profile, different number of children", xaxis_title="Children", yaxis_title="Charges ($)")
        c3, c4 = st.columns(2, gap="large")
        chart(c3, "reg", f3, 320)
        chart(c4, "kids", f4, 320)

    # ── tab 2 ────────────────────────────────────────────────────────────────
    with tab2:
        df = load_insurance_df()
        if df is None:
            st.info("Dataset not available.")
        else:
            fa = go.Figure()
            for s_, col_, nm in [("no", "#2DD4BF", "Non-smoker"), ("yes", "#FB7185", "Smoker")]:
                d = df[df.smoker == s_]
                fa.add_trace(go.Scatter(x=d.age, y=d.charges, mode="markers", name=nm,
                                        marker=dict(size=6, color=col_, opacity=.6)))
            fa.add_trace(go.Scatter(x=[age], y=[price], mode="markers", name="You",
                                    marker=dict(size=15, color=t["text"], symbol="star", line=dict(color=t["bg"], width=2))))
            fa.update_layout(title="Age vs charges", xaxis_title="Age", yaxis_title="Charges ($)")

            fb = go.Figure(go.Histogram(x=df.charges, nbinsx=40, marker_color=PAGES["insurance"]["accent"], opacity=.85))
            fb.add_vline(x=price, line_color="#FB7185", line_width=3, annotation_text="your estimate")
            fb.update_layout(title="Distribution of charges", xaxis_title="Charges ($)", yaxis_title="People", bargap=.05)

            fc = go.Figure()
            for s_, col_, nm in [("no", "#2DD4BF", "Non-smoker"), ("yes", "#FB7185", "Smoker")]:
                d = df[df.smoker == s_]
                fc.add_trace(go.Scatter(x=d.bmi, y=d.charges, mode="markers", name=nm,
                                        marker=dict(size=6, color=col_, opacity=.6)))
            fc.update_layout(title="BMI vs charges", xaxis_title="BMI", yaxis_title="Charges ($)")

            g = df.groupby(["region", "smoker"]).charges.mean().unstack()
            fd = go.Figure()
            for s_, col_, nm in [("no", "#2DD4BF", "Non-smoker"), ("yes", "#FB7185", "Smoker")]:
                fd.add_trace(go.Bar(x=g.index, y=g[s_], name=nm, marker_color=col_))
            fd.update_layout(barmode="group", title="Average charges by region", yaxis_title="Charges ($)")

            corr = df.assign(smoker=(df.smoker == "yes").astype(int), sex=(df.sex == "male").astype(int)) \
                     .drop(columns="region").corr()
            fe = go.Figure(go.Heatmap(z=corr.values, x=corr.columns, y=corr.columns, zmid=0, colorscale="RdBu_r",
                                      text=np.round(corr.values, 2), texttemplate="%{text}"))
            fe.update_layout(title="Correlation heatmap")

            sm = df.groupby("smoker").charges.agg(["mean", "median"])
            ff = go.Figure()
            ff.add_trace(go.Bar(x=["Non-smoker", "Smoker"], y=sm["mean"], name="Mean", marker_color="#38BDF8"))
            ff.add_trace(go.Bar(x=["Non-smoker", "Smoker"], y=sm["median"], name="Median", marker_color="#A78BFA"))
            ff.update_layout(barmode="group", title="Mean vs median charges", yaxis_title="Charges ($)")

            r1 = st.columns(2, gap="large")
            chart(r1[0], "d_age", fa, 340)
            chart(r1[1], "d_hist", fb, 340)
            r2 = st.columns(2, gap="large")
            chart(r2[0], "d_bmi", fc, 340)
            chart(r2[1], "d_reg", fd, 340)
            r3 = st.columns(2, gap="large")
            chart(r3[0], "d_corr", fe, 360)
            chart(r3[1], "d_mean", ff, 360)

    # ── tab 3 ────────────────────────────────────────────────────────────────
    with tab3:
        ev = insurance_eval(load_insurance_df())
        m = pkg.get("metrics", {})
        if ev is not None:
            row = ev["table"].loc["Polynomial (deg 2)"]
            m = dict(R2=row.R2, MAE=row.MAE, RMSE=row.RMSE)
        a, b, c = st.columns(3)
        a.markdown(stat_card("Test R²", f"{m.get('R2', 0):.3f}"), unsafe_allow_html=True)
        b.markdown(stat_card("Test MAE", f"${m.get('MAE', 0):,.0f}"), unsafe_allow_html=True)
        c.markdown(stat_card("Test RMSE", f"${m.get('RMSE', 0):,.0f}"), unsafe_allow_html=True)
        if ev is None:
            st.info("Dataset not available.")
        else:
            tb = ev["table"]
            names = list(tb.index)
            g1 = go.Figure()
            g1.add_trace(go.Bar(x=names, y=tb.MAE, name="MAE", marker_color="#38BDF8"))
            g1.add_trace(go.Bar(x=names, y=tb.RMSE, name="RMSE", marker_color="#A78BFA"))
            g1.update_layout(barmode="group", title="Model comparison (test set, lower is better)", yaxis_title="Error ($)")
            g2 = go.Figure(go.Bar(x=names, y=tb.R2, marker_color=["#94A3B8", PAGES["insurance"]["accent"], "#94A3B8"],
                                  text=[f"{v:.3f}" for v in tb.R2], textposition="outside"))
            g2.update_layout(title="R² by model (higher is better)", yaxis=dict(range=[0, 1.05]))
            g3 = go.Figure()
            g3.add_trace(go.Scatter(x=ev["ks"], y=ev["tr"], name="Train RMSE", line=dict(color="#2DD4BF", width=3)))
            g3.add_trace(go.Scatter(x=ev["ks"], y=ev["va"], name="Validation RMSE", line=dict(color="#FB7185", width=3)))
            g3.add_vline(x=ev["best_k"], line_dash="dash", line_color=t["muted"], annotation_text=f"best K = {ev['best_k']}")
            g3.update_layout(title="KNN: choosing K", xaxis_title="K", yaxis_title="RMSE ($)")
            yt, yp = ev["y_test"], ev["y_pred"]
            lim = [0, float(max(yt.max(), yp.max()))]
            g4 = go.Figure()
            g4.add_trace(go.Scatter(x=yt, y=yp, mode="markers", name="Test samples",
                                    marker=dict(size=7, color=PAGES["insurance"]["accent"], opacity=.7)))
            g4.add_trace(go.Scatter(x=lim, y=lim, mode="lines", name="Perfect prediction",
                                    line=dict(color="#FB7185", dash="dash")))
            g4.update_layout(title="Predicted vs actual (polynomial)", xaxis_title="Actual ($)", yaxis_title="Predicted ($)")
            g5 = go.Figure(go.Histogram(x=yt - yp, nbinsx=35, marker_color="#A78BFA", opacity=.9))
            g5.update_layout(title="Residuals (actual − predicted)", xaxis_title="Error ($)", yaxis_title="Count", bargap=.05)
            r1 = st.columns(2, gap="large")
            chart(r1[0], "q_cmp", g1, 340)
            chart(r1[1], "q_r2", g2, 340)
            r2 = st.columns(2, gap="large")
            chart(r2[0], "q_knn", g3, 340)
            chart(r2[1], "q_pva", g4, 340)
            r3 = st.columns(2, gap="large")
            chart(r3[0], "q_res", g5, 320)
            with r3[1].container(border=True, key="panel_q_note"):
                st.markdown("#### Pipeline")
                st.markdown(
                    "1. **StandardScaler** on age, BMI, children  \n2. **One-hot** on sex, smoker, region  \n"
                    "3. **Polynomial features** (degree 2)  \n4. **Linear regression**"
                )
                st.caption("An educational estimate, not an insurance quote.")


# ══════════════════════════════════════════════════════════════════════════════
# SPAM
# ══════════════════════════════════════════════════════════════════════════════
_STOP = set(ENGLISH_STOP_WORDS) - {"no", "not", "nor", "never"}
_PUNCT = str.maketrans("", "", string.punctuation)


def clean_text(text: str) -> str:
    """Exactly the cleaning function used in the notebook."""
    text = html.unescape(str(text)).lower()
    text = re.sub(r"<[^>]+", " ", text)
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"\d+", " ", text)
    text = text.translate(_PUNCT)
    return " ".join(w for w in text.split() if w not in _STOP)


SPAM_EXAMPLES = {
    "👋 Friendly": "Hey, are we still meeting for lunch tomorrow?",
    "🎁 Prize scam": "Congratulations! You have won a FREE iPhone 15. Claim your prize now by clicking this link!",
    "🏦 Bank phish": "URGENT! Your bank account has been suspended. Verify your details immediately at www.fakebank.com",
    "🏠 Family": "Ill be home in 20 minutes. Please start preparing dinner.",
}


def set_sms(text: str):
    st.session_state.sms_text = text


def analyze_sms():
    st.session_state.sms_done = st.session_state.sms_text.strip()


def clear_sms():
    st.session_state.sms_text = ""
    st.session_state.sms_done = ""


def explain_message(pipe, cleaned: str):
    vec, svm = pipe.named_steps["tfidf"], pipe.named_steps["model"]
    row = vec.transform([cleaned])
    names = vec.get_feature_names_out()
    coef = svm.coef_[0]
    contrib = {names[i]: float(row[0, i] * coef[i]) for i in row.nonzero()[1]}
    return contrib, float(svm.intercept_[0])


def highlight(message: str, contrib: dict) -> str:
    out = []
    for p in re.split(r"(\W+)", message):
        if p.strip() and p.lower() in contrib:
            cls = "s" if contrib[p.lower()] > 0 else "h"
            out.append(f"<mark class='{cls}'>{html.escape(p)}</mark>")
        else:
            out.append(html.escape(p))
    return "".join(out)


def page_spam():
    topbar()
    hero(
        "spam", "SMS Spam Guard",
        "Paste a text message and press Analyze. A TF-IDF + Linear SVM model decides if it is spam and shows the words behind its decision.",
        ["TF-IDF", "Linear SVM", "NLP"],
    )
    pipe = load_model("SMS_Spam_Classification.pkl")
    if pipe is None:
        st.error("`models/SMS_Spam_Classification.pkl` was not found.")
        return
    t = T()
    st.session_state.setdefault("sms_text", "")
    st.session_state.setdefault("sms_done", "")

    with st.container(border=True, key="panel_sms_in"):
        st.markdown("#### Your message")
        st.text_area("Message", key="sms_text", height=120, label_visibility="collapsed",
                     placeholder="Type or paste an SMS message here…")
        st.markdown("<div style='height:.4rem'></div>", unsafe_allow_html=True)
        st.caption("Quick examples")
        cols = st.columns(len(SPAM_EXAMPLES), gap="medium")
        for col, (label, txt) in zip(cols, SPAM_EXAMPLES.items()):
            col.button(label, key=f"ex_{label}", on_click=set_sms, args=(txt,), width="stretch")
        st.markdown("<div style='height:.6rem'></div>", unsafe_allow_html=True)
        b1, b2 = st.columns([4, 1], gap="medium")
        b1.button("🔍  Analyze message", key="sms_go", type="primary", on_click=analyze_sms, width="stretch")
        b2.button("🗑️ Clear", key="sms_clear", on_click=clear_sms, width="stretch")

    msg = st.session_state.sms_done
    st.markdown("<div style='height:1rem'></div>", unsafe_allow_html=True)
    if not msg:
        st.markdown("<div class='banner warn'>Write a message (or pick an example), then press <b>Analyze message</b>.</div>",
                    unsafe_allow_html=True)
        return
    if st.session_state.sms_text.strip() != msg:
        st.caption("The text was edited after the last analysis. Press **Analyze message** to update the result.")

    cleaned = clean_text(msg)
    if not cleaned:
        st.warning("After cleaning (stop-words, numbers and links removed) nothing is left to analyse. Try a longer message.")
        return

    score = float(pipe.decision_function([cleaned])[0])
    is_spam = score > 0
    likelihood = float(1 / (1 + np.exp(-2.5 * score)))
    contrib, intercept = explain_message(pipe, cleaned)
    has_link = bool(re.search(r"http\S+|www\.\S+", msg.lower()))

    cls, icon, title = ("spam", "🚨", "Spam detected") if is_spam else ("ham", "✅", "Looks legitimate (ham)")
    bar = "#FB7185" if is_spam else "#34D399"
    st.markdown(
        f"<div class='verdict {cls}'><div class='big'>{icon}</div><div style='flex:1'><h2>{title}</h2>"
        f"<p>Spam likelihood ≈ <b>{likelihood*100:.0f}%</b> · SVM margin {score:+.2f}</p>"
        f"<div class='meter'><div class='fill' style='width:{likelihood*100:.0f}%;background:{bar}'></div></div>"
        f"<div class='meter-labels'><span>HAM</span><span>SPAM</span></div></div></div>",
        unsafe_allow_html=True,
    )
    s = st.columns(4, gap="medium")
    s[0].markdown(stat_card("Characters", f"{len(msg)}"), unsafe_allow_html=True)
    s[1].markdown(stat_card("Words", f"{len(msg.split())}"), unsafe_allow_html=True)
    s[2].markdown(stat_card("Link inside", "Yes" if has_link else "No", "#FB7185" if has_link else "#34D399"), unsafe_allow_html=True)
    s[3].markdown(stat_card("Words the model knows", f"{len(contrib)}"), unsafe_allow_html=True)
    st.markdown("<div style='height:.8rem'></div>", unsafe_allow_html=True)

    tab_e, tab_l = st.tabs(["🔎 Explanation", "🧠 What the model learned"])
    with tab_e:
        left, right = st.columns([1.1, 1], gap="large")
        with left.container(border=True, key="panel_msg"):
            st.markdown("#### Words the model noticed")
            st.markdown(f"<div class='msgbox'>{highlight(msg, contrib)}</div>", unsafe_allow_html=True)
            st.caption("🟥 pushes toward spam · 🟩 pushes toward ham. Words outside the model's vocabulary are ignored.")
        top = sorted(contrib.items(), key=lambda kv: abs(kv[1]), reverse=True)[:8]
        if contrib:
            fb = go.Figure(go.Bar(x=[v for _, v in top][::-1], y=[k for k, _ in top][::-1], orientation="h",
                                  marker_color=["#FB7185" if v > 0 else "#34D399" for _, v in top][::-1]))
            fb.update_layout(title="Top word contributions", xaxis_title="← ham        spam →")
            chart(right, "sp_bar", fb, 300)

            # waterfall: intercept + words -> margin
            rest = sum(contrib.values()) - sum(v for _, v in top)
            labels = ["bias"] + [k for k, _ in top] + (["other words"] if abs(rest) > 1e-9 else []) + ["margin"]
            vals = [intercept] + [v for _, v in top] + ([rest] if abs(rest) > 1e-9 else []) + [0]
            fw = go.Figure(go.Waterfall(
                x=labels, y=vals, measure=["relative"] * (len(labels) - 1) + ["total"],
                increasing=dict(marker=dict(color="#FB7185")), decreasing=dict(marker=dict(color="#34D399")),
                totals=dict(marker=dict(color=PAGES["spam"]["accent"])),
                connector=dict(line=dict(color=t["grid"])),
            ))
            fw.update_layout(title="How the SVM margin is built (>0 = spam)", yaxis_title="margin")
            pos = sum(v for v in contrib.values() if v > 0)
            neg = -sum(v for v in contrib.values() if v < 0)
            fd = go.Figure(go.Pie(labels=["Spam signals", "Ham signals"], values=[max(pos, 1e-9), max(neg, 1e-9)], hole=.62,
                                  marker=dict(colors=["#FB7185", "#34D399"]), textinfo="percent", sort=False))
            fd.update_layout(title="Balance of evidence")
            r2 = st.columns([1.4, 1], gap="large")
            chart(r2[0], "sp_wf", fw, 340)
            chart(r2[1], "sp_pie", fd, 340)
        else:
            right.info("None of the words in this message are in the model's vocabulary.")
        with st.expander("Cleaned text sent to the model"):
            st.code(cleaned, language=None)
            st.caption("Likelihood is a sigmoid of the SVM margin, an approximation (LinearSVC has no calibrated probabilities).")

    with tab_l:
        vec, svm = pipe.named_steps["tfidf"], pipe.named_steps["model"]
        names, coef = vec.get_feature_names_out(), svm.coef_[0]
        order = np.argsort(coef)
        top_ham, top_spam = order[:12], order[-12:][::-1]
        in_msg = set(contrib)
        def words_chart(idx, color, ttl):
            f = go.Figure(go.Bar(x=coef[idx][::-1], y=[names[i] for i in idx][::-1], orientation="h",
                                 marker_color=[color if names[i] not in in_msg else t["text"] for i in idx][::-1]))
            f.update_layout(title=ttl, xaxis_title="weight")
            return f
        a, b, c = st.columns(3, gap="medium")
        a.markdown(stat_card("Vocabulary size", f"{len(names):,}"), unsafe_allow_html=True)
        b.markdown(stat_card("Spam-leaning words", f"{int((coef > 0).sum()):,}", "#FB7185"), unsafe_allow_html=True)
        c.markdown(stat_card("Ham-leaning words", f"{int((coef < 0).sum()):,}", "#34D399"), unsafe_allow_html=True)
        r = st.columns(2, gap="large")
        chart(r[0], "sp_top", words_chart(top_spam, "#FB7185", "Top spam words"), 420)
        chart(r[1], "sp_ham", words_chart(top_ham, "#34D399", "Top ham words"), 420)
        fh = go.Figure(go.Histogram(x=coef, nbinsx=60, marker_color=PAGES["spam"]["accent"], opacity=.9))
        fh.update_layout(title="Distribution of word weights", xaxis_title="weight", yaxis_title="Words", bargap=.05)
        chart(st.container(), "sp_hist", fh, 300)
        st.caption("Words that appear in your message are drawn in the neutral text color.")


# ══════════════════════════════════════════════════════════════════════════════
# FRUITS
# ══════════════════════════════════════════════════════════════════════════════
FRUIT_EMOJI = {"Cherry": "🍒", "Peach": "🍑", "Pepper": "🫑", "Tomato": "🍅"}
FRUIT_COLOR = {"Cherry": "#FB7185", "Peach": "#FDBA74", "Pepper": "#A3E635", "Tomato": "#F87171"}


def to_rgb_array(img: Image.Image) -> np.ndarray:
    if img.mode in ("RGBA", "LA", "P"):
        bg = Image.new("RGB", img.size, (255, 255, 255))
        rgba = img.convert("RGBA")
        bg.paste(rgba, mask=rgba.split()[-1])
        img = bg
    return np.array(img.convert("RGB"))


def hog_features(rgb: np.ndarray, pkg: dict):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    gray = cv2.resize(gray, tuple(pkg["img_size"]))
    feat, vis = hog(gray, orientations=pkg["orientations"], pixels_per_cell=pkg["pixels_per_cell"],
                    cells_per_block=pkg["cells_per_block"], visualize=True)
    return feat.astype(np.float32), vis


def color_hist(rgb: np.ndarray, size) -> np.ndarray:
    small = cv2.resize(rgb, tuple(size))
    hist = cv2.calcHist([small], [0, 1, 2], None, [8, 8, 8], [0, 256, 0, 256, 0, 256])
    return cv2.normalize(hist, hist)


def dominant_colors(h3: np.ndarray, k=6):
    items = [(float(h3[r, g, b]), r, g, b) for r in range(8) for g in range(8) for b in range(8) if min(r, g, b) < 7]
    items = sorted(items, reverse=True)[:k]
    tot = sum(i[0] for i in items) or 1
    return [(f"#{r*32+16:02X}{g*32+16:02X}{b*32+16:02X}", v / tot * 100) for v, r, g, b in items]


def page_fruits():
    topbar()
    hero(
        "fruits", "Fruit Vision",
        "Upload a photo and compare a supervised model (HOG + Logistic Regression) with an unsupervised one "
        "(Color Histogram + K-Means). Both know four fruits.",
        ["HOG", "Logistic Regression", "K-Means", "Color Histogram"],
    )
    lr_pkg = load_model("Logistic_Regression_HOG.pkl")
    km_pkg = load_model("KMeans_Color.pkl")
    if lr_pkg is None or km_pkg is None:
        st.error("Fruit model files are missing from `models/`.")
        return
    t = T()
    classes = list(lr_pkg["label_encoder"].classes_)
    st.caption("Classes: " + " · ".join(f"{FRUIT_EMOJI.get(c, '')} {c}" for c in classes))

    with st.container(border=True, key="panel_upload"):
        src = st.file_uploader("Fruit photo", type=["jpg", "jpeg", "png", "webp"], label_visibility="collapsed")
    if src is None:
        st.markdown("<div class='banner warn' style='margin-top:1rem'>Add a photo of a cherry, peach, pepper or tomato. "
                    "A single fruit on a plain background works best.</div>", unsafe_allow_html=True)
        return

    rgb = to_rgb_array(Image.open(src))

    feat, hog_vis = hog_features(rgb, lr_pkg)
    proba = lr_pkg["model"].predict_proba(lr_pkg["scaler"].transform(feat.reshape(1, -1)))[0]
    lr_idx = int(np.argmax(proba))
    lr_name = classes[lr_idx]

    hist3d = color_hist(rgb, lr_pkg["img_size"])
    xh = hist3d.flatten().reshape(1, -1)
    km = km_pkg["model"]
    cluster = int(km.predict(xh)[0])
    km_name = km_pkg["label_encoder"].classes_[int(km_pkg["cluster_mapping"][cluster])]
    dists = np.linalg.norm(km.cluster_centers_ - xh, axis=1)
    best_per_fruit = {}
    for k, d in enumerate(dists):
        nm = km_pkg["label_encoder"].classes_[int(km_pkg["cluster_mapping"][k])]
        best_per_fruit[nm] = min(d, best_per_fruit.get(nm, np.inf))

    st.markdown("<div style='height:1rem'></div>", unsafe_allow_html=True)
    col_img, col_res = st.columns([1, 2], gap="large")
    col_img.image(rgb, caption="Your image", width="stretch")
    with col_res:
        if lr_name == km_name:
            st.markdown(f"<div class='banner ok'>✅ Both models agree: <b>{FRUIT_EMOJI.get(lr_name, '')} {lr_name}</b></div>",
                        unsafe_allow_html=True)
        else:
            st.markdown(f"<div class='banner warn'>⚠️ The models disagree. Logistic Regression says <b>{lr_name}</b>, "
                        f"K-Means says <b>{km_name}</b>. The supervised model is usually more reliable.</div>",
                        unsafe_allow_html=True)
        a, b = st.columns(2, gap="medium")
        a.markdown(
            f"<div class='fruitcard' style='border-top:4px solid {FRUIT_COLOR.get(lr_name, '#888')}'>"
            f"<span class='em'>{FRUIT_EMOJI.get(lr_name, '')}</span><div class='tag'>Logistic Regression · HOG</div>"
            f"<div class='name'>{lr_name}</div><div style='color:var(--muted)'>confidence {proba[lr_idx]*100:.1f}%</div></div>",
            unsafe_allow_html=True)
        b.markdown(
            f"<div class='fruitcard' style='border-top:4px solid {FRUIT_COLOR.get(km_name, '#888')}'>"
            f"<span class='em'>{FRUIT_EMOJI.get(km_name, '')}</span><div class='tag'>K-Means · Color histogram</div>"
            f"<div class='name'>{km_name}</div><div style='color:var(--muted)'>cluster #{cluster} of {km.n_clusters}</div></div>",
            unsafe_allow_html=True)
        if proba[lr_idx] < 0.6:
            st.markdown("<div class='banner warn' style='margin-top:1rem'>Low confidence. The photo may show a fruit outside "
                        "these four classes, or have a busy background.</div>", unsafe_allow_html=True)

    st.markdown("<div style='height:1rem'></div>", unsafe_allow_html=True)
    order = np.argsort(proba)
    f1 = go.Figure(go.Bar(x=proba[order] * 100, y=[classes[i] for i in order], orientation="h",
                          marker_color=[FRUIT_COLOR.get(classes[i], "#888") for i in order],
                          text=[f"{proba[i]*100:.1f}%" for i in order], textposition="outside"))
    f1.update_layout(title="Logistic Regression probabilities", xaxis=dict(range=[0, 118], title="%"))
    names = sorted(best_per_fruit, key=best_per_fruit.get, reverse=True)
    f2 = go.Figure(go.Bar(x=[best_per_fruit[n] for n in names], y=names, orientation="h",
                          marker_color=[FRUIT_COLOR.get(n, "#888") for n in names]))
    f2.update_layout(title="K-Means: distance to nearest cluster (shorter = closer)", xaxis_title="distance")
    c1, c2 = st.columns(2, gap="large")
    chart(c1, "fr_proba", f1, 300)
    chart(c2, "fr_dist", f2, 300)

    tab_c, tab_s = st.tabs(["🎨 Color analysis", "📐 Shape analysis"])
    with tab_c:
        dom = dominant_colors(hist3d)
        f3 = go.Figure(go.Bar(x=[h for h, _ in dom], y=[v for _, v in dom], marker_color=[h for h, _ in dom],
                              marker_line=dict(color=t["grid"], width=1), text=[f"{v:.0f}%" for _, v in dom],
                              textposition="outside"))
        f3.update_layout(title="Dominant colors (white background ignored)", yaxis=dict(title="share %", range=[0, 110]))
        f4 = go.Figure()
        bins = [f"{i*32}-{i*32+31}" for i in range(8)]
        for axis, nm, col in [((1, 2), "Red", "#F87171"), ((0, 2), "Green", "#4ADE80"), ((0, 1), "Blue", "#60A5FA")]:
            f4.add_trace(go.Bar(x=bins, y=hist3d.sum(axis=axis), name=nm, marker_color=col))
        f4.update_layout(barmode="group", title="Color histogram (8 bins per channel)", xaxis_title="intensity")
        small = cv2.resize(rgb, (128, 128))
        f5 = go.Figure()
        for ch, nm, col in [(0, "Red", "#F87171"), (1, "Green", "#4ADE80"), (2, "Blue", "#60A5FA")]:
            cnt = np.bincount(small[..., ch].ravel(), minlength=256).astype(float)
            cnt = np.convolve(cnt, np.ones(7) / 7, mode="same")
            f5.add_trace(go.Scatter(x=np.arange(256), y=cnt, name=nm, mode="lines", line=dict(color=col, width=2),
                                    fill="tozeroy", opacity=.5))
        f5.update_layout(title="Pixel intensity distribution", xaxis_title="intensity (0-255)", yaxis_title="pixels")
        r = st.columns(2, gap="large")
        chart(r[0], "fr_dom", f3, 320)
        chart(r[1], "fr_hist", f4, 320)
        chart(st.container(), "fr_int", f5, 300)

    with tab_s:
        energy = feat.reshape(-1, lr_pkg["orientations"]).sum(axis=0)
        step = 180 / lr_pkg["orientations"]
        f6 = go.Figure(go.Barpolar(r=energy, theta=np.arange(lr_pkg["orientations"]) * step + step / 2, width=step,
                                   marker_color=PAGES["fruits"]["accent"], marker_line=dict(color=t["bg"], width=1)))
        f6.update_layout(title="Edge orientation energy",
                         polar=dict(sector=[0, 180], bgcolor="rgba(0,0,0,0)",
                                    radialaxis=dict(gridcolor=t["grid"], showticklabels=False),
                                    angularaxis=dict(gridcolor=t["grid"], tickfont=dict(color=t["text"]))))
        vis = hog_vis / (hog_vis.max() or 1)
        r = st.columns(2, gap="large")
        with r[0].container(border=True, key="panel_hogimg"):
            st.image(cv2.resize((vis * 255).astype(np.uint8), (300, 300), interpolation=cv2.INTER_NEAREST),
                     caption="HOG edge map (32×32 grayscale)", clamp=True)
        chart(r[1], "fr_polar", f6, 380)


# Embedded copy of insurance.csv (gzip + base64) used when no csv file is found
_INSURANCE_B64 = (
    "H4sIAPklC2sC/4Vd27IkuW18P99yooLEhZfPke2xpLCljdi1w/bfG8mqLoIEZ1aPq57uU0Xilkgk/vLXH99//Pjf73/5x9+///Vv"
    "f//Pf/v9xz+///jHb//x4/fv33/89e+//dP+819+/+uPP75y//73H//4y3/++KZ69e/0/X8//vj+47f//q+//c+PP/7rO5fW5Ook"
    "X7l9j48xX7V+5+9//nZ/7Mdf8LFKeqkSf9H7sW9ePyMi/ZJCX/Z/3T9IV01qP2kf++dvvz+/SLnbL0pNJX8xPZ9sV2v7B7mVcjX7"
    "0S/O7zPoVeX+4PxhrlquQrl8Sfl80J5CZH+KRpIubb18cXVvxb6R15+u1PKlSccH74/1q/E3vR8b31cklUtyql8lub+wSXjm1omv"
    "zKXTF+nzjeUich8c30iV8sWU2leh9xvtg8vBPZ9sqV12LPmLnvfN9lrdu7nPt9k/b8JfOl+NPQrt7zDn1NNVc21f9DyykP3F4Xe5"
    "l5yvqrXiat1/oFzFvernd7lexPVL3+dg+/52f24+sL28Xi9muzafx7A31UTDm+GuV65ZFY9y/4Hp4vC8qSS6uOkXp+et6MXh2nPB"
    "3yfFnxyXK6Xwu5kJt1NKH1/5+Sxdsj+yZLv/lcu0JLlyfM/2uynb1Zf3u7LZn30Z/sL5u1xrylerpc072K5kt4fWu1Uo8dVTrvZi"
    "vK1X2g00S7KvzMx2u/j9JF+pxacWUft11mzfqu6paw1/QCYq7Sr2nvQ9w1xxBu6wbzOwf33lTvalZtKflw6z2k6nVXtDRO8BlniA"
    "qs08Uh1vexoK53hxzN9cuXW7Es4X2h/8rdv5lWZvrVe8nM+HOO+mnHEwV+q1T1dYxmVY/0DNuYu5zJ5lGkq6hIJDzMV8hrB5MWf0"
    "9qp70d0vZS3ZrLIz26su75e23QqIYQRfrO8fWGq8Yb1WuagWhhF8XEMMEdJy5YvNXZO4V132F81JzIKKd9f44cdrujjRYSfa6pc8"
    "l8B83sczzI8V84UWJio5Z8141u3rCmeLWNq/+HMcZmC6+5lifsZewn2dPx8L3oNSsZ8g3Ht3r9guS9Hd+TN3eytacBTzo4LguQcy"
    "tfjUidiHCbsbHJwDFcSZbm6Jy3v5yd+t+6dbTd2cob/8sBKKl58yLD7Z3aLsYmPh3YpZK+ICTqV9rn+41GTP2+zK0Pz7LOYcgoTd"
    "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"
)


# ──────────────────────────────────────────────────────────────────────────────
{"home": page_home, "insurance": page_insurance, "spam": page_spam, "fruits": page_fruits}[page]()
