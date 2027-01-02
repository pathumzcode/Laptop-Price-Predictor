import hashlib
import os
import pickle
import logging
from pathlib import Path

import pandas as pd
import streamlit as st

logger = logging.getLogger(__name__)
APP_ENV = os.environ.get('APP_ENV', 'development').strip().lower()
IS_PRODUCTION = APP_ENV == 'production'
MODEL_SHA256 = os.environ.get('MODEL_SHA256', '').strip().lower()

if IS_PRODUCTION and not MODEL_SHA256:
    raise RuntimeError('MODEL_SHA256 must be configured when APP_ENV=production.')
if MODEL_SHA256 and (len(MODEL_SHA256) != 64 or any(c not in '0123456789abcdef' for c in MODEL_SHA256)):
    raise RuntimeError('MODEL_SHA256 must be a 64-character SHA-256 hex digest.')

st.set_page_config(
    page_title="Laptop Price Predictor",
    page_icon="💻",
    layout="wide",
)

EUR_TO_USD = 1.17
MODEL_PATH = Path(__file__).with_name("predictor_normalized.pickle")

COMPANIES = {
    "Acer": "Acer",
    "Apple": "Apple",
    "Asus": "Asus",
    "Dell": "Dell",
    "HP": "HP",
    "Lenovo": "Lenovo",
    "MSI": "MSI",
    "Toshiba": "Toshiba",
    "Other": "Other",
}
TYPES = {
    "2 in 1 Convertible": "2 in 1 Convertible",
    "Gaming": "Gaming",
    "Netbook": "Netbook",
    "Notebook": "Notebook",
    "Ultrabook": "Ultrabook",
    "Workstation": "Workstation",
}
OPERATING_SYSTEMS = {
    "Windows": "Windows",
    "Mac": "Mac",
    "Linux": "Linux",
    "Other": "Other",
}
CPUS = {
    "Intel Core i3": "Intel Core i3",
    "Intel Core i5": "Intel Core i5",
    "Intel Core i7": "Intel Core i7",
    "AMD": "AMD",
    "Other": "Other",
}
GPUS = {
    "Intel": "Intel",
    "AMD": "AMD",
    "Nvidia": "Nvidia",
}

STYLESHEET_PATH = Path(__file__).with_name("static") / "style.css"


@st.cache_resource
def load_model():
    expected_hash = MODEL_SHA256
    if expected_hash:
        actual_hash = hashlib.sha256(MODEL_PATH.read_bytes()).hexdigest()
        if actual_hash.lower() != expected_hash:
            raise RuntimeError("The model integrity check failed.")

    with MODEL_PATH.open("rb") as model_file:
        return pickle.load(model_file)


st.html(
    f"<style>{STYLESHEET_PATH.read_text(encoding='utf-8')}</style>"
    """
    <style>
    [data-testid="stAppViewContainer"] {
        background: #090d12;
        color: #f3f7fa;
    }
    [data-testid="stHeader"] {
        background: transparent;
    }
    [data-testid="stToolbar"], footer {
        visibility: hidden;
    }
    .block-container {
        max-width: 920px;
        padding: 18px 18px 32px;
    }
    .st-key-form-panel {
        padding: 26px 30px 28px;
        border: 1px solid rgba(255, 255, 255, 0.11);
        border-radius: 14px;
        background: rgba(20, 28, 38, 0.78);
        box-shadow: 0 1px 3px rgba(0, 0, 0, 0.24);
    }
    .st-key-form-panel [data-testid="stForm"] {
        padding: 0;
        border: 0;
        background: transparent;
    }
    .streamlit-field-label {
        margin: 0;
        color: #d9e3e9;
        font-size: 13px;
        font-weight: 600;
        line-height: 42px;
    }
    .st-key-form-panel [data-testid="stSelectbox"] label,
    .st-key-form-panel [data-testid="stCheckbox"] label {
        color: #d9e3e9;
    }
    .st-key-form-panel [data-testid="stSelectbox"] [data-baseweb="select"] > div {
        min-height: 43px;
        border-color: rgba(255, 255, 255, 0.11);
        border-radius: 9px;
        background: rgba(5, 10, 15, 0.5);
        color: #f3f7fa;
    }
    .st-key-form-panel [data-testid="stFormSubmitButton"] button {
        min-height: 45px;
        border: 0;
        border-radius: 9px;
        color: #061313;
        background: #43d4c0;
        font-weight: 700;
    }
    .st-key-form-panel [data-testid="stFormSubmitButton"] button:hover {
        color: #061313;
        background: #75e5d6;
    }
    .result .result-label {
        color: #168a7a;
    }
    .result .price {
        color: #202833;
    }
    .result .result-copy,
    .result .placeholder {
        color: #617181;
    }
    @media (max-width: 600px) {
        .block-container {
            padding: 18px 10px 28px;
        }
        .st-key-form-panel {
            padding: 22px 18px;
        }
        .streamlit-field-label {
            line-height: 1.4;
            margin-bottom: 6px;
        }
        .st-key-form-panel [data-testid="stHorizontalBlock"] {
            flex-wrap: wrap;
        }
        .st-key-form-panel [data-testid="column"] {
            min-width: 100% !important;
        }
    }
    </style>
    """,
)

st.markdown(
    """
    <nav class="top-nav" aria-label="Primary navigation">
        <div class="brand"><span class="brand-icon" aria-hidden="true">▣</span> Laptop Price Predictor</div>
        <div class="status"><span></span> Model Ready</div>
    </nav>
    <header class="hero">
        <p class="eyebrow">AI-powered price estimation</p>
        <h1 class="title">Predict Your Laptop Price</h1>
        <p class="subtitle">Enter a few laptop specifications to get an estimated price.</p>
    </header>
    """,
    unsafe_allow_html=True,
)

with st.container(key="form-panel"):
    st.markdown(
        """
        <div class="section-heading">
            <h2>Laptop Specifications</h2>
            <p class="form-subtitle">Select the specifications of your laptop.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.form("laptop_specifications"):
        label_col, value_col = st.columns([1, 2.5], vertical_alignment="center")
        label_col.markdown('<p class="streamlit-field-label">Ram (GB)</p>', unsafe_allow_html=True)
        ram = value_col.selectbox(
            "Ram (GB)",
            [2, 4, 6, 8, 12, 16, 24, 32, 64],
            format_func=lambda value: f"{value} GB",
            label_visibility="collapsed",
        )

        label_col, value_col = st.columns([1, 2.5], vertical_alignment="center")
        label_col.markdown('<p class="streamlit-field-label">Weight (Kg)</p>', unsafe_allow_html=True)
        weight = value_col.selectbox(
            "Weight (Kg)",
            [0.92, 1.5, 2.0, 2.5, 3.0, 4.0],
            format_func=lambda value: {
                0.92: "Under 1 kg",
                1.5: "1 - 1.9 kg",
                2.0: "2 - 2.4 kg",
                2.5: "2.5 - 2.9 kg",
                3.0: "3 - 3.9 kg",
                4.0: "4 kg and above",
            }[value],
            label_visibility="collapsed",
        )

        label_col, value_col = st.columns([1, 2.5], vertical_alignment="center")
        label_col.markdown('<p class="streamlit-field-label">Company</p>', unsafe_allow_html=True)
        company = value_col.selectbox("Company", list(COMPANIES), label_visibility="collapsed")

        label_col, value_col = st.columns([1, 2.5], vertical_alignment="center")
        label_col.markdown('<p class="streamlit-field-label">Type Name</p>', unsafe_allow_html=True)
        laptop_type = value_col.selectbox("Type Name", list(TYPES), label_visibility="collapsed")

        label_col, value_col = st.columns([1, 2.5], vertical_alignment="center")
        label_col.markdown('<p class="streamlit-field-label">Operating System</p>', unsafe_allow_html=True)
        operating_system = value_col.selectbox(
            "Operating System", list(OPERATING_SYSTEMS), label_visibility="collapsed"
        )

        label_col, value_col = st.columns([1, 2.5], vertical_alignment="center")
        label_col.markdown('<p class="streamlit-field-label">CPU</p>', unsafe_allow_html=True)
        cpu = value_col.selectbox("CPU", list(CPUS), label_visibility="collapsed")

        label_col, value_col = st.columns([1, 2.5], vertical_alignment="center")
        label_col.markdown('<p class="streamlit-field-label">GPU</p>', unsafe_allow_html=True)
        gpu = value_col.selectbox("GPU", list(GPUS), label_visibility="collapsed")

        touchscreen_col, ips_col = st.columns(2)
        touchscreen = touchscreen_col.checkbox("Touch Screen")
        ips = ips_col.checkbox("IPS")
        predict = st.form_submit_button("Predict Price", use_container_width=True)

if predict:
    form_values = {
        "Ram_GB": float(ram),
        "Weight_KG": float(weight),
        "Company": COMPANIES[company],
        "TypeName": TYPES[laptop_type],
        "OpSys": OPERATING_SYSTEMS[operating_system],
        "CPU": CPUS[cpu],
        "GPU": GPUS[gpu],
        "Touchscreen": "Yes" if touchscreen else "No",
        "IPS": "Yes" if ips else "No",
    }

    try:
        model = load_model()
        predicted_eur = float(model.predict(pd.DataFrame([form_values]))[0])
        st.session_state["predicted_usd"] = round(predicted_eur * EUR_TO_USD, 2)
    except Exception:
        logger.exception("Laptop price prediction failed")
        st.session_state.pop("predicted_usd", None)
        st.error("Unable to calculate the estimate right now. Please try again later.")

if "predicted_usd" in st.session_state:
    st.markdown(
        f"""
        <section class="result" aria-live="polite" aria-label="Price estimate">
            <p class="result-label">Estimated Price</p>
            <p class="price">${st.session_state["predicted_usd"]:,.2f}</p>
            <p class="result-copy">Estimated based on the selected laptop specifications.</p>
        </section>
        """,
        unsafe_allow_html=True,
    )
else:
    st.markdown(
        """
        <section class="result" aria-live="polite" aria-label="Price estimate">
            <p class="placeholder">Your estimated price will appear here</p>
        </section>
        """,
        unsafe_allow_html=True,
    )

st.markdown(
    """
    <p class="disclaimer">Price estimates are for reference and may differ from actual market prices.</p>
    <footer class="site-footer"><p>&copy; 2026 Pathum Lakshan Bandara</p></footer>
    """,
    unsafe_allow_html=True,
)
