import os
import pickle
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from datetime import datetime

# ─────────────────────────────────────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="PRICE ORACLE | Neo-Commerce Intelligence",
    page_icon="🔮",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "xgboost_model7.pkl")

# ─────────────────────────────────────────────────────────────────────────────
# FEATURE SCHEMA (must match training order exactly)
# ─────────────────────────────────────────────────────────────────────────────
COUNTRY_COLUMNS = [
    "Austria", "Bahrain", "Belgium", "Brazil", "Canada", "Channel Islands",
    "Cyprus", "Czech Republic", "Denmark", "EIRE", "European Community",
    "Finland", "France", "Germany", "Greece", "Iceland", "Israel", "Italy",
    "Japan", "Lebanon", "Lithuania", "Malta", "Netherlands", "Norway",
    "Poland", "Portugal", "RSA", "Saudi Arabia", "Singapore", "Spain",
    "Sweden", "Switzerland", "USA", "United Arab Emirates",
    "United Kingdom", "Unspecified",
]

FEATURE_ORDER = (
    ["Quantity", "CustomerID", "Year", "Month", "Day", "Hour"]
    + [f"Country_{c}" for c in COUNTRY_COLUMNS]
    + ["StockCode_encoded"]
)

# ─────────────────────────────────────────────────────────────────────────────
# THEME — "Neo-Commerce" : deep-space navy + electric cyan + amber signal
# ─────────────────────────────────────────────────────────────────────────────
CYAN = "#00f0ff"
MAGENTA = "#b026ff"
AMBER = "#ffb020"
BG_DEEP = "#05061a"
BG_PANEL = "#0d0f2b"

st.markdown(f"""
<link href="https://fonts.googleapis.com/css2?family=Orbitron:wght@500;700;900&family=Space+Grotesk:wght@400;500;700&family=JetBrains+Mono:wght@400;600&display=swap" rel="stylesheet">
<style>
    #MainMenu, footer, header {{visibility: hidden;}}

    html, body, [class*="css"] {{
        font-family: 'Space Grotesk', sans-serif;
    }}

    .stApp {{
        background:
            radial-gradient(circle at 15% 10%, rgba(176, 38, 255, 0.16), transparent 40%),
            radial-gradient(circle at 85% 0%, rgba(0, 240, 255, 0.14), transparent 45%),
            radial-gradient(circle at 50% 100%, rgba(255, 176, 32, 0.08), transparent 50%),
            linear-gradient(180deg, {BG_DEEP} 0%, #08091f 100%);
        color: #e8e9ff;
    }}

    /* Scanline / grid texture */
    .stApp::before {{
        content: "";
        position: fixed; inset: 0;
        background-image:
            linear-gradient(rgba(0,240,255,0.035) 1px, transparent 1px),
            linear-gradient(90deg, rgba(0,240,255,0.035) 1px, transparent 1px);
        background-size: 42px 42px;
        pointer-events: none;
        z-index: 0;
    }}

    section[data-testid="stSidebar"] {{
        background: linear-gradient(180deg, #090a24 0%, #05061a 100%);
        border-right: 1px solid rgba(0,240,255,0.15);
    }}

    /* Hero title */
    .hero-wrap {{ padding: 6px 0 18px 0; }}
    .eyebrow {{
        font-family: 'JetBrains Mono', monospace;
        letter-spacing: 4px;
        font-size: 12px;
        color: {CYAN};
        opacity: 0.85;
        text-transform: uppercase;
    }}
    .hero-title {{
        font-family: 'Orbitron', sans-serif;
        font-weight: 900;
        font-size: 46px;
        line-height: 1.05;
        margin: 6px 0 4px 0;
        background: linear-gradient(90deg, {CYAN} 0%, #ffffff 45%, {MAGENTA} 100%);
        -webkit-background-clip: text;
        background-clip: text;
        -webkit-text-fill-color: transparent;
        text-shadow: 0 0 40px rgba(0,240,255,0.25);
    }}
    .hero-sub {{
        color: #9aa0c9;
        font-size: 15px;
        max-width: 640px;
    }}

    /* Glass card */
    .glass {{
        background: rgba(15, 18, 45, 0.55);
        border: 1px solid rgba(0, 240, 255, 0.18);
        border-radius: 18px;
        padding: 22px 24px;
        backdrop-filter: blur(14px);
        box-shadow: 0 8px 32px rgba(0,0,0,0.35), inset 0 1px 0 rgba(255,255,255,0.03);
        margin-bottom: 18px;
    }}
    .glass-tight {{ padding: 16px 18px; }}

    .section-label {{
        font-family: 'JetBrains Mono', monospace;
        font-size: 12px;
        letter-spacing: 2.5px;
        color: {CYAN};
        text-transform: uppercase;
        margin-bottom: 10px;
        display: flex; align-items: center; gap: 8px;
    }}
    .section-label::before {{
        content: "";
        width: 8px; height: 8px; border-radius: 50%;
        background: {CYAN};
        box-shadow: 0 0 10px {CYAN};
    }}

    /* Metric chips */
    .chip-row {{ display: flex; gap: 14px; flex-wrap: wrap; }}
    .chip {{
        flex: 1; min-width: 140px;
        background: rgba(255,255,255,0.03);
        border: 1px solid rgba(255,255,255,0.08);
        border-radius: 14px;
        padding: 14px 16px;
    }}
    .chip .val {{
        font-family: 'JetBrains Mono', monospace;
        font-size: 22px; font-weight: 700; color: #fff;
    }}
    .chip .lbl {{ font-size: 11px; color: #8b91b8; letter-spacing: 1px; text-transform: uppercase; margin-top: 2px;}}

    /* Buttons */
    .stButton>button {{
        background: linear-gradient(90deg, {CYAN}, {MAGENTA});
        color: #05061a;
        font-family: 'Orbitron', sans-serif;
        font-weight: 700;
        letter-spacing: 1.5px;
        border: none;
        border-radius: 12px;
        padding: 12px 20px;
        box-shadow: 0 0 22px rgba(0,240,255,0.35);
        transition: transform 0.15s ease, box-shadow 0.15s ease;
        width: 100%;
        text-transform: uppercase;
        font-size: 13px;
    }}
    .stButton>button:hover {{
        transform: translateY(-2px);
        box-shadow: 0 0 34px rgba(176,38,255,0.55);
    }}

    /* Inputs */
    div[data-baseweb="select"] > div, .stNumberInput input, .stDateInput input {{
        background: rgba(255,255,255,0.04) !important;
        border: 1px solid rgba(0,240,255,0.25) !important;
        border-radius: 10px !important;
        color: #e8e9ff !important;
    }}
    .stSlider [data-baseweb="slider"] {{ padding-top: 6px; }}

    /* Tabs */
    .stTabs [data-baseweb="tab-list"] {{
        gap: 6px;
        background: transparent;
    }}
    .stTabs [data-baseweb="tab"] {{
        background: rgba(255,255,255,0.03);
        border: 1px solid rgba(255,255,255,0.08);
        border-radius: 10px 10px 0 0;
        padding: 10px 18px;
        color: #9aa0c9;
        font-family: 'JetBrains Mono', monospace;
        font-size: 13px;
    }}
    .stTabs [aria-selected="true"] {{
        color: {CYAN} !important;
        border-color: rgba(0,240,255,0.4) !important;
        background: rgba(0,240,255,0.06) !important;
    }}

    .price-tag {{
        font-family: 'Orbitron', sans-serif;
        font-size: 64px;
        font-weight: 900;
        color: {AMBER};
        text-shadow: 0 0 30px rgba(255,176,32,0.45);
        line-height: 1;
    }}
    .price-caption {{
        font-family: 'JetBrains Mono', monospace;
        color: #8b91b8;
        font-size: 12px;
        letter-spacing: 2px;
        text-transform: uppercase;
        margin-top: 6px;
    }}

    hr {{ border-color: rgba(255,255,255,0.08); }}
</style>
""", unsafe_allow_html=True)

PLOTLY_TEMPLATE = go.layout.Template(
    layout=go.Layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#e8e9ff", family="Space Grotesk"),
        xaxis=dict(gridcolor="rgba(255,255,255,0.06)", zerolinecolor="rgba(255,255,255,0.08)"),
        yaxis=dict(gridcolor="rgba(255,255,255,0.06)", zerolinecolor="rgba(255,255,255,0.08)"),
        colorway=[CYAN, MAGENTA, AMBER, "#4d5eff", "#ff5da2"],
    )
)

# ─────────────────────────────────────────────────────────────────────────────
# MODEL LOADING
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)

model_load_error = None
try:
    model = load_model()
except Exception as e:
    model = None
    model_load_error = str(e)

# ─────────────────────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown(f"""
    <div style="text-align:center; padding: 10px 0 20px 0;">
        <div style="font-size:38px;">🔮</div>
        <div style="font-family:'Orbitron'; font-weight:900; font-size:20px;
                    background:linear-gradient(90deg,{CYAN},{MAGENTA});
                    -webkit-background-clip:text; -webkit-text-fill-color:transparent;">
            PRICE ORACLE
        </div>
        <div style="font-family:'JetBrains Mono'; font-size:10px; letter-spacing:2px; color:#8b91b8;">
            NEO-COMMERCE ENGINE v1.0
        </div>
    </div>
    <hr>
    """, unsafe_allow_html=True)

    st.markdown('<div class="section-label">System Status</div>', unsafe_allow_html=True)
    if model is not None:
        st.markdown(f"""
        <div class="chip-row">
            <div class="chip"><div class="val" style="color:{CYAN};">●&nbsp;LIVE</div><div class="lbl">Model</div></div>
        </div>
        """, unsafe_allow_html=True)
        st.caption(f"XGBRegressor · {model.n_estimators} trees · {len(FEATURE_ORDER)} features")
    else:
        st.error("Model failed to load")
        st.caption(model_load_error)

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div class="section-label">Navigation Tip</div>', unsafe_allow_html=True)
    st.caption("Use the tabs above to switch between the price predictor, model diagnostics, and the feature galaxy view.")

# ─────────────────────────────────────────────────────────────────────────────
# HERO
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero-wrap">
    <div class="eyebrow">// XGBOOST · REAL-TIME INFERENCE</div>
    <div class="hero-title">Unit Price Oracle</div>
    <div class="hero-sub">Predict transaction unit price from order signals — quantity, timing,
    origin country, and stock code — using a gradient-boosted regression core trained on
    global e-commerce transaction data.</div>
</div>
""", unsafe_allow_html=True)

tab_predict, tab_insights, tab_galaxy, tab_about = st.tabs(
    ["🔮  PREDICT", "📊  MODEL INSIGHTS", "🌌  DATA GALAXY", "ℹ️  ABOUT"]
)

# ─────────────────────────────────────────────────────────────────────────────
# TAB 1 — PREDICT
# ─────────────────────────────────────────────────────────────────────────────
with tab_predict:
    left, right = st.columns([1, 1.15], gap="large")

    with left:
        st.markdown('<div class="glass">', unsafe_allow_html=True)
        st.markdown('<div class="section-label">Order Signal Inputs</div>', unsafe_allow_html=True)

        c1, c2 = st.columns(2)
        with c1:
            quantity = st.number_input("Quantity", min_value=1, max_value=5000, value=12, step=1)
            customer_id = st.number_input("Customer ID", min_value=10000, max_value=99999, value=17850, step=1)
        with c2:
            stock_code_encoded = st.number_input("Stock Code (encoded)", min_value=0, max_value=4000, value=350, step=1)
            country = st.selectbox("Country", COUNTRY_COLUMNS, index=COUNTRY_COLUMNS.index("United Kingdom"))

        order_date = st.date_input("Order date", value=datetime(2011, 10, 15))
        order_hour = st.slider("Order hour (24h)", 0, 23, 13)

        st.markdown("</div>", unsafe_allow_html=True)

        predict_clicked = st.button("⚡ RUN PREDICTION")

    # Build feature vector
    def build_feature_vector():
        row = {
            "Quantity": quantity,
            "CustomerID": customer_id,
            "Year": order_date.year,
            "Month": order_date.month,
            "Day": order_date.day,
            "Hour": order_hour,
        }
        for c in COUNTRY_COLUMNS:
            row[f"Country_{c}"] = 1 if c == country else 0
        row["StockCode_encoded"] = stock_code_encoded
        return pd.DataFrame([row])[FEATURE_ORDER]

    with right:
        st.markdown('<div class="glass" style="min-height: 100%;">', unsafe_allow_html=True)
        st.markdown('<div class="section-label">Predicted Unit Price</div>', unsafe_allow_html=True)

        if predict_clicked and model is not None:
            X = build_feature_vector()
            pred = float(model.predict(X)[0])
            pred = max(pred, 0)
            st.session_state["last_pred"] = pred
            st.session_state["last_inputs"] = dict(
                quantity=quantity, customer_id=customer_id, stock_code=stock_code_encoded,
                country=country, hour=order_hour, date=str(order_date)
            )

        pred = st.session_state.get("last_pred")

        if pred is not None:
            gcol, tcol = st.columns([1, 1])
            with gcol:
                gauge_max = max(20, pred * 1.8)
                fig = go.Figure(go.Indicator(
                    mode="gauge+number",
                    value=round(pred, 2),
                    number={"prefix": "$", "font": {"size": 34, "color": AMBER, "family": "Orbitron"}},
                    gauge={
                        "axis": {"range": [0, gauge_max], "tickcolor": "#8b91b8"},
                        "bar": {"color": AMBER, "thickness": 0.3},
                        "bgcolor": "rgba(255,255,255,0.02)",
                        "borderwidth": 1,
                        "bordercolor": "rgba(255,255,255,0.1)",
                        "steps": [
                            {"range": [0, gauge_max*0.33], "color": "rgba(0,240,255,0.10)"},
                            {"range": [gauge_max*0.33, gauge_max*0.66], "color": "rgba(176,38,255,0.10)"},
                            {"range": [gauge_max*0.66, gauge_max], "color": "rgba(255,176,32,0.10)"},
                        ],
                    },
                ))
                fig.update_layout(template=PLOTLY_TEMPLATE, height=230, margin=dict(l=10, r=10, t=10, b=10))
                st.plotly_chart(fig, use_container_width=True)

            with tcol:
                st.markdown(f"""
                <div style="display:flex; flex-direction:column; justify-content:center; height:230px;">
                    <div class="price-tag">${pred:,.2f}</div>
                    <div class="price-caption">Estimated unit price</div>
                </div>
                """, unsafe_allow_html=True)

            inp = st.session_state["last_inputs"]
            st.markdown('<div class="chip-row">', unsafe_allow_html=True)
            st.markdown(f"""
                <div class="chip"><div class="val">{inp['quantity']}</div><div class="lbl">Quantity</div></div>
                <div class="chip"><div class="val">{inp['country'][:10]}</div><div class="lbl">Country</div></div>
                <div class="chip"><div class="val">{inp['hour']:02d}:00</div><div class="lbl">Hour</div></div>
                <div class="chip"><div class="val">${pred*inp['quantity']:,.0f}</div><div class="lbl">Est. line total</div></div>
            """, unsafe_allow_html=True)
            st.markdown("</div>", unsafe_allow_html=True)

            # Radar of normalized inputs
            radar_labels = ["Quantity", "Hour", "Day", "Month", "Stock Code"]
            radar_raw = [inp['quantity'], inp['hour'], order_date.day, order_date.month, inp['stock_code']]
            radar_max = [200, 23, 31, 12, 4000]
            radar_norm = [min(v/m, 1) for v, m in zip(radar_raw, radar_max)]

            fig_radar = go.Figure()
            fig_radar.add_trace(go.Scatterpolar(
                r=radar_norm + [radar_norm[0]],
                theta=radar_labels + [radar_labels[0]],
                fill='toself',
                line=dict(color=CYAN, width=2),
                fillcolor="rgba(0,240,255,0.15)",
                name="Order profile"
            ))
            fig_radar.update_layout(
                template=PLOTLY_TEMPLATE,
                polar=dict(
                    bgcolor="rgba(255,255,255,0.02)",
                    radialaxis=dict(visible=True, range=[0, 1], showticklabels=False, gridcolor="rgba(255,255,255,0.08)"),
                    angularaxis=dict(gridcolor="rgba(255,255,255,0.08)")
                ),
                height=260, margin=dict(l=30, r=30, t=20, b=20), showlegend=False,
            )
            st.plotly_chart(fig_radar, use_container_width=True)
        else:
            st.info("Set your order signals on the left, then hit **RUN PREDICTION** to summon a price.")

        st.markdown("</div>", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# TAB 2 — MODEL INSIGHTS
# ─────────────────────────────────────────────────────────────────────────────
with tab_insights:
    if model is None:
        st.warning("Model not available.")
    else:
        importances = model.feature_importances_
        imp_df = pd.DataFrame({"feature": FEATURE_ORDER, "importance": importances})
        imp_df = imp_df.sort_values("importance", ascending=False).head(15)

        c1, c2 = st.columns([1.4, 1], gap="large")
        with c1:
            st.markdown('<div class="glass">', unsafe_allow_html=True)
            st.markdown('<div class="section-label">Top Feature Importances</div>', unsafe_allow_html=True)

            fig_bar = go.Figure(go.Bar(
                x=imp_df["importance"][::-1],
                y=imp_df["feature"][::-1],
                orientation="h",
                marker=dict(
                    color=imp_df["importance"][::-1],
                    colorscale=[[0, MAGENTA], [0.5, CYAN], [1, AMBER]],
                    line=dict(color="rgba(255,255,255,0.15)", width=1)
                ),
            ))
            fig_bar.update_layout(
                template=PLOTLY_TEMPLATE, height=460,
                margin=dict(l=10, r=20, t=10, b=10),
                xaxis_title="Importance (gain)", yaxis_title=None
            )
            st.plotly_chart(fig_bar, use_container_width=True)
            st.markdown("</div>", unsafe_allow_html=True)

        with c2:
            st.markdown('<div class="glass">', unsafe_allow_html=True)
            st.markdown('<div class="section-label">Model Card</div>', unsafe_allow_html=True)
            st.markdown(f"""
            <div class="chip-row" style="flex-direction:column;">
                <div class="chip"><div class="val">XGBRegressor</div><div class="lbl">Algorithm</div></div>
                <div class="chip"><div class="val">{model.n_estimators}</div><div class="lbl">Estimators</div></div>
                <div class="chip"><div class="val">{model.learning_rate}</div><div class="lbl">Learning rate</div></div>
                <div class="chip"><div class="val">{len(FEATURE_ORDER)}</div><div class="lbl">Input features</div></div>
            </div>
            """, unsafe_allow_html=True)
            st.markdown("</div>", unsafe_allow_html=True)

            st.markdown('<div class="glass">', unsafe_allow_html=True)
            st.markdown('<div class="section-label">Reading This</div>', unsafe_allow_html=True)
            st.caption("Higher bars mean the model leans on that signal more heavily when forming its price estimate. Temporal features (year, day) dominate — a sign the model has learned pricing drift over the transaction window.")
            st.markdown("</div>", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# TAB 3 — DATA GALAXY (3D exploration)
# ─────────────────────────────────────────────────────────────────────────────
with tab_galaxy:
    st.markdown('<div class="glass">', unsafe_allow_html=True)
    st.markdown('<div class="section-label">Synthetic Feature-Space Galaxy</div>', unsafe_allow_html=True)
    st.caption("A simulated cloud of orders across Quantity × Hour × Stock Code, colored by model-predicted price, with your last prediction highlighted as a comet.")

    if model is not None:
        rng = np.random.default_rng(42)
        n_points = 400
        sample_qty = rng.integers(1, 200, n_points)
        sample_hour = rng.integers(6, 20, n_points)
        sample_stock = rng.integers(0, 3500, n_points)
        sample_day = rng.integers(1, 28, n_points)
        sample_month = rng.integers(1, 12, n_points)
        sample_year = rng.choice([2010, 2011], n_points)
        sample_cust = rng.integers(12000, 18000, n_points)
        sample_country_idx = rng.integers(0, len(COUNTRY_COLUMNS), n_points)

        rows = []
        for i in range(n_points):
            row = {
                "Quantity": sample_qty[i], "CustomerID": sample_cust[i],
                "Year": sample_year[i], "Month": sample_month[i],
                "Day": sample_day[i], "Hour": sample_hour[i],
            }
            for c in COUNTRY_COLUMNS:
                row[f"Country_{c}"] = 1 if COUNTRY_COLUMNS[sample_country_idx[i]] == c else 0
            row["StockCode_encoded"] = sample_stock[i]
            rows.append(row)

        X_sample = pd.DataFrame(rows)[FEATURE_ORDER]
        sample_preds = model.predict(X_sample)

        fig3d = go.Figure()
        fig3d.add_trace(go.Scatter3d(
            x=sample_qty, y=sample_hour, z=sample_stock,
            mode="markers",
            marker=dict(
                size=4, color=sample_preds, colorscale=[[0, MAGENTA], [0.5, CYAN], [1, AMBER]],
                opacity=0.75, colorbar=dict(title="Price", tickprefix="$"),
            ),
            name="Simulated orders",
            hovertemplate="Qty: %{x}<br>Hour: %{y}<br>Stock: %{z}<extra></extra>"
        ))

        last_inp = st.session_state.get("last_inputs")
        if last_inp is not None:
            fig3d.add_trace(go.Scatter3d(
                x=[last_inp["quantity"]], y=[last_inp["hour"]], z=[last_inp["stock_code"]],
                mode="markers",
                marker=dict(size=12, color=AMBER, symbol="diamond",
                            line=dict(color="white", width=2)),
                name="Your prediction"
            ))

        fig3d.update_layout(
            template=PLOTLY_TEMPLATE,
            scene=dict(
                xaxis_title="Quantity", yaxis_title="Hour", zaxis_title="Stock Code",
                bgcolor="rgba(0,0,0,0)",
                xaxis=dict(backgroundcolor="rgba(0,0,0,0)", gridcolor="rgba(255,255,255,0.08)"),
                yaxis=dict(backgroundcolor="rgba(0,0,0,0)", gridcolor="rgba(255,255,255,0.08)"),
                zaxis=dict(backgroundcolor="rgba(0,0,0,0)", gridcolor="rgba(255,255,255,0.08)"),
            ),
            height=620, margin=dict(l=0, r=0, t=10, b=0),
            legend=dict(orientation="h", y=0.02, x=0.01),
        )
        st.plotly_chart(fig3d, use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# TAB 4 — ABOUT
# ─────────────────────────────────────────────────────────────────────────────
with tab_about:
    st.markdown('<div class="glass">', unsafe_allow_html=True)
    st.markdown('<div class="section-label">About This Build</div>', unsafe_allow_html=True)
    st.markdown("""
    **Price Oracle** is an inference dashboard around a pre-trained `XGBRegressor` fit on
    online-retail transaction data (Quantity, Customer ID, order timestamp parts, Country,
    and an encoded Stock Code). Drop your own retrained `.pkl` in alongside this file — as
    long as it exposes the same 43-feature schema — and the app will pick it up automatically.

    **Files expected next to `app.py`:**
    - `xgboost_model7.pkl` — the trained model
    - `requirements.txt` — pinned dependencies

    **Notes**
    - The 3D Data Galaxy uses synthetic samples for visualization context only — it does not
      reveal or use the original training data.
    - Predictions are clipped at zero since unit price cannot be negative.
    """)
    st.markdown("</div>", unsafe_allow_html=True)