from datetime import datetime
import hashlib
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# 1. Page Configuration (must be the first Streamlit command)
st.set_page_config(
    page_title="Credit Card Fraud Detection & AI Risk Advisor",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

DATA_PATH = Path("data/credit_card_fraud_2026.csv")
HISTORY_PATH = Path("data/user_history.json")
MODELS_DIR = Path("models")


def is_auth_configured() -> bool:
    try:
        return "google" in st.secrets["auth"] and "client_id" in st.secrets["auth"]["google"]
    except Exception:
        return False


def is_logged_in() -> bool:
    return bool(getattr(st.user, "is_logged_in", False))


def load_history() -> dict:
    if not HISTORY_PATH.exists():
        return {}
    try:
        with open(HISTORY_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def save_history_entry(entry: dict) -> None:
    """Save scan/search activity to user's Gmail history if logged in, else session buffer."""
    if is_logged_in():
        email = getattr(st.user, "email", "unknown_user")
        all_history = load_history()
        user_records = all_history.get(email, [])
        user_records.insert(0, entry)
        all_history[email] = user_records[:100]  # Keep latest 100 searches per user
        HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(HISTORY_PATH, "w", encoding="utf-8") as f:
            json.dump(all_history, f, indent=2)
    else:
        st.session_state.setdefault("guest_buffer", []).insert(0, entry)


def sync_guest_buffer_on_login() -> None:
    """If the user ran searches right before logging in, attach them to their account."""
    if is_logged_in() and st.session_state.get("guest_buffer"):
        buffered = st.session_state.pop("guest_buffer")
        for item in reversed(buffered):
            save_history_entry(item)


sync_guest_buffer_on_login()


@st.cache_data
def load_data() -> pd.DataFrame:
    return pd.read_csv(DATA_PATH)


@st.cache_data
def load_metadata() -> tuple[dict, dict]:
    with open(MODELS_DIR / "feature_schema.json", "r", encoding="utf-8") as f:
        schema = json.load(f)
    with open(MODELS_DIR / "evaluation_results.json", "r", encoding="utf-8") as f:
        eval_results = json.load(f)
    return schema, eval_results


@st.cache_resource
def load_artifacts():
    preprocessor = joblib.load(MODELS_DIR / "preprocessor.joblib")
    model = joblib.load(MODELS_DIR / "best_model.joblib")
    return preprocessor, model


def generate_ai_recommendation(
    fraud_prob: float,
    threshold: float,
    input_values: dict,
    schema: dict,
    eval_results: dict,
) -> dict:
    """AI Decision-Support Recommender: maps risk score + feature deviations to actions."""
    fi_lookup = {
        item["feature"]: item["importance"]
        for item in eval_results["feature_importances"]
    }

    drivers = []
    for col in schema["numeric_cols"]:
        stats = schema["numeric_stats"][col]
        span = max(abs(stats["max"] - stats["min"]), 1e-6)
        val = float(input_values[col])
        deviation = abs(val - stats["median"]) / span
        score = deviation * fi_lookup.get(col, 0.01)
        drivers.append(
            {
                "feature": col.replace("_", " ").title(),
                "value": val,
                "median": stats["median"],
                "score": score,
            }
        )
    top_drivers = sorted(drivers, key=lambda d: d["score"], reverse=True)[:3]

    if fraud_prob >= max(0.75, threshold + 0.20):
        return {
            "level": "CRITICAL",
            "action": "BLOCK TRANSACTION & FREEZE CARD",
            "steps": [
                "Decline authorisation immediately to prevent financial loss.",
                "Place a temporary security hold on the card and notify the cardholder via SMS/App.",
                "Route case to Tier-2 Fraud Investigation Queue with top risk drivers attached.",
            ],
            "drivers": top_drivers,
        }
    elif fraud_prob >= threshold or fraud_prob >= 0.30:
        return {
            "level": "MODERATE",
            "action": "TRIGGER STEP-UP 2FA / OTP VERIFICATION",
            "steps": [
                "Hold settlement and challenge user with biometric or 6-digit OTP verification.",
                "Verify device fingerprint and IP geolocation consistency before clearing.",
                "Flag account for 24-hour velocity monitoring if OTP succeeds.",
            ],
            "drivers": top_drivers,
        }
    else:
        return {
            "level": "LOW",
            "action": "AUTO-APPROVE TRANSACTION",
            "steps": [
                "Approve payment immediately with zero customer friction.",
                "Log behavioural telemetry into baseline cardholder profile.",
            ],
            "drivers": top_drivers,
        }


def mask_pii_columns(df_in: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Cyber Security PII Protection: SHA-256 hashes sensitive identifier columns."""
    df_secure = df_in.copy()
    masked_cols = []
    sensitive_keywords = ("id", "card", "account", "email", "phone", "name")
    for col in df_secure.columns:
        if any(k in col.lower() for k in sensitive_keywords) and "fraud" not in col.lower():
            df_secure[col] = df_secure[col].astype(str).apply(
                lambda v: "sha256:" + hashlib.sha256(v.encode("utf-8")).hexdigest()[:12]
            )
            masked_cols.append(col)
    return df_secure, masked_cols


# Load dataset and saved artifacts
df = load_data()
schema, eval_results = load_metadata()
preprocessor, model = load_artifacts()

target_col = "is_fraud" if "is_fraud" in df.columns else [
    c for c in df.columns if "fraud" in c.lower()
][0]
amount_candidates = [c for c in df.columns if "amount" in c.lower() or "amt" in c.lower()]
amount_col = amount_candidates[0] if amount_candidates else schema["numeric_cols"][0]

# Sidebar Account Status & Threshold Controls
st.sidebar.title("🛡️ Fraud Shield 2026")
if is_logged_in():
    st.sidebar.success(f"👤 **{st.user.name}**\n\n`{st.user.email}`")
    if st.sidebar.button("🚪 Logout", use_container_width=True):
        st.logout()
else:
    st.sidebar.info("🌐 **Guest Mode Active**\n\nSign in with Google to save & view your search/scan history.")
    if is_auth_configured():
        if st.sidebar.button("🔐 Sign in with Google", type="primary", use_container_width=True):
            st.login("google")

st.sidebar.markdown("---")
st.sidebar.subheader("Decision Threshold Control")
default_thresh = float(eval_results["optimal_threshold"])
threshold = st.sidebar.slider(
    "Fraud Probability Cutoff",
    min_value=0.05,
    max_value=0.95,
    value=default_thresh,
    step=0.01,
)
st.sidebar.caption(
    f"Active Model: **{eval_results['best_model_name']}** | Optimal Cutoff: **{default_thresh:.2f}**"
)

# Header
st.title("💳 Credit Card Fraud Detection & AI Risk Advisor")
st.markdown(
    "Open-access ML fraud analytics & AI action recommender — sign in with Google to track your scan history."
)

tab1, tab2, tab3, tab4 = st.tabs(
    [
        "📊 1. Data & Fraud Insights",
        "🤖 2. Model Evaluation",
        "🚨 3. Live Simulator & AI Recommender",
        "🔐 4. My Search & Scan History",
    ]
)

# ==============================================================================
# TAB 1: OVERVIEW & EDA INSIGHTS (OPEN ACCESS)
# ==============================================================================
with tab1:
    total_txns = len(df)
    fraud_txns = int(df[target_col].sum())
    fraud_rate = (fraud_txns / total_txns) * 100
    fraud_amount = float(df.loc[df[target_col] == 1, amount_col].sum())

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total Transactions", f"{total_txns:,}")
    k2.metric("Detected Fraud Cases", f"{fraud_txns:,}", delta=f"{fraud_rate:.2f}% rate", delta_color="inverse")
    k3.metric("Legitimate Transactions", f"{total_txns - fraud_txns:,}")
    k4.metric("Total Fraud Volume", f"{fraud_amount:,.2f}")

    st.markdown("---")
    col_left, col_right = st.columns(2)

    with col_left:
        counts = df[target_col].value_counts().reset_index()
        counts.columns = ["Class", "Count"]
        counts["Label"] = counts["Class"].map({0: "Legitimate (0)", 1: "Fraudulent (1)"})
        fig_donut = px.pie(
            counts,
            names="Label",
            values="Count",
            hole=0.52,
            color="Label",
            color_discrete_map={"Legitimate (0)": "#2E86AB", "Fraudulent (1)": "#E63946"},
            title="Class Imbalance Split (98.3% vs 1.7%)",
        )
        fig_donut.update_traces(textinfo="percent+label")
        fig_donut.update_layout(height=400, margin=dict(t=50, b=20, l=20, r=20))
        st.plotly_chart(fig_donut, use_container_width=True)

    with col_right:
        plot_df = df.copy()
        plot_df["Status"] = plot_df[target_col].map({0: "Legitimate", 1: "Fraud"})
        fig_box = px.box(
            plot_df,
            x="Status",
            y=amount_col,
            color="Status",
            color_discrete_map={"Legitimate": "#2E86AB", "Fraud": "#E63946"},
            title=f"Transaction Amount ({amount_col}): Legitimate vs. Fraud",
        )
        fig_box.update_layout(showlegend=False, height=400, template="plotly_white")
        st.plotly_chart(fig_box, use_container_width=True)

    if schema["categorical_cols"]:
        st.subheader("Category Risk Explorer (Fraud Rate %)")
        selected_cat = st.selectbox(
            "Select a behavioural or categorical feature to inspect:",
            options=schema["categorical_cols"],
            format_func=lambda c: c.replace("_", " ").title(),
        )
        risk_df = (
            df.groupby(selected_cat, observed=False)[target_col]
            .agg(Total="count", Fraud_Cases="sum", Fraud_Rate=lambda s: s.mean() * 100)
            .reset_index()
            .sort_values("Fraud_Rate", ascending=False)
        )
        fig_cat = px.bar(
            risk_df,
            x=selected_cat,
            y="Fraud_Rate",
            text=risk_df["Fraud_Rate"].map(lambda v: f"{v:.2f}%"),
            color="Fraud_Rate",
            color_continuous_scale="Reds",
            hover_data=["Total", "Fraud_Cases"],
            title=f"Fraud Rate (%) by {selected_cat.replace('_', ' ').title()}",
        )
        fig_cat.add_hline(
            y=fraud_rate,
            line_dash="dash",
            line_color="#1D3557",
            annotation_text=f"Dataset Baseline ({fraud_rate:.2f}%)",
        )
        fig_cat.update_traces(textposition="outside")
        fig_cat.update_layout(coloraxis_showscale=False, height=420, template="plotly_white")
        st.plotly_chart(fig_cat, use_container_width=True)

# ==============================================================================
# TAB 2: MODEL EVALUATION & EXPLAINABILITY (OPEN ACCESS)
# ==============================================================================
with tab2:
    tuned = eval_results["tuned_metrics"]
    st.success(
        f"**Champion Model:** {eval_results['best_model_name']}  |  "
        f"**Tuned Threshold:** {eval_results['optimal_threshold']:.4f}"
    )

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("PR-AUC (Primary)", f"{tuned['pr_auc']:.4f}")
    m2.metric("ROC-AUC", f"{tuned['roc_auc']:.4f}")
    m3.metric("Precision", f"{tuned['precision']:.4f}")
    m4.metric("Recall (Caught)", f"{tuned['recall']:.4f}")
    m5.metric("F1-Score", f"{tuned['f1_score']:.4f}")

    st.markdown("---")
    comp_df = pd.DataFrame(eval_results["comparison_table"])
    c_left, c_right = st.columns([1.1, 1])

    with c_left:
        st.subheader("Model Benchmark Comparison (Test Set)")
        show_cols = ["model", "pr_auc", "roc_auc", "precision", "recall", "f1_score", "tp", "fp", "fn"]
        st.dataframe(comp_df[show_cols], use_container_width=True, hide_index=True)

        melted = comp_df.melt(
            id_vars="model",
            value_vars=["pr_auc", "precision", "recall", "f1_score"],
            var_name="Metric",
            value_name="Score",
        )
        fig_comp = px.bar(
            melted,
            x="model",
            y="Score",
            color="Metric",
            barmode="group",
            title="Metric Comparison Across Trained Algorithms",
        )
        fig_comp.update_layout(height=380, template="plotly_white", xaxis_title="")
        st.plotly_chart(fig_comp, use_container_width=True)

    with c_right:
        st.subheader("Confusion Matrix (At Tuned Threshold)")
        cm_matrix = np.array([[tuned["tn"], tuned["fp"]], [tuned["fn"], tuned["tp"]]])
        cm_labels = [
            [f"True Negative<br>{tuned['tn']:,}", f"False Positive<br>{tuned['fp']:,}"],
            [f"False Negative (Missed)<br>{tuned['fn']:,}", f"True Positive (Caught)<br>{tuned['tp']:,}"],
        ]
        fig_cm = go.Figure(
            data=go.Heatmap(
                z=cm_matrix,
                x=["Predicted: Legitimate", "Predicted: Fraud"],
                y=["Actual: Legitimate", "Actual: Fraud"],
                text=cm_labels,
                texttemplate="%{text}",
                colorscale="Blues",
                showscale=False,
            )
        )
        fig_cm.update_layout(height=320, margin=dict(t=30, b=20, l=20, r=20))
        st.plotly_chart(fig_cm, use_container_width=True)

        pr_data = eval_results["pr_curve"]
        fig_pr = px.area(
            x=pr_data["recall"],
            y=pr_data["precision"],
            labels={"x": "Recall", "y": "Precision"},
            title=f"Precision-Recall Curve (PR-AUC = {tuned['pr_auc']:.4f})",
        )
        fig_pr.update_traces(line_color="#E63946")
        fig_pr.update_layout(height=300, template="plotly_white")
        st.plotly_chart(fig_pr, use_container_width=True)

    st.subheader("Top 15 Predictors Driving Fraud Decisions")
    fi_df = pd.DataFrame(eval_results["feature_importances"]).sort_values("importance", ascending=True)
    fig_fi = px.bar(
        fi_df,
        x="importance",
        y="feature",
        orientation="h",
        color="importance",
        color_continuous_scale="Tealgrn",
        title="Feature Importance Ranking",
    )
    fig_fi.update_layout(coloraxis_showscale=False, height=460, template="plotly_white", yaxis_title="")
    st.plotly_chart(fig_fi, use_container_width=True)

# ==============================================================================
# TAB 3: LIVE FRAUD SIMULATOR & AI RECOMMENDER (OPEN ACCESS)
# ==============================================================================
with tab3:
    st.subheader("Real-Time Transaction Scorer & AI Action Recommender")
    preset_choice = st.radio(
        "Quick-Fill Preset:",
        options=["Median Baseline", "Sample Genuine Transaction", "Sample Fraudulent Transaction"],
        horizontal=True,
    )

    if preset_choice == "Sample Genuine Transaction":
        preset_row = df[df[target_col] == 0].iloc[0].to_dict()
    elif preset_choice == "Sample Fraudulent Transaction":
        preset_row = df[df[target_col] == 1].iloc[0].to_dict()
    else:
        preset_row = {}

    with st.form("live_prediction_form"):
        input_values = {}
        all_features = schema["categorical_cols"] + schema["numeric_cols"]
        cols = st.columns(3)

        for idx, col_name in enumerate(all_features):
            with cols[idx % 3]:
                label = col_name.replace("_", " ").title()
                if col_name in schema["categorical_cols"]:
                    options = schema["categorical_options"][col_name]
                    default_val = preset_row.get(col_name, options[0])
                    default_idx = options.index(default_val) if default_val in options else 0
                    input_values[col_name] = st.selectbox(label, options=options, index=default_idx)
                elif df[col_name].dtype == "bool":
                    default_bool = bool(preset_row.get(col_name, False))
                    input_values[col_name] = st.selectbox(
                        label, options=[False, True], index=1 if default_bool else 0
                    )
                else:
                    stats = schema["numeric_stats"][col_name]
                    default_num = float(preset_row.get(col_name, stats["median"]))
                    input_values[col_name] = st.number_input(
                        label,
                        value=default_num,
                        step=1.0 if float(default_num).is_integer() else 0.1,
                    )

        submitted = st.form_submit_button("🔍 Analyze & Generate AI Recommendation", type="primary", use_container_width=True)

    if submitted:
        input_df = pd.DataFrame([input_values])
        for col_name in schema["numeric_cols"]:
            if df[col_name].dtype == "bool":
                input_df[col_name] = input_df[col_name].astype(bool)

        transformed = preprocessor.transform(input_df)
        fraud_prob = float(model.predict_proba(transformed)[0, 1])
        is_flagged = fraud_prob >= threshold
        rec = generate_ai_recommendation(fraud_prob, threshold, input_values, schema, eval_results)

        # Log this search/check to history
        first_cat = schema["categorical_cols"][0] if schema["categorical_cols"] else None
        save_history_entry(
            {
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "scan_type": "Single Transaction",
                "amount": round(float(input_values.get(amount_col, 0.0)), 2),
                "category": str(input_values.get(first_cat, "N/A")) if first_cat else "N/A",
                "fraud_probability": f"{fraud_prob * 100:.2f}%",
                "risk_level": rec["level"],
                "recommended_action": rec["action"],
            }
        )

        res_left, res_right = st.columns([1.2, 1])
        with res_left:
            if rec["level"] == "CRITICAL":
                st.error(f"### 🚨 {rec['action']}\n**Fraud Probability:** `{fraud_prob * 100:.2f}%`")
            elif rec["level"] == "MODERATE":
                st.warning(f"### ⚠️ {rec['action']}\n**Fraud Probability:** `{fraud_prob * 100:.2f}%`")
            else:
                st.success(f"### ✅ {rec['action']}\n**Fraud Probability:** `{fraud_prob * 100:.2f}%`")

            st.markdown("**Recommended Security Actions:**")
            for step in rec["steps"]:
                st.markdown(f"- {step}")

            st.markdown("**Key Signals Driving This Recommendation:**")
            for drv in rec["drivers"]:
                st.markdown(
                    f"- **{drv['feature']}:** `{drv['value']:.2f}` (Normal median: `{drv['median']:.2f}`)"
                )

            if is_logged_in():
                st.caption("✅ Saved to **Tab 4: My Search & Scan History**.")
            else:
                st.caption("🔒 Sign in with Google (in sidebar or **Tab 4**) to save and view your scan history.")

        with res_right:
            fig_gauge = go.Figure(
                go.Indicator(
                    mode="gauge+number",
                    value=round(fraud_prob * 100, 2),
                    number={"suffix": "%"},
                    title={"text": "Predicted Fraud Risk Score"},
                    gauge={
                        "axis": {"range": [0, 100]},
                        "bar": {"color": "#E63946" if is_flagged else "#2E86AB"},
                        "steps": [
                            {"range": [0, 30], "color": "#E8F4F8"},
                            {"range": [30, threshold * 100], "color": "#FFF4E5"},
                            {"range": [threshold * 100, 100], "color": "#FDECEA"},
                        ],
                        "threshold": {
                            "line": {"color": "#1D3557", "width": 4},
                            "thickness": 0.75,
                            "value": threshold * 100,
                        },
                    },
                )
            )
            fig_gauge.update_layout(height=280, margin=dict(t=40, b=10, l=20, r=20))
            st.plotly_chart(fig_gauge, use_container_width=True)

    st.markdown("---")
    st.subheader("Secure Batch CSV Scoring (With SHA-256 PII Anonymisation)")
    uploaded_file = st.file_uploader(
        "Upload a CSV file with transaction rows to score in bulk:", type=["csv"]
    )
    if uploaded_file is not None:
        batch_df = pd.read_csv(uploaded_file)
        required_cols = schema["numeric_cols"] + schema["categorical_cols"]
        missing = [c for c in required_cols if c not in batch_df.columns]
        if missing:
            st.error(f"Uploaded CSV is missing required columns: {missing}")
        else:
            X_batch = preprocessor.transform(batch_df[required_cols])
            probs = model.predict_proba(X_batch)[:, 1]

            scored_df, masked_cols = mask_pii_columns(batch_df)
            scored_df["fraud_probability"] = np.round(probs, 4)
            scored_df["recommended_action"] = np.where(
                probs >= max(0.75, threshold + 0.20),
                "BLOCK & ESCALATE",
                np.where(probs >= threshold, "STEP-UP 2FA / OTP", "AUTO-APPROVE"),
            )

            flagged_count = int((probs >= threshold).sum())
            save_history_entry(
                {
                    "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "scan_type": f"Batch CSV ({uploaded_file.name})",
                    "amount": round(float(batch_df[amount_col].sum()), 2) if amount_col in batch_df else 0.0,
                    "category": f"{len(batch_df)} rows",
                    "fraud_probability": f"{flagged_count} flagged",
                    "risk_level": "BATCH",
                    "recommended_action": f"Flagged {flagged_count}/{len(batch_df)} rows",
                }
            )

            if masked_cols:
                st.caption(f"🔒 Cyber Security Privacy Filter: SHA-256 hashed columns `{masked_cols}`.")

            st.info(f"Scored **{len(scored_df):,}** rows — Flagged **{flagged_count:,}** transactions for intervention.")
            st.dataframe(scored_df.head(20), use_container_width=True)

            csv_bytes = scored_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                "⬇️ Download Anonymised & Scored Results (CSV)",
                data=csv_bytes,
                file_name="fraud_recommendations.csv",
                mime="text/csv",
            )

# ==============================================================================
# TAB 4: LOGIN-PROTECTED USER SEARCH & USAGE HISTORY
# ==============================================================================
with tab4:
    st.subheader("🔐 Personal Search & Transaction Scan History")

    if not is_logged_in():
        st.warning(
            "**Authentication Required:** Public dashboard insights and live simulation are open to everyone, "
            "but viewing your saved transaction searches and audit logs requires signing in with Google."
        )
        if is_auth_configured():
            if st.button("🔐 Sign in with Google to View Your History", type="primary"):
                st.login("google")
        else:
            st.info(
                "Google OAuth credentials are not configured in `.streamlit/secrets.toml` yet. "
                "Add your `[auth]` keys to enable Gmail login."
            )
    else:
        user_email = getattr(st.user, "email", "unknown_user")
        user_name = getattr(st.user, "name", "Analyst")
        st.success(f"Authenticated as **{user_name}** (`{user_email}`)")

        all_history = load_history()
        records = all_history.get(user_email, [])

        if not records:
            st.info(
                "No searches recorded under your account yet. Go to **Tab 3 (Live Simulator)**, "
                "analyze a transaction or upload a CSV, and your activity will appear here automatically."
            )
        else:
            hist_df = pd.DataFrame(records)
            h1, h2, h3 = st.columns(3)
            h1.metric("Total Searches / Scans", len(hist_df))
            h2.metric(
                "Critical / Moderate Alerts",
                int(hist_df["risk_level"].isin(["CRITICAL", "MODERATE"]).sum()),
            )
            h3.metric("Last Activity", hist_df.iloc[0]["timestamp"])

            st.dataframe(hist_df, use_container_width=True, hide_index=True)

            c_export, c_clear = st.columns([1, 1])
            with c_export:
                st.download_button(
                    "⬇️ Export My Audit History (CSV)",
                    data=hist_df.to_csv(index=False).encode("utf-8"),
                    file_name="my_fraud_scan_history.csv",
                    mime="text/csv",
                    use_container_width=True,
                )
            with c_clear:
                if st.button("🗑️ Clear My History", use_container_width=True):
                    all_history[user_email] = []
                    with open(HISTORY_PATH, "w", encoding="utf-8") as f:
                        json.dump(all_history, f, indent=2)
                    st.rerun()