import os
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Fraud Detection Intelligence",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

ROOT = os.path.dirname(os.path.abspath(__file__))

DATA = os.path.join(ROOT, "data")
REPORTS = os.path.join(ROOT, "reports")


# ============================================================
# CUSTOM STYLING
# ============================================================

st.markdown("""
<style>
    .main {
        background-color: #0e1117;
    }

    [data-testid="stMetric"] {
        background-color: #171d29;
        border: 1px solid #293449;
        padding: 18px;
        border-radius: 12px;
    }

    [data-testid="stMetricLabel"] {
        color: #aab6c5;
    }

    [data-testid="stMetricValue"] {
        color: #ffffff;
    }

    .block-container {
        padding-top: 2rem;
    }

    h1, h2, h3 {
        color: #f1f5f9;
    }

    .subtitle {
        color: #94a3b8;
        font-size: 15px;
    }

    .status-card {
        background: #171d29;
        padding: 18px;
        border-radius: 12px;
        border: 1px solid #293449;
    }
</style>
""", unsafe_allow_html=True)


# ============================================================
# DATA LOADING
# ============================================================

@st.cache_data
def load_data():

    flagged_path = os.path.join(DATA, "flagged_transactions.csv")
    metrics_path = os.path.join(REPORTS, "metrics.csv")
    explanations_path = os.path.join(REPORTS, "explanations.csv")
    scored_path = os.path.join(DATA, "test_scored_transactions.csv")

    flagged = pd.read_csv(flagged_path)
    metrics = pd.read_csv(metrics_path)
    explanations = pd.read_csv(explanations_path)

    scored = (
        pd.read_csv(scored_path)
        if os.path.exists(scored_path)
        else pd.DataFrame()
    )

    return flagged, metrics, explanations, scored


try:
    flagged, metrics, explanations, scored = load_data()

except Exception as e:
    st.error(f"Could not load project data: {e}")
    st.info(
        "Check that flagged_transactions.csv, metrics.csv "
        "and explanations.csv exist in their respective folders."
    )
    st.stop()


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def get_metric(model_name, column):

    row = metrics[metrics["model"] == model_name]

    if row.empty:
        return 0

    return float(row.iloc[0][column])


def format_percentage(value):
    return f"{value * 100:.2f}%"


def clean_numeric(series):
    return pd.to_numeric(series, errors="coerce")


def risk_category(score):

    if score >= 0.90:
        return "Critical"
    elif score >= 0.70:
        return "High"
    elif score >= 0.40:
        return "Medium"
    else:
        return "Low"


# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.title("🛡️ Fraud Intelligence")

st.sidebar.markdown(
    "<p class='subtitle'>Financial Transaction Monitoring</p>",
    unsafe_allow_html=True
)

st.sidebar.divider()

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Overview",
        "Model Performance",
        "Fraud Analytics",
        "Transaction Explorer",
        "AI Explanations"
    ]
)

st.sidebar.divider()

st.sidebar.caption("PROJECT INFORMATION")
st.sidebar.write("Machine Learning: XGBoost")
st.sidebar.write("Explainability: SHAP")
st.sidebar.write("Database: MySQL")
st.sidebar.write("Interface: Streamlit")

st.sidebar.divider()

if st.sidebar.button("🔄 Refresh Data"):
    st.cache_data.clear()
    st.rerun()


# ============================================================
# MODEL REFERENCES
# ============================================================

full_precision = get_metric("XGBoost (full)", "precision")
full_recall = get_metric("XGBoost (full)", "recall")
full_pr_auc = get_metric("XGBoost (full)", "pr_auc")

realtime_precision = get_metric("XGBoost (realtime)", "precision")
realtime_recall = get_metric("XGBoost (realtime)", "recall")
realtime_pr_auc = get_metric("XGBoost (realtime)", "pr_auc")


# ============================================================
# PAGE 1: OVERVIEW
# ============================================================

if page == "Overview":

    st.title("🛡️ Fraud Detection Intelligence")

    st.markdown(
        "<p class='subtitle'>Machine Learning + Explainable AI "
        "Financial Monitoring System</p>",
        unsafe_allow_html=True
    )

    st.divider()

    # Main KPIs

    total_flagged = len(flagged)

    total_test = (
        len(scored)
        if not scored.empty
        else None
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Flagged Transactions",
        f"{total_flagged:,}"
    )

    c2.metric(
        "Full Model Precision",
        format_percentage(full_precision)
    )

    c3.metric(
        "Full Model Recall",
        format_percentage(full_recall)
    )

    c4.metric(
        "Full Model PR-AUC",
        f"{full_pr_auc:.4f}"
    )

    st.divider()

    # Dataset overview

    st.subheader("Dataset Overview")

    d1, d2, d3 = st.columns(3)

    d1.metric(
        "Test Transactions",
        f"{total_test:,}" if total_test is not None else "N/A"
    )

    d2.metric(
        "Flagged by Model",
        f"{total_flagged:,}"
    )

    d3.metric(
        "Explanations Generated",
        f"{len(explanations):,}"
    )

    st.divider()

    # Model status

    st.subheader("Model Deployment Comparison")

    comparison = pd.DataFrame({
        "Metric": ["Precision", "Recall", "PR-AUC"],
        "Full XGBoost": [
            full_precision,
            full_recall,
            full_pr_auc
        ],
        "Realtime XGBoost": [
            realtime_precision,
            realtime_recall,
            realtime_pr_auc
        ]
    })

    comparison = comparison.melt(
        id_vars="Metric",
        var_name="Model",
        value_name="Score"
    )

    fig = px.bar(
        comparison,
        x="Metric",
        y="Score",
        color="Model",
        barmode="group",
        title="Full vs Realtime XGBoost"
    )

    fig.update_layout(
        template="plotly_dark",
        height=350,
        yaxis_range=[0, 1.05]
    )

    st.plotly_chart(fig, use_container_width=True, key="overview_risk_chart")

    st.divider()

    # Recent transactions

    st.subheader("Recent Flagged Transactions")

    st.dataframe(
        flagged.head(10),
        use_container_width=True,
        hide_index=True
    )

    st.info(
        "The flagged transaction file uses the full XGBoost model. "
        "A model flag indicates suspicious activity, not confirmed fraud. "
        "The full model includes post-transaction information and "
        "should not be treated as a realtime deployment model."
    )


# ============================================================
# PAGE 2: MODEL PERFORMANCE
# ============================================================

elif page == "Model Performance":

    st.title("📊 Model Performance")

    st.caption(
        "Comparative evaluation of supervised and unsupervised models."
    )

    st.divider()

    # Complete metrics table

    st.subheader("Model Evaluation Results")

    display_metrics = metrics.copy()

    st.dataframe(
        display_metrics.style.format({
            "pr_auc": "{:.4f}",
            "roc_auc": "{:.4f}",
            "precision": "{:.4f}",
            "recall": "{:.4f}",
            "threshold": "{:.4f}"
        }),
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    # Performance comparison

    st.subheader("Model Comparison")

    metric_choice = st.selectbox(
        "Select evaluation metric",
        ["pr_auc", "roc_auc", "precision", "recall"]
    )

    fig = px.bar(
        metrics,
        x="model",
        y=metric_choice,
        color="model",
        title=f"Model Comparison: {metric_choice.upper()}",
        text_auto=".4f"
    )

    fig.update_layout(
        template="plotly_dark",
        showlegend=False,
        xaxis_title="Model",
        yaxis_title=metric_choice.upper(),
        height=450
    )

    st.plotly_chart(fig, use_container_width=True, key="model_pr_curve")

    st.divider()

    # Precision recall curve

    st.subheader("Precision-Recall Curve")

    pr_path = os.path.join(REPORTS, "pr_curves.png")

    if os.path.exists(pr_path):
        st.image(pr_path, use_container_width=True)
    else:
        st.warning("Precision-recall curve not found.")

    st.divider()

    # SHAP

    st.subheader("Global SHAP Feature Importance")

    shap_path = os.path.join(REPORTS, "shap_summary.png")

    if os.path.exists(shap_path):
        st.image(shap_path, use_container_width=True)
    else:
        st.warning("SHAP summary not found.")


# ============================================================
# PAGE 3: FRAUD ANALYTICS
# ============================================================

elif page == "Fraud Analytics":

    st.title("📈 Fraud Analytics")
    st.caption("Explore transaction patterns and model risk scores.")
    st.divider()

    # Transaction amount distribution
    if "amount" in flagged.columns:
        st.subheader("Transaction Amount Distribution")
        amounts = clean_numeric(flagged["amount"]).dropna()

        if not amounts.empty:
            fig = px.histogram(
                x=amounts,
                nbins=30,
                title="Distribution of Flagged Transaction Amounts",
                labels={"x": "Transaction Amount", "y": "Count"}
            )
            fig.update_layout(template="plotly_dark", height=400)
            st.plotly_chart(fig, use_container_width=True, key="fraud_amount_histogram")
            st.write("Amount Statistics")
            st.dataframe(
                amounts.describe().to_frame("Amount"),
                use_container_width=True
            )
        else:
            st.warning("No valid transaction amounts found.")

    st.divider()

    # Risk score distribution and diagnostics
    if "score" in flagged.columns:
        st.subheader("Fraud Risk Score Distribution")
        scores = clean_numeric(flagged["score"]).dropna()

        if not scores.empty:
            st.write("### Risk Score Diagnostics")
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Transactions", f"{len(scores):,}")
            c2.metric("Unique Scores", f"{scores.nunique():,}")
            c3.metric("Minimum Score", f"{scores.min():.6f}")
            c4.metric("Maximum Score", f"{scores.max():.6f}")

            st.write("Score Statistics")
            st.dataframe(
                scores.describe().to_frame("Value"),
                use_container_width=True
            )

            fig = px.histogram(
                x=scores,
                nbins=30,
                title="Distribution of Model Risk Scores",
                labels={"x": "Fraud Probability", "y": "Transactions"}
            )
            fig.update_layout(template="plotly_dark", height=400)
            st.plotly_chart(fig, use_container_width=True, key="fraud_type_chart")

            st.subheader("Risk Classification")
            risk_data = pd.DataFrame({
                "Risk": scores.apply(risk_category)
            })
            risk_counts = (
                risk_data["Risk"]
                .value_counts()
                .reindex(
                    ["Critical", "High", "Medium", "Low"],
                    fill_value=0
                )
                .rename_axis("Risk Category")
                .reset_index(name="Transactions")
            )

            st.dataframe(
                risk_counts,
                use_container_width=True,
                hide_index=True
            )

            nonzero_risks = risk_counts[
                risk_counts["Transactions"] > 0
            ]
            if not nonzero_risks.empty:
                fig = px.pie(
                    nonzero_risks,
                    names="Risk Category",
                    values="Transactions",
                    hole=0.5,
                    title="Flagged Transaction Risk Distribution"
                )
                fig.update_layout(template="plotly_dark", height=400)
                st.plotly_chart(fig, use_container_width=True, key="transaction_amount_chart")
        else:
            st.warning("No valid risk scores found.")
    else:
        st.warning("The flagged transactions file has no 'score' column.")

    st.divider()

    # Transaction type distribution
    if "is_transfer" in flagged.columns:
        st.subheader("Transaction Type Distribution")
        transfer = pd.to_numeric(
            flagged["is_transfer"], errors="coerce"
        ).map({0: "Other", 1: "Transfer"}).fillna("Unknown")

        counts = transfer.value_counts().reset_index()
        counts.columns = ["Transaction Type", "Count"]

        fig = px.bar(
            counts,
            x="Transaction Type",
            y="Count",
            color="Transaction Type",
            title="Flagged Transactions by Type"
        )
        fig.update_layout(template="plotly_dark", height=400)
        st.plotly_chart(fig, use_container_width=True, key="fraud_risk_score_chart")

    st.caption(
        "Analytics describe transactions flagged by the model, "
        "not necessarily confirmed fraudulent transactions."
    )


# ============================================================
# PAGE 4: TRANSACTION EXPLORER
# ============================================================

    if "score" in flagged.columns:

        st.subheader("Fraud Risk Score Distribution")

        scores = clean_numeric(flagged["score"]).dropna()

        if not scores.empty:

            # Diagnose the underlying scores
            st.write("### Risk Score Diagnostics")

            c1, c2, c3, c4 = st.columns(4)

            c1.metric("Transactions", f"{len(scores):,}")
            c2.metric("Unique Scores", f"{scores.nunique():,}")
            c3.metric("Minimum Score", f"{scores.min():.6f}")
            c4.metric("Maximum Score", f"{scores.max():.6f}")

            st.write("Score Statistics")
            st.dataframe(scores.describe().to_frame("Value"))

            # Distribution chart
            fig = px.histogram(
                x=scores,
                nbins=30,
                title="Distribution of Model Risk Scores",
                labels={
                    "x": "Fraud Probability",
                    "y": "Transactions"
                }
            )

            fig.update_layout(
                template="plotly_dark",
                height=400
            )

            st.plotly_chart(fig, use_container_width=True, key="fraud_risk_classification_chart")

            # Risk classification
            st.subheader("Risk Classification")

            risk_data = pd.DataFrame({
                "Risk": scores.apply(risk_category)
            })

            risk_counts = (
                risk_data["Risk"]
                .value_counts()
                .reindex(
                    ["Critical", "High", "Medium", "Low"],
                    fill_value=0
                )
                .rename_axis("Risk Category")
                .reset_index(name="Transactions")
            )

            st.dataframe(
                risk_counts,
                use_container_width=True,
                hide_index=True
            )

            fig = px.pie(
                risk_counts[risk_counts["Transactions"] > 0],
                names="Risk Category",
                values="Transactions",
                hole=0.5,
                title="Flagged Transaction Risk Distribution"
            )

            fig.update_layout(
                template="plotly_dark",
                height=400
            )

            st.plotly_chart(fig, use_container_width=True, key="fraud_transaction_type_chart")



# ============================================================
# PAGE 4: TRANSACTION EXPLORER
# ============================================================

elif page == "Transaction Explorer":

    st.title("🔍 Transaction Explorer")

    st.caption(
        "Search, filter and investigate suspicious transactions."
    )

    st.divider()

    filtered = flagged.copy()

    # Search

    search = st.text_input(
        "Search Transaction ID",
        placeholder="Enter transaction ID..."
    )

    if search:

        id_col = (
            "tx_id" if "tx_id" in filtered.columns
            else "txid" if "txid" in filtered.columns
            else None
        )

        if id_col:
            filtered = filtered[
                filtered[id_col]
                .astype(str)
                .str.contains(search, case=False, na=False)
            ]

    # Score filter

    if "score" in filtered.columns:

        scores = clean_numeric(filtered["score"]).dropna()

        if not scores.empty:

            min_score = st.slider(
                "Minimum Fraud Risk Score",
                min_value=0.0,
                max_value=1.0,
                value=0.0,
                step=0.05
            )

            filtered = filtered[
                clean_numeric(filtered["score"]) >= min_score
            ]

    st.divider()

    st.write(
        f"Showing **{len(filtered):,}** flagged transactions"
    )

    st.dataframe(
        filtered,
        use_container_width=True,
        hide_index=True
    )

    # Individual transaction

    id_col = (
        "tx_id" if "tx_id" in filtered.columns
        else "txid" if "txid" in filtered.columns
        else None
    )

    if not filtered.empty and id_col:

        st.divider()

        st.subheader("Individual Transaction Investigation")

        selected = st.selectbox(
            "Select transaction",
            filtered[id_col].astype(str).tolist()
        )

        transaction = filtered[
            filtered[id_col].astype(str) == selected
        ].iloc[0]

        if "score" in transaction.index:

            score = float(transaction["score"])

            st.metric(
                "Fraud Risk Score",
                format_percentage(score)
            )

            st.write(
                f"Risk Category: **{risk_category(score)}**"
            )

        st.json(transaction.to_dict())

        st.download_button(
            "Download Transaction Details",
            transaction.to_frame().to_csv(),
            file_name=f"transaction_{selected}.csv",
            mime="text/csv"
        )


# ============================================================
# PAGE 5: AI EXPLANATIONS
# ============================================================

elif page == "AI Explanations":

    st.title("🧠 AI-Powered Fraud Explanations")

    st.caption(
        "Understand which transaction features influenced "
        "the fraud detection model."
    )

    st.divider()

    if explanations.empty:

        st.warning("No transaction explanations available.")

    else:

        id_col = (
            "tx_id" if "tx_id" in explanations.columns
            else "txid" if "txid" in explanations.columns
            else None
        )

        if not id_col:

            st.error("Transaction ID column missing.")

        else:

            selected_id = st.selectbox(
                "Select Transaction",
                explanations[id_col].astype(str).tolist()
            )

            explanation = explanations[
                explanations[id_col].astype(str) == selected_id
            ].iloc[0]

            st.subheader(f"Transaction: {selected_id}")

            st.divider()

            # Score

            if "score" in explanation.index:

                score = float(explanation["score"])

                c1, c2 = st.columns(2)

                c1.metric(
                    "Fraud Probability",
                    format_percentage(score)
                )

                c2.metric(
                    "Risk Category",
                    risk_category(score)
                )

            st.divider()

            # Top contributing factors

            st.subheader("Top Contributing Features")

            factor_columns = [
                col for col in explanations.columns
                if "factor" in col.lower()
                or "shap" in col.lower()
            ]

            if factor_columns:

                for column in factor_columns:

                    st.markdown(
                        f"**{column.replace('_', ' ').title()}**"
                    )

                    st.write(str(explanation[column]))

            else:

                st.info(
                    "No dedicated SHAP factor columns found. "
                    "Displaying all available explanation fields."
                )

            st.divider()

            # All available details

            st.subheader("Transaction Explanation Details")

            for column in explanations.columns:

                if column != id_col:

                    st.markdown(
                        f"**{column.replace('_', ' ').title()}**"
                    )

                    st.write(str(explanation[column]))

            st.divider()

            st.info(
                "SHAP explanations describe the model's behaviour. "
                "They do not independently establish that a "
                "transaction is fraudulent."
            )


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    "Fraud Detection Intelligence | "
    "XGBoost + Machine Learning + SHAP + MySQL"
)

