# ============================================================
# INSIGHTAI - MAIN STREAMLIT APPLICATION
# ============================================================

import streamlit as st
import pandas as pd
import json
from pathlib import Path


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="InsightAI",
    page_icon="📊",
    layout="wide"
)


# ============================================================
# PROJECT PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

OUTPUTS_DIR = BASE_DIR / "outputs"
MODELS_DIR = BASE_DIR / "models"


# ============================================================
# HEADER
# ============================================================

st.title("📊 InsightAI")

st.subheader(
    "AI-Powered Business Analytics & Decision Intelligence Platform"
)

st.markdown(
    """
    **InsightAI** transforms transactional business data into
    automated data-quality intelligence, customer insights,
    product intelligence, machine-learning predictions,
    anomaly detection, and executive decision support.
    """
)

st.divider()


# ============================================================
# LOAD SAVED ANALYTICS
# ============================================================

@st.cache_data
def load_results():

    executive = pd.read_csv(
        OUTPUTS_DIR
        / "reports"
        / "executive_decisions.csv"
    )

    forecast = pd.read_csv(
        OUTPUTS_DIR
        / "reports"
        / "forecast_governance.csv"
    )

    customer_ranking = pd.read_csv(
        OUTPUTS_DIR
        / "data"
        / "customer_value_ranking.csv"
    )

    customer_predictions = pd.read_csv(
        OUTPUTS_DIR
        / "data"
        / "customer_value_predictions.csv"
    )

    predictive_segments = pd.read_csv(
        OUTPUTS_DIR
        / "data"
        / "predictive_segment_summary.csv"
    )

    anomaly_results = pd.read_csv(
        OUTPUTS_DIR
        / "data"
        / "product_anomaly_results.csv"
    )

    anomaly_diagnostics = pd.read_csv(
        OUTPUTS_DIR
        / "data"
        / "product_anomaly_diagnostics.csv"
    )

    with open(
        MODELS_DIR / "model_metadata.json",
        "r",
        encoding="utf-8"
    ) as f:

        metadata = json.load(f)

    return (
        executive,
        forecast,
        customer_ranking,
        customer_predictions,
        predictive_segments,
        anomaly_results,
        anomaly_diagnostics,
        metadata
    )


# ============================================================
# SAFE LOAD
# ============================================================

try:

    (
        executive_decisions,
        forecast_governance,
        customer_ranking,
        customer_predictions,
        predictive_segments,
        anomaly_results,
        anomaly_diagnostics,
        metadata
    ) = load_results()

except Exception as e:

    st.error(
        "InsightAI could not load the saved analytics artifacts."
    )

    st.exception(e)

    st.stop()


# ============================================================
# SYSTEM STATUS
# ============================================================

st.success(
    "InsightAI analytics artifacts loaded successfully."
)


# ============================================================
# MAIN KPIs
# ============================================================

purchase_auc = float(
    metadata["purchase_model"]["roc_auc"]
)

revenue_r2 = float(
    metadata["revenue_model"]["r2"]
)

forecast_readiness = (
    metadata["forecasting"]["readiness"]
)

anomaly_count = int(
    (
        anomaly_results["AnomalyStatus"]
        == "Anomaly"
    ).sum()
)


# Expected Future Value

if "ExpectedFutureValue" in customer_ranking.columns:

    total_expected_value = (
        customer_ranking[
            "ExpectedFutureValue"
        ].sum()
    )

else:

    total_expected_value = 0


# ============================================================
# KPI CARDS
# ============================================================

st.header("Executive Performance Overview")

col1, col2, col3, col4, col5 = st.columns(5)


with col1:

    st.metric(
        "Purchase ROC-AUC",
        f"{purchase_auc:.3f}"
    )


with col2:

    st.metric(
        "Revenue Model R²",
        f"{revenue_r2:.3f}"
    )


with col3:

    st.metric(
        "Product Anomalies",
        f"{anomaly_count:,}"
    )


with col4:

    st.metric(
        "Forecast Readiness",
        forecast_readiness
    )


with col5:

    st.metric(
        "Expected Future Value",
        f"{total_expected_value:,.0f}"
    )


st.divider()


# ============================================================
# EXECUTIVE DECISION ENGINE
# ============================================================

st.header("🎯 Executive Decision Intelligence")

st.markdown(
    """
    InsightAI consolidates predictive analytics,
    anomaly detection, customer intelligence and
    model governance into business-ready recommendations.
    """
)

st.dataframe(
    executive_decisions,
    use_container_width=True,
    hide_index=True
)


st.divider()


# ============================================================
# CUSTOMER VALUE INTELLIGENCE
# ============================================================

st.header("👥 Predictive Customer Value")

customer_col1, customer_col2 = st.columns(
    [1, 1]
)


with customer_col1:

    st.subheader(
        "Predictive Value Segments"
    )

    st.dataframe(
        predictive_segments,
        use_container_width=True,
        hide_index=True
    )


with customer_col2:

    st.subheader(
        "Top Future-Value Customers"
    )

    customer_display_columns = [
        column
        for column in [
            "Customer ID",
            "PurchaseProbability",
            "ConditionalRevenuePrediction",
            "ExpectedFutureValue",
            "PredictedValueSegment"
        ]
        if column in customer_ranking.columns
    ]

    st.dataframe(
        customer_ranking[
            customer_display_columns
        ].head(10),
        use_container_width=True,
        hide_index=True
    )


st.divider()


# ============================================================
# PRODUCT ANOMALY INTELLIGENCE
# ============================================================

st.header("⚠️ Product Anomaly Intelligence")

product_col1, product_col2 = st.columns(
    [1, 2]
)


with product_col1:

    st.metric(
        "Products Analyzed",
        f"{len(anomaly_results):,}"
    )

    st.metric(
        "Products Flagged",
        f"{anomaly_count:,}"
    )

    anomaly_rate = (
        anomaly_count
        / len(anomaly_results)
        * 100
    )

    st.metric(
        "Detected Anomaly Rate",
        f"{anomaly_rate:.2f}%"
    )


with product_col2:

    st.subheader(
        "Highest-Priority Product Reviews"
    )

    anomaly_display_columns = [
        column
        for column in [
            "StockCode",
            "Description",
            "Revenue",
            "Quantity",
            "Transactions",
            "CancellationValue",
            "CancellationValueRate_%",
            "AnomalyScore"
        ]
        if column in anomaly_diagnostics.columns
    ]

    if "AnomalyScore" in anomaly_diagnostics.columns:

        anomaly_view = (
            anomaly_diagnostics
            .sort_values(
                "AnomalyScore"
            )
            .head(10)
        )

    else:

        anomaly_view = (
            anomaly_diagnostics
            .head(10)
        )

    st.dataframe(
        anomaly_view[
            anomaly_display_columns
        ],
        use_container_width=True,
        hide_index=True
    )


st.divider()


# ============================================================
# MODEL GOVERNANCE
# ============================================================

st.header("🧠 Machine Learning Governance")

gov1, gov2 = st.columns(2)


with gov1:

    st.subheader(
        "Customer Value Models"
    )

    st.write(
        "**Purchase Propensity Model:** "
        f"{metadata['purchase_model']['type']}"
    )

    st.write(
        "**ROC-AUC:** "
        f"{purchase_auc:.4f}"
    )

    st.write(
        "**Predictive Quality:** "
        f"{metadata['purchase_model']['quality']}"
    )

    st.write("---")

    st.write(
        "**Conditional Revenue Model:** "
        f"{metadata['revenue_model']['type']}"
    )

    st.write(
        "**R²:** "
        f"{revenue_r2:.4f}"
    )

    st.write(
        "**MAE Improvement:** "
        f"{metadata['revenue_model']['mae_improvement_pct']:.2f}%"
    )

    st.write(
        "**Predictive Quality:** "
        f"{metadata['revenue_model']['quality']}"
    )


with gov2:

    st.subheader(
        "Forecasting Governance"
    )

    st.dataframe(
        forecast_governance,
        use_container_width=True,
        hide_index=True
    )

    st.warning(
        "InsightAI prevents production forecasting "
        "when temporal history is insufficient."
    )


st.divider()


# ============================================================
# PLATFORM CAPABILITIES
# ============================================================

st.header("InsightAI Capabilities")

cap1, cap2, cap3 = st.columns(3)


with cap1:

    st.markdown(
        """
        ### Data Intelligence

        - Automated validation
        - Data-quality scoring
        - Missing-value detection
        - Duplicate detection
        - Semantic column intelligence
        - Outlier diagnostics
        """
    )


with cap2:

    st.markdown(
        """
        ### Business Intelligence

        - Revenue analytics
        - Transaction intelligence
        - Cancellation analysis
        - Customer intelligence
        - Product intelligence
        - Executive KPI generation
        """
    )


with cap3:

    st.markdown(
        """
        ### Machine Learning

        - Customer clustering
        - Product anomaly detection
        - Purchase propensity
        - Conditional revenue prediction
        - Expected customer value
        - ML risk & forecast governance
        """
    )


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    "InsightAI — Automated Analytics, "
    "Machine Learning & Decision Intelligence"
)