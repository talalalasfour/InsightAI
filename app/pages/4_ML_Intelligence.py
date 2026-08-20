from pathlib import Path
import json

import pandas as pd
import plotly.express as px
import streamlit as st


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="ML Intelligence | InsightAI",
    page_icon="🧠",
    layout="wide"
)


# ============================================================
# PATHS
# ============================================================

APP_DIR = Path(__file__).resolve().parent.parent
PROJECT_ROOT = APP_DIR.parent

DATA_DIR = PROJECT_ROOT / "outputs" / "data"
REPORTS_DIR = PROJECT_ROOT / "outputs" / "reports"
MODELS_DIR = PROJECT_ROOT / "models"


# ============================================================
# LOAD SAVED RESULTS
# ============================================================

@st.cache_data
def load_ml_results():

    customer_predictions = pd.read_csv(
        DATA_DIR / "customer_value_predictions.csv"
    )

    customer_ranking = pd.read_csv(
        DATA_DIR / "customer_value_ranking.csv"
    )

    predictive_segments = pd.read_csv(
        DATA_DIR / "predictive_segment_summary.csv"
    )

    anomaly_results = pd.read_csv(
        DATA_DIR / "product_anomaly_results.csv"
    )

    forecast_governance = pd.read_csv(
        REPORTS_DIR / "forecast_governance.csv"
    )

    with open(
        MODELS_DIR / "model_metadata.json",
        "r",
        encoding="utf-8"
    ) as f:
        metadata = json.load(f)

    return (
        customer_predictions,
        customer_ranking,
        predictive_segments,
        anomaly_results,
        forecast_governance,
        metadata
    )


try:

    (
        customer_predictions,
        customer_ranking,
        predictive_segments,
        anomaly_results,
        forecast_governance,
        metadata
    ) = load_ml_results()

except Exception as e:

    st.error(
        "InsightAI could not load the saved ML artifacts."
    )

    st.exception(e)
    st.stop()


# ============================================================
# HEADER
# ============================================================

st.title("🧠 Machine Learning Intelligence")

st.markdown(
    """
    InsightAI combines unsupervised learning, anomaly detection,
    purchase propensity modeling, conditional revenue prediction,
    predictive customer value, and model governance into a unified
    ML decision-support layer.
    """
)

st.divider()


# ============================================================
# MAIN MODEL KPIs
# ============================================================

purchase_auc = float(
    metadata["purchase_model"]["roc_auc"]
)

purchase_quality = (
    metadata["purchase_model"]["quality"]
)

revenue_r2 = float(
    metadata["revenue_model"]["r2"]
)

revenue_mae_improvement = float(
    metadata["revenue_model"][
        "mae_improvement_pct"
    ]
)

revenue_quality = (
    metadata["revenue_model"]["quality"]
)

forecast_readiness = (
    metadata["forecasting"]["readiness"]
)


anomaly_count = int(
    (
        anomaly_results[
            "AnomalyStatus"
        ] == "Anomaly"
    ).sum()
)


if "ExpectedFutureValue" in customer_predictions.columns:

    total_expected_value = (
        customer_predictions[
            "ExpectedFutureValue"
        ].sum()
    )

else:

    total_expected_value = 0


st.subheader("ML Performance Overview")

c1, c2, c3, c4, c5 = st.columns(5)


with c1:
    st.metric(
        "Purchase ROC-AUC",
        f"{purchase_auc:.4f}"
    )


with c2:
    st.metric(
        "Revenue Model R²",
        f"{revenue_r2:.4f}"
    )


with c3:
    st.metric(
        "MAE Improvement",
        f"{revenue_mae_improvement:.2f}%"
    )


with c4:
    st.metric(
        "Product Anomalies",
        f"{anomaly_count:,}"
    )


with c5:
    st.metric(
        "Forecast Readiness",
        forecast_readiness
    )


st.divider()


# ============================================================
# ML TASK INVENTORY
# ============================================================

st.subheader("📋 ML Task Portfolio")

ml_tasks = pd.DataFrame({
    "ML Task": [
        "Customer Clustering",
        "Product Anomaly Detection",
        "Purchase Propensity",
        "Conditional Revenue Prediction",
        "Expected Future Customer Value",
        "Revenue Forecasting"
    ],
    "Problem Type": [
        "Unsupervised Learning",
        "Unsupervised Anomaly Detection",
        "Classification",
        "Regression",
        "Two-Stage Predictive Modeling",
        "Time-Series Forecasting"
    ],
    "Primary Model": [
        "K-Means",
        "Isolation Forest",
        "Random Forest Classifier",
        "Random Forest Regressor",
        "Classifier × Conditional Regressor",
        "Governance Only"
    ],
    "Status": [
        "Accepted with Moderate Separation",
        "Operational Review Signal",
        f"{purchase_quality}",
        f"{revenue_quality}",
        "Accepted",
        "Do Not Productionize"
    ]
})

st.dataframe(
    ml_tasks,
    use_container_width=True,
    hide_index=True
)


st.divider()


# ============================================================
# CUSTOMER CLUSTERING
# ============================================================

st.subheader("👥 Customer Clustering")

st.markdown(
    """
    K-Means evaluated multiple cluster solutions and selected
    **K = 2** using the highest Silhouette Score.
    """
)


cluster_results = pd.DataFrame({
    "Metric": [
        "Recommended K",
        "Best Silhouette Score",
        "Cluster Separation Quality"
    ],
    "Value": [
        "2",
        "0.3510",
        "Moderate"
    ]
})

st.dataframe(
    cluster_results,
    use_container_width=True,
    hide_index=True
)


cluster_profile = pd.DataFrame({
    "Cluster": [
        "Low-Engagement",
        "High-Value Active"
    ],
    "Customer Share %": [
        52.84,
        47.16
    ],
    "Revenue Share %": [
        9.51,
        90.49
    ],
    "Avg Revenue": [
        353.30,
        3767.32
    ],
    "Avg Transactions": [
        1.90,
        9.44
    ],
    "Avg Recency Days": [
        130,
        40
    ]
})


left, right = st.columns([1, 2])


with left:

    st.dataframe(
        cluster_profile,
        use_container_width=True,
        hide_index=True
    )


with right:

    fig_cluster = px.bar(
        cluster_profile,
        x="Cluster",
        y="Revenue Share %",
        text="Revenue Share %",
        title="Revenue Contribution by ML Customer Segment"
    )

    fig_cluster.update_traces(
        texttemplate="%{text:.2f}%"
    )

    st.plotly_chart(
        fig_cluster,
        use_container_width=True
    )


st.info(
    """
    Cluster separation is moderate, so these ML segments should
    be interpreted as behavioral decision-support categories rather
    than absolute customer classes.
    """
)


st.divider()


# ============================================================
# PURCHASE PROPENSITY MODEL
# ============================================================

st.subheader("🎯 Purchase Propensity Model")

purchase_metrics = pd.DataFrame({
    "Metric": [
        "Baseline ROC-AUC",
        "Random Forest ROC-AUC",
        "Accuracy",
        "Precision",
        "Recall",
        "Predictive Quality"
    ],
    "Value": [
        0.5000,
        0.7435,
        0.6647,
        0.7367,
        0.6434,
        purchase_quality
    ]
})

st.dataframe(
    purchase_metrics,
    use_container_width=True,
    hide_index=True
)


fig_purchase = px.bar(
    pd.DataFrame({
        "Model": [
            "Dummy Baseline",
            "Random Forest"
        ],
        "ROC-AUC": [
            0.5000,
            purchase_auc
        ]
    }),
    x="Model",
    y="ROC-AUC",
    text="ROC-AUC",
    title="Purchase Propensity — Baseline vs Random Forest"
)

fig_purchase.update_traces(
    texttemplate="%{text:.4f}"
)

fig_purchase.update_layout(
    yaxis_range=[0, 1]
)

st.plotly_chart(
    fig_purchase,
    use_container_width=True
)


st.success(
    f"""
    Purchase propensity achieved ROC-AUC = {purchase_auc:.4f}.
    The model passed the quality gate with {purchase_quality.lower()}
    predictive quality.
    """
)


st.divider()


# ============================================================
# CONDITIONAL REVENUE MODEL
# ============================================================

st.subheader("💰 Conditional Revenue Prediction")

revenue_metrics = pd.DataFrame({
    "Metric": [
        "Original Target Skewness",
        "Log-Transformed Skewness",
        "Baseline MAE",
        "Random Forest MAE",
        "Baseline RMSE",
        "Random Forest RMSE",
        "Random Forest R²",
        "MAE Improvement %"
    ],
    "Value": [
        13.71,
        0.32,
        861.7737,
        550.6197,
        2804.51,
        1439.58,
        revenue_r2,
        revenue_mae_improvement
    ]
})

st.dataframe(
    revenue_metrics,
    use_container_width=True,
    hide_index=True
)


comparison_df = pd.DataFrame({
    "Model": [
        "Median Baseline",
        "Random Forest"
    ],
    "MAE": [
        861.7737,
        550.6197
    ],
    "RMSE": [
        2804.51,
        1439.58
    ]
})

comparison_long = comparison_df.melt(
    id_vars="Model",
    value_vars=[
        "MAE",
        "RMSE"
    ],
    var_name="Metric",
    value_name="Error"
)

fig_revenue = px.bar(
    comparison_long,
    x="Metric",
    y="Error",
    color="Model",
    barmode="group",
    title="Conditional Revenue Model Error Comparison"
)

st.plotly_chart(
    fig_revenue,
    use_container_width=True
)


st.success(
    f"""
    The conditional revenue model achieved R² = {revenue_r2:.4f}
    and reduced MAE by {revenue_mae_improvement:.2f}% relative
    to the baseline.
    """
)


st.divider()


# ============================================================
# FUTURE REVENUE DRIVERS
# ============================================================

st.subheader("🔍 Future Revenue Drivers")


revenue_drivers = pd.DataFrame({
    "Feature": [
        "HistoricalRevenue",
        "HistoricalAvgOrderValue",
        "HistoricalQuantity",
        "HistoricalTransactions",
        "HistoricalRecency",
        "HistoricalLifetime",
        "HistoricalRecords"
    ],
    "Importance %": [
        72.60,
        7.69,
        6.64,
        4.50,
        3.30,
        2.90,
        2.37
    ]
})


fig_drivers = px.bar(
    revenue_drivers.sort_values(
        "Importance %",
        ascending=True
    ),
    x="Importance %",
    y="Feature",
    orientation="h",
    text="Importance %",
    title="Conditional Revenue Feature Importance"
)

fig_drivers.update_traces(
    texttemplate="%{text:.2f}%"
)

st.plotly_chart(
    fig_drivers,
    use_container_width=True
)


st.caption(
    """
    Feature importance indicates predictive association,
    not causal impact.
    """
)


st.divider()


# ============================================================
# EXPECTED FUTURE CUSTOMER VALUE
# ============================================================

st.subheader("🔮 Expected Future Customer Value")

if "ExpectedFutureValue" in customer_predictions.columns:

    avg_expected_value = (
        customer_predictions[
            "ExpectedFutureValue"
        ].mean()
    )

    median_expected_value = (
        customer_predictions[
            "ExpectedFutureValue"
        ].median()
    )

    avg_purchase_probability = (
        customer_predictions[
            "PurchaseProbability"
        ].mean()
    )


    v1, v2, v3, v4 = st.columns(4)


    with v1:
        st.metric(
            "Customers Scored",
            f"{len(customer_predictions):,}"
        )


    with v2:
        st.metric(
            "Avg Purchase Probability",
            f"{avg_purchase_probability:.2%}"
        )


    with v3:
        st.metric(
            "Avg Expected Future Value",
            f"{avg_expected_value:,.2f}"
        )


    with v4:
        st.metric(
            "Total Expected Future Value",
            f"{total_expected_value:,.0f}"
        )


    fig_expected = px.histogram(
        customer_predictions,
        x="ExpectedFutureValue",
        nbins=50,
        title="Expected Future Customer Value Distribution"
    )

    st.plotly_chart(
        fig_expected,
        use_container_width=True
    )


st.divider()


# ============================================================
# PREDICTIVE CUSTOMER SEGMENTS
# ============================================================

st.subheader("🏆 Predictive Value Segments")

st.dataframe(
    predictive_segments,
    use_container_width=True,
    hide_index=True
)


if (
    "PredictedValueSegment"
    in predictive_segments.columns
    and
    "AvgExpectedValue"
    in predictive_segments.columns
):

    fig_predictive_segments = px.bar(
        predictive_segments,
        x="PredictedValueSegment",
        y="AvgExpectedValue",
        text="AvgExpectedValue",
        title="Average Expected Value by Predictive Segment"
    )

    st.plotly_chart(
        fig_predictive_segments,
        use_container_width=True
    )


st.divider()


# ============================================================
# PRODUCT ANOMALY MODEL
# ============================================================

st.subheader("🚨 Product Anomaly Detection")

p1, p2, p3 = st.columns(3)


with p1:
    st.metric(
        "Products Analyzed",
        f"{len(anomaly_results):,}"
    )


with p2:
    st.metric(
        "Flagged Products",
        f"{anomaly_count:,}"
    )


with p3:

    anomaly_rate = (
        anomaly_count
        / len(anomaly_results)
        * 100
    )

    st.metric(
        "Anomaly Rate",
        f"{anomaly_rate:.2f}%"
    )


st.markdown(
    """
    Isolation Forest identifies products with unusual multivariate
    combinations of revenue, quantity, transactions, customers and
    cancellation behavior.
    """
)


st.warning(
    """
    The 5% anomaly rate reflects the configured contamination
    threshold. The model determines which products are most unusual;
    the 5% rate itself is not independently discovered by the model.
    """
)


st.divider()


# ============================================================
# FORECAST GOVERNANCE
# ============================================================

st.subheader("⏱️ Forecasting Governance")

st.dataframe(
    forecast_governance,
    use_container_width=True,
    hide_index=True
)


st.error(
    """
    Forecasting was not productionized because only 12 complete
    monthly periods were available and the latest reporting month
    was incomplete.
    """
)


# ============================================================
# ML GOVERNANCE
# ============================================================

st.divider()

st.subheader("🛡️ ML Governance & Risk Controls")


governance_table = pd.DataFrame({
    "Risk / Control": [
        "Target Leakage",
        "Zero-Inflated Future Revenue",
        "Target Skewness",
        "Cluster Quality",
        "Anomaly Interpretation",
        "Limited Forecast History"
    ],
    "InsightAI Response": [
        "Excluded target-derived variables from predictors",
        "Used a two-stage purchase + revenue architecture",
        "Applied log1p transformation before regression",
        "Reported Moderate Silhouette quality instead of overstating clusters",
        "Flags require business-context investigation",
        "Blocked production forecasting"
    ]
})


st.dataframe(
    governance_table,
    use_container_width=True,
    hide_index=True
)


# ============================================================
# FINAL ML DECISION INTELLIGENCE
# ============================================================

st.divider()

st.subheader("💡 ML Decision Intelligence")


st.markdown(
    f"""
    **Accepted models**

    - Customer clustering: **K-Means**, K=2, Moderate separation.
    - Product anomaly detection: **Isolation Forest**.
    - Purchase propensity: **Random Forest Classifier**,
      ROC-AUC = **{purchase_auc:.4f}**.
    - Conditional revenue prediction: **Random Forest Regressor**,
      R² = **{revenue_r2:.4f}**.
    - Predictive customer value: **Two-stage architecture** combining
      purchase probability and conditional spending.

    **Rejected / restricted modeling**

    - Direct single-stage customer revenue regression was avoided
      because future revenue contained a substantial zero-value
      population.
    - Revenue forecasting was not productionized because historical
      coverage is insufficient.
    """
)


st.success(
    """
    InsightAI ML Status: OPERATIONAL WITH GOVERNANCE

    Models are evaluated against baselines, quality gates and
    methodological risk checks before being accepted into the
    decision-support platform.
    """
)