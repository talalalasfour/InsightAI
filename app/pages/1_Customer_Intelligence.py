from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Customer Intelligence | InsightAI",
    page_icon="👥",
    layout="wide"
)


# ============================================================
# PROJECT PATHS
# ============================================================

APP_DIR = Path(__file__).resolve().parent.parent
PROJECT_ROOT = APP_DIR.parent

DATA_DIR = PROJECT_ROOT / "outputs" / "data"


# ============================================================
# LOAD SAVED ANALYTICS
# ============================================================

@st.cache_data
def load_customer_data():

    predictions = pd.read_csv(
        DATA_DIR / "customer_value_predictions.csv"
    )

    ranking = pd.read_csv(
        DATA_DIR / "customer_value_ranking.csv"
    )

    segments = pd.read_csv(
        DATA_DIR / "predictive_segment_summary.csv"
    )

    return predictions, ranking, segments


try:
    customer_predictions, customer_ranking, segment_summary = (
        load_customer_data()
    )

except Exception as e:

    st.error(
        "InsightAI could not load the saved customer analytics."
    )

    st.exception(e)
    st.stop()


# ============================================================
# HEADER
# ============================================================

st.title("👥 Customer Intelligence")

st.markdown(
    """
    Predictive customer analytics combining purchase propensity,
    conditional revenue prediction, expected future customer value,
    and customer prioritization.
    """
)

st.divider()


# ============================================================
# AUTOMATIC COLUMN DETECTION
# ============================================================

def find_column(df, candidates):

    for candidate in candidates:
        if candidate in df.columns:
            return candidate

    return None


customer_col = find_column(
    customer_predictions,
    [
        "Customer ID",
        "CustomerID",
        "Customer_ID"
    ]
)

probability_col = find_column(
    customer_predictions,
    [
        "PurchaseProbability",
        "Purchase_Probability",
        "PredictedPurchaseProbability"
    ]
)

conditional_revenue_col = find_column(
    customer_predictions,
    [
        "PredictedConditionalRevenue",
        "ConditionalRevenuePrediction",
        "PredictedRevenue",
        "ConditionalRevenue"
    ]
)

expected_value_col = find_column(
    customer_predictions,
    [
        "ExpectedFutureValue",
        "ExpectedValue",
        "PredictedFutureValue"
    ]
)

segment_col = find_column(
    customer_predictions,
    [
        "PredictedValueSegment",
        "ValueSegment",
        "PredictedSegment"
    ]
)


# ============================================================
# EXECUTIVE CUSTOMER KPIs
# ============================================================

st.subheader("Customer Value Overview")

kpi1, kpi2, kpi3, kpi4 = st.columns(4)


with kpi1:

    st.metric(
        "Customers Scored",
        f"{len(customer_predictions):,}"
    )


with kpi2:

    if probability_col:

        avg_probability = (
            customer_predictions[
                probability_col
            ].mean()
        )

        # Handle either 0-1 or 0-100 probability scales
        if avg_probability <= 1:
            avg_probability *= 100

        st.metric(
            "Avg Purchase Probability",
            f"{avg_probability:.2f}%"
        )

    else:

        st.metric(
            "Avg Purchase Probability",
            "N/A"
        )


with kpi3:

    if expected_value_col:

        avg_expected_value = (
            customer_predictions[
                expected_value_col
            ].mean()
        )

        st.metric(
            "Avg Expected Value",
            f"{avg_expected_value:,.2f}"
        )

    else:

        st.metric(
            "Avg Expected Value",
            "N/A"
        )


with kpi4:

    if expected_value_col:

        total_expected_value = (
            customer_predictions[
                expected_value_col
            ].sum()
        )

        st.metric(
            "Total Expected Future Value",
            f"{total_expected_value:,.0f}"
        )

    else:

        st.metric(
            "Total Expected Future Value",
            "N/A"
        )


st.divider()


# ============================================================
# PREDICTIVE VALUE SEGMENTS
# ============================================================

st.subheader("🎯 Predictive Customer Segments")

if not segment_summary.empty:

    st.dataframe(
        segment_summary,
        use_container_width=True,
        hide_index=True
    )

    if (
        "PredictedValueSegment" in segment_summary.columns
        and
        "Customers" in segment_summary.columns
    ):

        fig_segments = px.bar(
            segment_summary,
            x="PredictedValueSegment",
            y="Customers",
            text="Customers",
            title="Customers by Predictive Value Segment"
        )

        fig_segments.update_layout(
            xaxis_title="Customer Segment",
            yaxis_title="Customers"
        )

        st.plotly_chart(
            fig_segments,
            use_container_width=True
        )

else:

    st.info(
        "Predictive segment summary is unavailable."
    )


st.divider()


# ============================================================
# CUSTOMER VALUE DISTRIBUTION
# ============================================================

st.subheader("💰 Expected Future Customer Value")

if expected_value_col:

    fig_value = px.histogram(
        customer_predictions,
        x=expected_value_col,
        nbins=50,
        title="Distribution of Expected Future Customer Value"
    )

    fig_value.update_layout(
        xaxis_title="Expected Future Value",
        yaxis_title="Customers"
    )

    st.plotly_chart(
        fig_value,
        use_container_width=True
    )

else:

    st.warning(
        "Expected future value column was not detected."
    )


# ============================================================
# PURCHASE PROPENSITY VS EXPECTED VALUE
# ============================================================

if probability_col and expected_value_col:

    st.subheader(
        "🧠 Purchase Propensity vs Expected Customer Value"
    )

    scatter_data = customer_predictions.copy()

    # Prevent huge interactive plot if dataset expands later
    if len(scatter_data) > 5000:
        scatter_data = scatter_data.sample(
            5000,
            random_state=42
        )

    scatter_args = {
        "data_frame": scatter_data,
        "x": probability_col,
        "y": expected_value_col,
        "title":
            "Purchase Probability vs Expected Future Value"
    }

    if segment_col:
        scatter_args["color"] = segment_col

    if customer_col:
        scatter_args["hover_data"] = [customer_col]

    fig_scatter = px.scatter(
        **scatter_args
    )

    fig_scatter.update_layout(
        xaxis_title="Purchase Probability",
        yaxis_title="Expected Future Value"
    )

    st.plotly_chart(
        fig_scatter,
        use_container_width=True
    )


# ============================================================
# TOP CUSTOMER PRIORITIZATION
# ============================================================

st.divider()

st.subheader("🏆 High-Priority Customers")

st.markdown(
    """
    Customers are ranked using predicted expected future value.
    These predictions should support prioritization and decision
    making rather than be interpreted as guaranteed future revenue.
    """
)


ranking_expected_col = find_column(
    customer_ranking,
    [
        "ExpectedFutureValue",
        "ExpectedValue",
        "PredictedFutureValue"
    ]
)


if ranking_expected_col:

    top_n = st.slider(
        "Number of top customers to display",
        min_value=10,
        max_value=min(
            100,
            len(customer_ranking)
        ),
        value=min(
            25,
            len(customer_ranking)
        ),
        step=5
    )

    top_customers = (
        customer_ranking
        .sort_values(
            ranking_expected_col,
            ascending=False
        )
        .head(top_n)
    )

    st.dataframe(
        top_customers,
        use_container_width=True,
        hide_index=True
    )

else:

    st.dataframe(
        customer_ranking.head(25),
        use_container_width=True,
        hide_index=True
    )


# ============================================================
# VALUE CONCENTRATION
# ============================================================

if ranking_expected_col:

    st.divider()

    st.subheader("📊 Customer Value Concentration")

    concentration_data = (
        customer_ranking[
            ranking_expected_col
        ]
        .sort_values(
            ascending=False
        )
        .reset_index(drop=True)
    )

    total_value = concentration_data.sum()

    concentration_rows = []

    for pct in [1, 5, 10, 20]:

        n_customers = max(
            1,
            round(
                len(concentration_data)
                * pct / 100
            )
        )

        top_value = (
            concentration_data
            .head(n_customers)
            .sum()
        )

        share = (
            top_value / total_value * 100
            if total_value != 0
            else 0
        )

        concentration_rows.append(
            {
                "Top Customer %": pct,
                "Customers": n_customers,
                "Expected Value Share %":
                    round(share, 2)
            }
        )

    concentration_df = pd.DataFrame(
        concentration_rows
    )

    left, right = st.columns(
        [1, 2]
    )

    with left:

        st.dataframe(
            concentration_df,
            use_container_width=True,
            hide_index=True
        )

    with right:

        fig_concentration = px.bar(
            concentration_df,
            x="Top Customer %",
            y="Expected Value Share %",
            text="Expected Value Share %",
            title="Expected Customer Value Concentration"
        )

        st.plotly_chart(
            fig_concentration,
            use_container_width=True
        )


# ============================================================
# DECISION SUPPORT
# ============================================================

st.divider()

st.subheader("💡 Customer Decision Intelligence")

st.success(
    """
    InsightAI combines purchase propensity and conditional spending
    predictions to identify customers with the greatest expected
    future business value.
    """
)

st.markdown(
    """
    **Recommended business use**

    - Prioritize high-potential customers for retention campaigns.
    - Rank customers for targeted marketing activities.
    - Use purchase probability to identify customers most likely
      to transact again.
    - Use expected future value to allocate customer-engagement
      resources.
    - Treat model outputs as decision-support signals rather than
      guaranteed financial outcomes.
    """
)