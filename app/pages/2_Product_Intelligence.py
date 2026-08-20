from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Product Intelligence | InsightAI",
    page_icon="📦",
    layout="wide"
)


# ============================================================
# PROJECT PATHS
# ============================================================

APP_DIR = Path(__file__).resolve().parent.parent
PROJECT_ROOT = APP_DIR.parent

DATA_DIR = PROJECT_ROOT / "outputs" / "data"


# ============================================================
# LOAD SAVED PRODUCT ANALYTICS
# ============================================================

@st.cache_data
def load_product_data():

    anomaly_results = pd.read_csv(
        DATA_DIR / "product_anomaly_results.csv"
    )

    anomaly_diagnostics = pd.read_csv(
        DATA_DIR / "product_anomaly_diagnostics.csv"
    )

    return anomaly_results, anomaly_diagnostics


try:

    product_results, anomaly_diagnostics = (
        load_product_data()
    )

except Exception as e:

    st.error(
        "InsightAI could not load the saved product analytics."
    )

    st.exception(e)
    st.stop()


# ============================================================
# HELPER
# ============================================================

def find_column(df, candidates):

    for candidate in candidates:

        if candidate in df.columns:
            return candidate

    return None


# ============================================================
# COLUMN DETECTION
# ============================================================

stock_col = find_column(
    product_results,
    [
        "StockCode",
        "Stock Code",
        "ProductID",
        "Product ID"
    ]
)

description_col = find_column(
    product_results,
    [
        "Description",
        "ProductDescription",
        "Product"
    ]
)

revenue_col = find_column(
    product_results,
    [
        "Revenue",
        "NetRevenue",
        "Net Recorded Revenue"
    ]
)

quantity_col = find_column(
    product_results,
    [
        "Quantity",
        "TotalQuantity"
    ]
)

transactions_col = find_column(
    product_results,
    [
        "Transactions",
        "TotalTransactions"
    ]
)

customers_col = find_column(
    product_results,
    [
        "UniqueCustomers",
        "Customers"
    ]
)

cancellation_col = find_column(
    product_results,
    [
        "CancellationValue",
        "Cancellation Value"
    ]
)

cancellation_rate_col = find_column(
    product_results,
    [
        "CancellationValueRate_%",
        "CancellationRate_%",
        "CancellationRate"
    ]
)

anomaly_status_col = find_column(
    product_results,
    [
        "AnomalyStatus",
        "Anomaly Status"
    ]
)

anomaly_score_col = find_column(
    product_results,
    [
        "AnomalyScore",
        "Anomaly Score"
    ]
)


driver_col = find_column(
    anomaly_diagnostics,
    [
        "PrimaryDriver",
        "Primary Driver",
        "AnomalyDriver"
    ]
)


# ============================================================
# HEADER
# ============================================================

st.title("📦 Product Intelligence")

st.markdown(
    """
    Product-level business intelligence combining revenue,
    transaction behavior, cancellation signals and machine-learning
    anomaly detection.
    """
)

st.divider()


# ============================================================
# PRODUCT KPIs
# ============================================================

total_products = len(product_results)

if anomaly_status_col:

    anomaly_mask = (
        product_results[
            anomaly_status_col
        ].astype(str).str.lower()
        == "anomaly"
    )

    anomaly_count = int(
        anomaly_mask.sum()
    )

else:

    anomaly_mask = pd.Series(
        False,
        index=product_results.index
    )

    anomaly_count = 0


anomaly_rate = (
    anomaly_count / total_products * 100
    if total_products > 0
    else 0
)


if revenue_col:

    positive_products = int(
        (
            product_results[
                revenue_col
            ] > 0
        ).sum()
    )

else:

    positive_products = 0


kpi1, kpi2, kpi3, kpi4 = st.columns(4)


with kpi1:

    st.metric(
        "Products Analyzed",
        f"{total_products:,}"
    )


with kpi2:

    st.metric(
        "Positive-Revenue Products",
        f"{positive_products:,}"
    )


with kpi3:

    st.metric(
        "Detected Anomalies",
        f"{anomaly_count:,}"
    )


with kpi4:

    st.metric(
        "Anomaly Rate",
        f"{anomaly_rate:.2f}%"
    )


st.divider()


# ============================================================
# PRODUCT PERFORMANCE
# ============================================================

st.subheader("💰 Product Performance")


if revenue_col:

    top_products = (
        product_results
        .sort_values(
            revenue_col,
            ascending=False
        )
        .head(15)
        .copy()
    )

    if description_col:

        label_col = description_col

    elif stock_col:

        label_col = stock_col

    else:

        label_col = None


    if label_col:

        fig_products = px.bar(
            top_products.sort_values(
                revenue_col,
                ascending=True
            ),
            x=revenue_col,
            y=label_col,
            orientation="h",
            title="Top 15 Products by Net Recorded Revenue",
            text=revenue_col
        )

        fig_products.update_traces(
            texttemplate="%{text:,.0f}",
            textposition="outside"
        )

        fig_products.update_layout(
            xaxis_title="Net Recorded Revenue",
            yaxis_title="Product"
        )

        st.plotly_chart(
            fig_products,
            use_container_width=True
        )


st.divider()


# ============================================================
# ANOMALY DETECTION
# ============================================================

st.subheader("🚨 Product Anomaly Detection")

st.markdown(
    """
    InsightAI uses multivariate anomaly detection to identify
    products with unusual combinations of revenue, quantity,
    transaction, customer and cancellation behavior.
    """
)


left, right = st.columns([1, 2])


with left:

    status_summary = pd.DataFrame(
        {
            "Status": [
                "Normal",
                "Anomaly"
            ],
            "Products": [
                total_products - anomaly_count,
                anomaly_count
            ]
        }
    )

    st.dataframe(
        status_summary,
        use_container_width=True,
        hide_index=True
    )


with right:

    fig_status = px.pie(
        status_summary,
        names="Status",
        values="Products",
        hole=0.55,
        title="Product Anomaly Distribution"
    )

    st.plotly_chart(
        fig_status,
        use_container_width=True
    )


# ============================================================
# ANOMALY DRIVER ANALYSIS
# ============================================================

st.divider()

st.subheader("🔎 Anomaly Driver Intelligence")


if driver_col:

    driver_summary = (
        anomaly_diagnostics[
            driver_col
        ]
        .value_counts()
        .reset_index()
    )

    driver_summary.columns = [
        "Primary Driver",
        "Products"
    ]

    driver_summary[
        "Share %"
    ] = (
        driver_summary[
            "Products"
        ]
        / driver_summary[
            "Products"
        ].sum()
        * 100
    ).round(2)


    c1, c2 = st.columns([1, 2])


    with c1:

        st.dataframe(
            driver_summary,
            use_container_width=True,
            hide_index=True
        )


    with c2:

        fig_driver = px.bar(
            driver_summary,
            x="Primary Driver",
            y="Products",
            text="Share %",
            title="Primary Product Anomaly Drivers"
        )

        fig_driver.update_traces(
            texttemplate="%{text:.2f}%"
        )

        st.plotly_chart(
            fig_driver,
            use_container_width=True
        )

else:

    st.info(
        "Primary anomaly-driver information was not detected."
    )


# ============================================================
# TOP ANOMALIES
# ============================================================

st.divider()

st.subheader("⚠️ Highest-Priority Product Anomalies")


if anomaly_status_col:

    anomalies = product_results[
        anomaly_mask
    ].copy()

else:

    anomalies = product_results.iloc[0:0].copy()


if not anomalies.empty:

    if anomaly_score_col:

        anomalies = anomalies.sort_values(
            anomaly_score_col,
            ascending=True
        )


    top_n = st.slider(
        "Number of anomalies to display",
        min_value=10,
        max_value=min(
            100,
            len(anomalies)
        ),
        value=min(
            20,
            len(anomalies)
        ),
        step=5
    )


    preferred_columns = [
        stock_col,
        description_col,
        revenue_col,
        quantity_col,
        transactions_col,
        customers_col,
        cancellation_col,
        cancellation_rate_col,
        anomaly_score_col
    ]

    preferred_columns = [
        col
        for col in preferred_columns
        if col is not None
    ]


    st.dataframe(
        anomalies[
            preferred_columns
        ].head(top_n),
        use_container_width=True,
        hide_index=True
    )

else:

    st.info(
        "No products are currently flagged as anomalies."
    )


# ============================================================
# CANCELLATION RISK
# ============================================================

if cancellation_col and revenue_col:

    st.divider()

    st.subheader(
        "↩️ Product Cancellation Risk"
    )


    risk_data = product_results.copy()

    risk_data = risk_data[
        (
            risk_data[
                cancellation_col
            ].notna()
        )
        &
        (
            risk_data[
                revenue_col
            ].notna()
        )
    ]


    if len(risk_data) > 3000:

        risk_data = risk_data.sample(
            3000,
            random_state=42
        )


    scatter_kwargs = {
        "data_frame": risk_data,
        "x": revenue_col,
        "y": cancellation_col,
        "title":
            "Revenue vs Cancellation Value"
    }


    if anomaly_status_col:

        scatter_kwargs[
            "color"
        ] = anomaly_status_col


    if description_col:

        scatter_kwargs[
            "hover_data"
        ] = [description_col]


    fig_risk = px.scatter(
        **scatter_kwargs
    )

    fig_risk.update_layout(
        xaxis_title="Net Recorded Revenue",
        yaxis_title="Cancellation Value"
    )

    st.plotly_chart(
        fig_risk,
        use_container_width=True
    )


# ============================================================
# ANOMALY DIAGNOSTIC TABLE
# ============================================================

st.divider()

st.subheader("🧪 Product Anomaly Diagnostics")


if not anomaly_diagnostics.empty:

    diagnostic_display = (
        anomaly_diagnostics.copy()
    )


    if anomaly_score_col in diagnostic_display.columns:

        diagnostic_display = (
            diagnostic_display
            .sort_values(
                anomaly_score_col,
                ascending=True
            )
        )


    st.dataframe(
        diagnostic_display.head(50),
        use_container_width=True,
        hide_index=True
    )


# ============================================================
# DECISION SUPPORT
# ============================================================

st.divider()

st.subheader("💡 Product Decision Intelligence")


if anomaly_count > 0:

    st.warning(
        f"""
        InsightAI identified {anomaly_count:,} products
        ({anomaly_rate:.2f}% of analyzed products)
        for business review.
        """
    )


st.markdown(
    """
    **Recommended business use**

    - Investigate products with unusually high cancellation activity.
    - Review extreme combinations of quantity, revenue and transaction volume.
    - Prioritize the strongest anomaly scores for manual investigation.
    - Examine anomalous high-revenue products separately from low-performing products.
    - Use anomaly flags as investigation signals, **not automatic evidence of data errors or fraud**.
    """
)


# ============================================================
# GOVERNANCE NOTE
# ============================================================

st.info(
    """
    Model Governance: Product anomaly detection is unsupervised.
    An anomaly indicates unusual multivariate behavior relative
    to other products and therefore requires business-context
    validation before operational action.
    """
)