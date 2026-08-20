# 📊 InsightAI
## AI-Powered Business Analytics & Decision Intelligence Platform

InsightAI is an end-to-end analytics and machine learning platform that transforms transactional business data into data-quality intelligence, customer and product analytics, predictive insights, anomaly detection, and executive decision support.

The project was designed as a production-oriented analytics system rather than a collection of isolated machine learning models. It combines data validation, business intelligence, unsupervised learning, supervised machine learning, model governance, and an interactive Streamlit application.

---

## 🎯 Project Objectives

InsightAI was built to answer key business questions such as:

- Which customers are most valuable?
- Which customers are most likely to purchase again?
- How much revenue could a future customer generate?
- Which products exhibit unusual behavior?
- What customer segments naturally exist in the data?
- Is the available historical data sufficient for reliable forecasting?
- What actions should decision-makers prioritize?

---

## 🧠 Platform Architecture

The platform follows an end-to-end analytics workflow:

```text
Raw Transaction Data
        │
        ▼
Data Validation & Profiling
        │
        ▼
Safe Data Cleaning
        │
        ▼
Feature Engineering
        │
        ├───────────────┐
        ▼               ▼
Customer Intelligence  Product Intelligence
        │               │
        ▼               ▼
Customer Clustering     Anomaly Detection
        │               │
        └───────┬───────┘
                ▼
       Predictive Modeling
                │
        ┌───────┴────────┐
        ▼                ▼
Purchase Propensity   Conditional Revenue
        │                │
        └───────┬────────┘
                ▼
     Expected Customer Value
                │
                ▼
       Executive Decisions
                │
                ▼
       Streamlit Dashboard
```

---

## 🛡️ Data Quality Intelligence

InsightAI includes an automated data-quality layer covering:

- Completeness
- Uniqueness
- Validity
- Consistency
- Missing-value diagnostics
- Duplicate detection
- Numerical extreme-value analysis
- Categorical concentration analysis
- Feature-type classification
- Safe-cleaning governance

The system follows a conservative cleaning strategy: unusual observations are not automatically removed unless they can safely be classified as invalid or redundant.

### Data Quality Results

| Metric | Before | After |
|---|---:|---:|
| Completeness | 97.36% | 97.46% |
| Uniqueness | 98.69% | 100.00% |
| Validity | 100.00% | 100.00% |
| Consistency | 100.00% | 100.00% |
| **Overall Quality Score** | **98.69%** | **99.11%** |

---

## 👥 Customer Intelligence

The customer analytics layer provides:

- Customer-level behavioral metrics
- Revenue analysis
- Transaction analysis
- Recency and lifetime behavior
- Customer segmentation
- Predictive future-value ranking

### Customer Clustering

K-Means clustering was evaluated using Silhouette Score.

**Selected configuration:**

- Recommended K: **2**
- Best Silhouette Score: **0.351**
- Cluster quality: **Moderate**

The result is intentionally reported as moderate rather than overstating cluster separation.

---

## 🎯 Purchase Propensity Modeling

A classification model predicts whether a historical customer is likely to generate future revenue.

### Model

**Random Forest Classifier**

### Performance

| Model | ROC-AUC |
|---|---:|
| Dummy Baseline | 0.5000 |
| Random Forest | **0.7435** |

Additional Random Forest metrics:

- Accuracy: **0.6647**
- Precision: **0.7367**
- Recall: **0.6434**
- Predictive Quality: **Moderate**

The model is used as a prioritization signal rather than as a deterministic prediction.

---

## 💰 Conditional Revenue Prediction

Future customer revenue contains a substantial zero-value population and is highly skewed.

Instead of applying a single regression model directly to all customers, InsightAI uses a two-stage architecture.

### Stage 1

Predict the probability of a future purchase.

### Stage 2

For customers generating positive future revenue, predict conditional spending.

The regression target was log-transformed to reduce skewness:

- Original positive-revenue skewness: **13.71**
- Log-transformed skewness: **0.32**

### Random Forest Regression Results

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Median Baseline | 861.77 | 2804.51 | -0.0504 |
| Random Forest | **550.62** | **1439.58** | **0.7232** |

MAE improvement over baseline:

**36.11%**

---

## 🔮 Expected Future Customer Value

InsightAI combines purchase propensity and conditional revenue prediction into a unified customer-prioritization metric:

```text
Expected Future Value
=
Probability of Future Purchase
×
Predicted Revenue Conditional on Purchase
```

### Results

- Customers scored: **3,385**
- Average purchase probability: **52.55%**
- Average conditional revenue: **737.92**
- Average expected future value: **497.12**
- Median expected future value: **215.90**
- Total expected future value: **1,682,757**

### Value Concentration

The highest-ranked customers account for a disproportionate share of predicted value:

| Top Customer Group | Expected Value Share |
|---|---:|
| Top 1% | 22.80% |
| Top 5% | 43.50% |
| Top 10% | **54.27%** |
| Top 20% | 67.66% |

This allows businesses to prioritize retention and engagement resources using predicted economic value.

---

## 📦 Product Intelligence

InsightAI analyzes product-level behavior using:

- Revenue
- Quantity
- Transaction activity
- Customer activity
- Cancellation behavior
- Multivariate anomaly detection

---

## 🚨 Product Anomaly Detection

An **Isolation Forest** model detects products with unusual combinations of operational and commercial behavior.

### Results

- Products analyzed: **4,276**
- Products flagged: **214**
- Configured contamination rate: approximately **5%**

Anomalies are treated as investigation signals rather than automatically classified as errors or fraud.

---

## ⏱️ Forecasting Governance

InsightAI evaluates whether the available temporal history is sufficient before deploying forecasting models.

### Assessment

- Observed periods: **13**
- Complete periods: **12**
- Latest period complete: **No**
- Forecast readiness: **Low**
- Decision: **Do Not Productionize**

Instead of forcing a forecasting model onto insufficient historical data, InsightAI blocks production forecasting and recommends collecting additional periods.

This is an intentional model-governance decision.

---

## 🎯 Executive Decision Engine

The platform converts analytical results into business recommendations across:

1. **Customer Growth**
   - Prioritize customers with high expected future value.

2. **Marketing**
   - Use purchase probabilities for campaign prioritization.

3. **Product Risk**
   - Investigate products flagged by anomaly detection.

4. **Revenue Protection**
   - Review cancellation patterns and related customer/product behavior.

5. **Planning**
   - Do not productionize forecasting until additional historical coverage is available.

---

## 🧠 Machine Learning Models

| Business Problem | Technique |
|---|---|
| Customer Segmentation | K-Means |
| Product Anomaly Detection | Isolation Forest |
| Purchase Propensity | Random Forest Classifier |
| Conditional Revenue | Random Forest Regressor |
| Expected Customer Value | Two-Stage Predictive Architecture |
| Forecasting | Readiness & Governance Assessment |

---

## 🛡️ Model Governance

InsightAI includes explicit safeguards against common analytical risks:

- Target leakage prevention
- Baseline model comparison
- Temporal observation/target separation
- Zero-inflated target handling
- Target transformation
- Model quality gates
- Conservative anomaly interpretation
- Forecast readiness assessment
- Business-context-aware data cleaning

The goal is not simply to produce predictions, but to determine when predictions are reliable enough to support decisions.

---

## 🖥️ Interactive Streamlit Application

The project includes a multi-page Streamlit dashboard.

### Executive Overview

Provides:

- Customer scoring KPIs
- Purchase ROC-AUC
- Revenue model R²
- Product anomaly count
- Forecast readiness
- Expected future customer value
- Executive decision recommendations

### Customer Intelligence

Provides detailed customer segmentation and predictive customer-value analytics.

### Product Intelligence

Provides product performance, cancellation intelligence, and anomaly diagnostics.

### Data Quality

Provides data-quality scores, unresolved issue monitoring, numerical diagnostics, and cleaning governance.

### ML Intelligence

Provides model performance, baseline comparisons, anomaly detection, predictive modeling, and ML governance.

---

## 📂 Project Structure

```text
insightAI/
│
├── app/
│   ├── main.py
│   └── pages/
│       ├── 1_Customer_Intelligence.py
│       ├── 2_Product_Intelligence.py
│       ├── 3_Data_Quality.py
│       └── 4_ML_Intelligence.py
│
├── models/
│   ├── conditional_revenue_rf.joblib
│   ├── model_metadata.json
│   ├── product_isolation_forest.joblib
│   ├── product_robust_scaler.joblib
│   └── purchase_propensity_rf.joblib
│
├── outputs/
│   ├── data/
│   ├── models/
│   ├── plots/
│   ├── reports/
│   └── results/
│
├── Data_Loading_and_Validation.ipynb
├── requirements.txt
├── .gitignore
└── README.md
```

---

## 🛠️ Technology Stack

- Python
- Pandas
- NumPy
- Scikit-learn
- Plotly
- Matplotlib
- Streamlit
- Joblib
- Jupyter Notebook

---

## 🚀 Running InsightAI

### 1. Clone or download the project

Navigate to the project directory:

```bash
cd insightAI
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Start the Streamlit application

```bash
python -m streamlit run app/main.py
```

Streamlit will provide a local URL that can be opened in a web browser.

---

## ⚠️ Limitations

The current implementation has several intentional limitations:

- Purchase propensity provides moderate rather than near-perfect discrimination.
- Customer clustering shows moderate separation.
- Isolation Forest anomalies require business-context validation.
- Expected future value is a predictive prioritization metric, not guaranteed future revenue.
- Forecasting is intentionally restricted due to insufficient historical coverage.
- Model results are specific to the available historical transactional dataset.

These limitations are surfaced explicitly as part of the platform's governance design.

---

## 🔭 Future Improvements

Potential extensions include:

- Additional temporal data for production-grade forecasting
- Gradient boosting models for propensity and revenue prediction
- Model explainability with SHAP
- Automated model monitoring and drift detection
- Database integration
- API-based inference
- Cloud deployment
- Experiment tracking
- Scheduled model retraining

---

## 💼 Business Value

InsightAI demonstrates how analytics and machine learning can be integrated into a decision-support platform rather than used as isolated experiments.

The system connects:

**Data Quality → Analytics → Machine Learning → Governance → Business Decisions**

to help organizations prioritize customers, identify product risks, protect revenue, and make evidence-based decisions.

---

## Author

**Talal Alshammari**

Data Science Portfolio Project