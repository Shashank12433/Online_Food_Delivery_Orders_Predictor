# 🛵 Online Food Delivery Order Predictor

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://onlinefooddeliveryorderspredictor-fgnampvstdvrcnmbjcr7pq.streamlit.app/)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-KNN%20Pipeline-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)

An end-to-end Machine Learning web application that predicts whether a customer will place or repeat an online food delivery order (**Yes** vs. **No**) in real time. Built with **Scikit-Learn**, **Pandas**, and **Streamlit**, the dashboard features automatic Bengaluru pin-code geolocation lookup, one-click customer persona presets, batch CSV scoring, and interactive cohort analytics.

🔗 **Live Demo:** [Launch Online Food Delivery Order Predictor](https://onlinefooddeliveryorderspredictor-fgnampvstdvrcnmbjcr7pq.streamlit.app/)

---

## ✨ Key Features

- **Single Customer Predictor:** Real-time conversion probability scoring (`Yes` vs. `No`) with an animated radial confidence gauge, dual probability bars, and automatic latitude/longitude lookup across 75 Bengaluru PIN codes.
- **One-Click Persona Presets:** Instant **High-Retention Profile** (`Yes` · 80% confidence) and **At-Risk Profile** (`No` · 60% confidence) buttons to test and contrast both high-conversion and churn-risk customer segments.
- **Batch CSV Scorer:** Upload any customer CSV file—or load the built-in 10-customer sample dataset—to score multiple records simultaneously, inspect inline probability progress bars, and export `food_delivery_predictions.csv`.
- **Dataset & Model Insights:** Visualizes historical order conversion rates by customer feedback (`89.3%` Positive vs. `25.4%` Negative) and customer segment (`Regular`, `Frequent`, `New`) alongside the 27-feature pipeline schema.
- **Interactive Dashboard UI:** Executive dark-mode glassmorphism interface with staggered KPI cards, shimmer button hover animations, and live execution status feedback.

---

## 🧠 How It Works

1. **Dataset & Target Setup:**
   - Trained on Bengaluru online food delivery customer records (`online food delivery dataset.csv`, 388 total records across 75 PIN codes; 310 training samples).
   - Framed as binary classification predicting customer order completion and retention: **Yes (`1`)** vs. **No (`0`)**.
2. **Feature Engineering & Schema Alignment:**
   - **Nominal One-Hot Encoding (`OneHotEncoder`):** Transforms 6 categorical attributes (`Gender`, `Marital Status`, `Occupation`, `Educational Qualifications`, `Customer Type`, `Feedback`) into 19 binary indicator features with input normalization for label consistency.
   - **Ordinal & Geospatial Encoding (`OrdinalEncoder`):** Encodes 6 numerical, income-tier, and location features (`Age`, `Monthly Income`, `Family size`, `latitude`, `longitude`, `Pin code`) with unseen-value fallback (`unknown_value=-1`).
   - **27-Feature Vector Alignment:** Reconstructs the exact 27-column schema (`19` One-Hot Encoded + `6` Ordinal/Geo + `2` neutral median index slots) expected by the serialized model bundle.
3. **Model Training & Inference:**
   - **Model:** `KNeighborsClassifier(n_neighbors=5, weights="uniform", metric="euclidean")` serialized alongside the fitted `OneHotEncoder` and `OrdinalEncoder` transformers inside `ML_Project_pred.pkl`.

---

## 📊 Dataset & Model Overview

| Metric | Value | Details |
| :--- | :---: | :--- |
| **Training Cohort** | **310 Rows** | `80.3%` positive order rate across 388 total dataset records |
| **Feature Space** | **27 Features** | 19 One-Hot Encoded + 6 Ordinal/Geo + 2 Index slots |
| **Geo Coverage** | **75 PIN Codes** | Bengaluru delivery zones with auto-synced Latitude & Longitude |
| **Feedback Signal** | **89.3% vs. 25.4%** | Order conversion rate for Positive vs. Negative feedback |
| **Inference Speed** | **< 5 ms** | Lightweight Euclidean neighbor voting on CPU |

---

## 📂 Project Structure

```text
online-food-delivery-orders-predictor/
├── app.py                              # Streamlit dashboard, feature alignment & inference pipeline
├── ML_Project_pred.pkl                 # Serialized KNN model, OneHotEncoder & OrdinalEncoder bundle
├── online food delivery dataset.csv    # Historical Bengaluru customer dataset & PIN coordinate lookup
├── sample_batch_customers.csv          # 10-customer sample CSV for batch scoring demos
├── requirements.txt                    # Pinned Python dependencies
└── README.md                           # Project documentation
