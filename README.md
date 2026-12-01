# 📱 Mobile Product Segmentation and Recommendation System

## 📌 Project Overview

This project develops an end-to-end unsupervised machine learning pipeline for mobile product segmentation and recommendation using **50,000 global customer review records** across **7 brands, 22 smartphone models, and 8 countries**.

It combines customer review analysis, **K-Means clustering**, and **Cosine Similarity** to identify distinct customer segments and recommend similar mobile products based on user preferences.

## 🎯 Objectives

- Clean and analyze global mobile review data and product ratings.
- Identify meaningful customer segments using K-Means clustering (validated with Elbow Method & Silhouette Score).
- Understand customer satisfaction, sentiment, and review engagement across clusters.
- Recommend similar mobile products based on brand, price, and rating.
- Build an interactive Streamlit web application with Plotly visualizations and live recommendations.

## 🛠️ Technologies Used

- **Language:** Python
- **Data Processing:** Pandas, NumPy
- **Machine Learning:** Scikit-learn (K-Means Clustering, PCA, One-Hot Encoding, StandardScaler, Cosine Similarity)
- **Visualization:** Plotly, Matplotlib, Seaborn
- **Deployment:** Streamlit

## 🔄 Machine Learning Workflow

1. Data Loading & Inspection
2. Data Cleaning (Model-wise Median Imputation & Sentiment Mapping)
3. Exploratory Data Analysis (EDA) & Correlation Analysis
4. Feature Engineering & Scaling (StandardScaler)
5. Optimal Cluster Selection (Elbow Method & Silhouette Score)
6. K-Means Clustering (**K = 3**) & 2D PCA Visualization
7. Customer Segment Profiling
8. Similarity-Based Product Recommendation (One-Hot Encoding + Cosine Similarity)
9. Interactive Streamlit Deployment

## 👥 Customer Segmentation

Using **K-Means clustering with K = 3**, customers are grouped into three distinct segments based on overall rating, feature ratings (battery, camera, performance, design, display), sentiment, and helpful votes:

- 🔵 **Cluster 0 – Moderately Satisfied Customers** (Avg Rating: 3.20 | Avg Helpful Votes: 3.88)
- 🔴 **Cluster 1 – Dissatisfied Customers** (Avg Rating: 1.75 | Avg Helpful Votes: 1.96)
- 🟢 **Cluster 2 – Highly Satisfied Customers** (Avg Rating: 4.36 | Avg Helpful Votes: 5.05)

> **Key Insight:** Average smartphone price (~$689–$690) is nearly identical across all three clusters, showing that customer satisfaction is driven by product experience rather than price.

## 📱 Product Recommendation

The recommendation system accepts three user inputs:
- **Brand**
- **Price (USD)**
- **Rating**

User preferences are transformed using **One-Hot Encoding** and **StandardScaler**, and **Cosine Similarity** is applied to return the **Top 5 most similar smartphone models** along with their customer segment and similarity scores.

## 🖥️ Streamlit Application

The interactive Streamlit dashboard (`review.py`) uses **Plotly** for hoverable, zoomable charts and includes:
- Customer cluster distribution
- Rating & sentiment distribution across clusters
- Average helpful votes analysis
- Review-year trend & verified purchase breakdown
- Feature-wise customer satisfaction & bubble analysis
- Interactive mobile product recommendation engine

## 📂 Project Structure

```text
mobile-product-segmentation-recommendation/
│
├── Product_Seg.ipynb
├── review.py
├── mobile_clustered_data.csv
├── product_data.csv
└── README.md
