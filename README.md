# 📱 Mobile Product Segmentation and Recommendation System

## 📌 Project Overview

This project develops an end-to-end unsupervised machine learning pipeline for mobile product segmentation and recommendation using **50,000 global customer review records** across **7 brands, 22 smartphone models, and 8 countries**.

It combines customer review analysis, **K-Means clustering**, and **Cosine Similarity** to identify distinct customer segments and recommend similar mobile products based on user preferences.

## 🎯 Objectives

- Clean and analyze global mobile review data and product ratings.
- Identify meaningful customer segments using K-Means clustering.
- Understand customer satisfaction, sentiment, and review engagement across clusters.
- Recommend similar mobile products based on brand, price, and rating.
- Build an interactive Streamlit web application for cluster visualization and recommendations.

## 🛠️ Technologies Used

- **Language:** Python
- **Data Processing:** Pandas, NumPy
- **Machine Learning:** Scikit-learn (K-Means Clustering, One-Hot Encoding, StandardScaler, Cosine Similarity)
- **Visualization:** Matplotlib, Seaborn
- **Deployment:** Streamlit

## 🔄 Machine Learning Workflow

1. Data Loading & Inspection
2. Data Cleaning (Model-wise Median Imputation & Sentiment Mapping)
3. Exploratory Data Analysis (EDA)
4. Feature Engineering
5. Categorical Encoding (One-Hot Encoding)
6. Feature Scaling (StandardScaler)
7. K-Means Clustering ($K = 3$)
8. Customer Segment Analysis
9. Similarity-Based Product Recommendation (Cosine Similarity)
10. Interactive Streamlit Deployment

## 👥 Customer Segmentation

Using **K-Means clustering with $K = 3$**, customers are grouped into three distinct segments based on overall rating, feature ratings (battery, camera, performance, design, display), sentiment, and helpful votes:

- 🔵 **Cluster 0 – Moderately Satisfied Customers** (Avg Rating: 3.19 | Avg Helpful Votes: 3.87)
- 🔴 **Cluster 1 – Dissatisfied Customers** (Avg Rating: 1.75 | Avg Helpful Votes: 1.95)
- 🟢 **Cluster 2 – Highly Satisfied Customers** (Avg Rating: 4.35 | Avg Helpful Votes: 5.04)

## 📱 Product Recommendation

The recommendation system accepts three user inputs:
- **Brand**
- **Price (USD)**
- **Rating**

User preferences are transformed using **One-Hot Encoding** and **StandardScaler**, and **Cosine Similarity** is applied to return the **Top 5 most similar mobile products** along with their similarity scores.

## 🖥️ Streamlit Application

The interactive Streamlit dashboard (`review.py`) includes:
- Customer cluster distribution
- Rating & sentiment distribution across clusters
- Average helpful votes analysis
- Review-year trend & verified purchase breakdown
- Cluster bubble analysis & customer satisfaction insights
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
