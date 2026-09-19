# 📱 Mobile Product Segmentation and Recommendation System

## 📌 Project Overview

This project develops a machine learning-based mobile product segmentation and recommendation system using customer review data.

The project combines customer review analysis, K-Means clustering, and similarity-based recommendation to identify customer segments and recommend mobile products based on user preferences.

## 🎯 Objectives

- Analyze customer reviews and mobile product information.
- Identify meaningful customer segments using K-Means clustering.
- Understand customer satisfaction and sentiment across different clusters.
- Recommend similar mobile products based on brand, price, and rating.
- Build an interactive Streamlit application for visualization and recommendations.

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Streamlit
- K-Means Clustering
- One-Hot Encoding
- StandardScaler
- Cosine Similarity

## 🔄 Machine Learning Workflow

1. Data Loading
2. Data Cleaning
3. Exploratory Data Analysis
4. Feature Engineering
5. Categorical Encoding
6. Feature Scaling
7. K-Means Clustering
8. Customer Segment Analysis
9. Similarity-Based Recommendation
10. Streamlit Application

## 👥 Customer Segmentation

The project uses **K-Means clustering with K = 3** to identify three customer segments:

- 🔵 **Cluster 0 – Moderately Satisfied Customers**
- 🔴 **Cluster 1 – Dissatisfied Customers**
- 🟢 **Cluster 2 – Highly Satisfied Customers**

The clusters are analyzed using customer ratings, feature ratings, sentiment, and review engagement.

## 📱 Product Recommendation

The recommendation system accepts:

- **Brand**
- **Price (USD)**
- **Rating**

The selected preferences are transformed using one-hot encoding and feature scaling. **Cosine similarity** is then used to identify the five most similar mobile products.

## 🖥️ Streamlit Application

The project includes an interactive Streamlit application that provides:

- Customer cluster distribution
- Rating distribution
- Sentiment analysis
- Helpful vote analysis
- Review-year analysis
- Verified purchase analysis
- Cluster insights
- Mobile product recommendations

## 📂 Project Structure

```text
mobile-product-segmentation-recommendation/
│
├── review.py
├── mobile_clustered_data.csv
├── product_data.csv
└── README.md# mobile-product-segmentation-recommendation
A machine learning project for customer segmentation and mobile product recommendation using K-Means clustering, customer review analysis, and similarity-based recommendations.

## 🚀 How to Run

Install the required libraries:

```bash
pip install pandas numpy scikit-learn matplotlib streamlit

streamlit run review.py
