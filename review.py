import os
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

st.set_page_config(
    page_title="Mobile Product Segmentation",
    page_icon="📱",
    layout="wide"
)

st.title("📱 Mobile Product Recommendation System")

st.write(
    "Interactive analysis of customer segments and mobile product recommendations."
)

st.header("K = 3 Cluster Analysis")

cluster_df = pd.read_csv(
    r"C:\Users\user\Downloads\Mobile_Recommendation\mobile_clustered_data (1).csv"
)

col1, col2 = st.columns(2)

with col1:
    st.subheader("📊 Cluster Distribution")

    cluster_counts = cluster_df["cluster"].value_counts().sort_index()

    fig, ax = plt.subplots(figsize=(4, 3))

    ax.pie(
        cluster_counts.values,
        labels=["Cluster 0", "Cluster 1", "Cluster 2"],
        autopct="%1.1f%%",
        startangle=90,
        pctdistance=0.72,
        colors=["skyblue", "royalblue", "indigo"],
        wedgeprops=dict(width=0.45)
    )

    ax.set_title("Customer Distribution")

    st.pyplot(fig, width=400)


with col2:
    st.subheader("⭐ Rating Distribution")

    rating_counts = pd.DataFrame({
        "Cluster 0": cluster_df[cluster_df["cluster"] == 0]["rating"].value_counts().sort_index(),
        "Cluster 1": cluster_df[cluster_df["cluster"] == 1]["rating"].value_counts().sort_index(),
        "Cluster 2": cluster_df[cluster_df["cluster"] == 2]["rating"].value_counts().sort_index()
    }).fillna(0)

    fig, ax = plt.subplots(figsize=(4, 3))

    rating_counts.plot(
        kind="bar",
        ax=ax,
        color=["crimson", "green", "orange"]
    )

    ax.set_xlabel("Rating")
    ax.set_ylabel("Reviews")
    ax.set_title("Rating Distribution")
    ax.tick_params(axis="x", rotation=0)

    plt.tight_layout()

    st.pyplot(fig, width=400)

col1, col2 = st.columns(2)

with col1:
    st.subheader("😊 Sentiment Distribution")

    sentiment_counts = pd.DataFrame({
        "Cluster 0": cluster_df[cluster_df["cluster"] == 0]["sentiment"].value_counts().sort_index(),
        "Cluster 1": cluster_df[cluster_df["cluster"] == 1]["sentiment"].value_counts().sort_index(),
        "Cluster 2": cluster_df[cluster_df["cluster"] == 2]["sentiment"].value_counts().sort_index()
    }).fillna(0)

    sentiment_counts.index = ["Negative", "Neutral", "Positive"]

    fig, ax = plt.subplots(figsize=(4, 3))

    sentiment_counts.plot(
        kind="bar",
        ax=ax,
        color=["violet", "yellow", "Purple"]
    )

    ax.set_xlabel("Sentiment")
    ax.set_ylabel("Reviews")
    ax.set_title("Sentiment Across Clusters")
    ax.tick_params(axis="x", rotation=0)

    plt.tight_layout()

    st.pyplot(fig, width=400)    
with col2:
    st.subheader("👍 Helpful Votes")

    helpful_votes = cluster_df.groupby("cluster")["helpful_votes"].mean()

    fig, ax = plt.subplots(figsize=(4, 3))

    ax.bar(
        ["Cluster 0", "Cluster 1", "Cluster 2"],
        helpful_votes.values,
        color=["mediumpurple", "violet", "purple"]
    )

    ax.set_xlabel("Cluster")
    ax.set_ylabel("Average Helpful Votes")
    ax.set_title("Average Helpful Votes")

    plt.tight_layout()

    st.pyplot(fig, width=400)

col1, col2 = st.columns(2)

#  Cluster Distribution by Review Year
with col1:
    st.subheader("📅 Cluster Distribution by Review Year")

    year_cluster = pd.crosstab(
        cluster_df["review_year"],
        cluster_df["cluster"]
    )

    fig, ax = plt.subplots(figsize=(4, 3))

    ax.plot(
        year_cluster.index,
        year_cluster[0],
        marker="o",
        color="blue",
        label="Cluster 0"
    )

    ax.plot(
        year_cluster.index,
        year_cluster[1],
        marker="o",
        color="red",
        label="Cluster 1"
    )

    ax.plot(
        year_cluster.index,
        year_cluster[2],
        marker="o",
        color="green",
        label="Cluster 2"
    )

    ax.set_xlabel("Review Year")
    ax.set_ylabel("Reviews")
    ax.set_title("Clusters Across Review Years")
    ax.legend()

    plt.tight_layout()

    st.pyplot(fig, width=400)


# Verified Purchase by Cluster
with col2:
    st.subheader("🛒 Verified Purchase by Cluster")

    verified_cluster = pd.crosstab(
        cluster_df["cluster"],
        cluster_df["verified_purchase"],
        normalize="index"
    ) * 100

    fig, ax = plt.subplots(figsize=(4, 3))

    verified_cluster.plot(
        kind="bar",
        stacked=True,
        ax=ax,
        color=["teal", "turquoise"]
    )

    ax.set_xlabel("Cluster")
    ax.set_ylabel("Percentage")
    ax.set_title("Verified Purchase Distribution")

    ax.set_xticklabels(
        ["Cluster 0", "Cluster 1", "Cluster 2"],
        rotation=0
    )

    ax.legend(
        ["Not Verified", "Verified"],
        title="Purchase Status"
    )

    plt.tight_layout()

    st.pyplot(fig, width=400)

st.subheader("💡 Cluster Insights")

st.write(
    "The three customer segments are mainly differentiated by "
    "overall rating, feature ratings, sentiment, and review engagement."
)

col1, col2, col3 = st.columns(3)

with col1:
    st.info(
        "### 🔵 Cluster 0\n"
        "**Moderately Satisfied Customers**\n\n"
        "• Average rating: 3.19\n"
        "• Moderate feature ratings\n"
        "• Mixed sentiment\n"
        "• Average helpful votes: 3.87"
    )

with col2:
    st.error(
        "### 🔴 Cluster 1\n"
        "**Dissatisfied Customers**\n\n"
        "• Average rating: 1.75\n"
        "• Low feature ratings\n"
        "• Mostly negative sentiment\n"
        "• Average helpful votes: 1.95"
    )

with col3:
    st.success(
        "### 🟢 Cluster 2\n"
        "**Highly Satisfied Customers**\n\n"
        "• Average rating: 4.35\n"
        "• High feature ratings\n"
        "• Mostly positive sentiment\n"
        "• Average helpful votes: 5.04"
    )

col1, col2 = st.columns(2)

with col1:

    insight_data = pd.DataFrame({
        "Cluster 0": [
            cluster_df[cluster_df["cluster"] == 0]["rating"].mean(),
            cluster_df[cluster_df["cluster"] == 0]["battery_life_rating"].mean(),
            cluster_df[cluster_df["cluster"] == 0]["camera_rating"].mean(),
            cluster_df[cluster_df["cluster"] == 0]["performance_rating"].mean(),
            cluster_df[cluster_df["cluster"] == 0]["design_rating"].mean(),
            cluster_df[cluster_df["cluster"] == 0]["display_rating"].mean()
        ],

        "Cluster 1": [
            cluster_df[cluster_df["cluster"] == 1]["rating"].mean(),
            cluster_df[cluster_df["cluster"] == 1]["battery_life_rating"].mean(),
            cluster_df[cluster_df["cluster"] == 1]["camera_rating"].mean(),
            cluster_df[cluster_df["cluster"] == 1]["performance_rating"].mean(),
            cluster_df[cluster_df["cluster"] == 1]["design_rating"].mean(),
            cluster_df[cluster_df["cluster"] == 1]["display_rating"].mean()
        ],

        "Cluster 2": [
            cluster_df[cluster_df["cluster"] == 2]["rating"].mean(),
            cluster_df[cluster_df["cluster"] == 2]["battery_life_rating"].mean(),
            cluster_df[cluster_df["cluster"] == 2]["camera_rating"].mean(),
            cluster_df[cluster_df["cluster"] == 2]["performance_rating"].mean(),
            cluster_df[cluster_df["cluster"] == 2]["design_rating"].mean(),
            cluster_df[cluster_df["cluster"] == 2]["display_rating"].mean()
        ]
    })

    insight_data.index = [
        "Overall Rating",
        "Battery",
        "Camera",
        "Performance",
        "Design",
        "Display"
    ]

    fig, ax = plt.subplots(figsize=(5, 3.5))

    insight_data.plot(
        kind="bar",
        ax=ax,
        color=["red", "orange", "salmon"]
    )

    ax.set_xlabel("Customer Experience")
    ax.set_ylabel("Average Score")
    ax.set_title("Customer Satisfaction by Cluster")
    ax.tick_params(axis="x", rotation=45)

    plt.tight_layout()

    st.pyplot(fig, width=500)


with col2:

    st.subheader("🫧 Cluster Bubble Analysis")

    bubble_data = cluster_df.groupby("cluster").agg({
        "price_usd": "mean",
        "rating": "mean",
        "helpful_votes": "mean"
    }).reset_index()

    fig, ax = plt.subplots(figsize=(4, 3))

    colors = ["blue", "red", "green"]

    ax.scatter(
        bubble_data["price_usd"],
        bubble_data["rating"],
        s=bubble_data["helpful_votes"] * 100,
        c=colors,
        alpha=0.7
    )

    for _, row in bubble_data.iterrows():
        ax.text(
            row["price_usd"],
            row["rating"],
            f"Cluster {int(row['cluster'])}",
            ha="center",
            va="center",
            fontsize=9
        )

    ax.set_xlabel("Average Price (USD)")
    ax.set_ylabel("Average Rating")
    ax.set_title("Cluster Bubble Analysis")

    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    st.pyplot(fig, width=400)


st.header("📱 Product Recommendation")

# Load product data
product_data = pd.read_csv(r"C:\Users\user\Downloads\Mobile_Recommendation\product_data.csv")

st.write(
    "Find similar mobile products based on brand, price, and rating."
)

# -----------------------------
# Prepare recommendation data
# -----------------------------

recommendation_features = product_data[
    ["brand", "price_usd", "rating"]
].copy()

# Encode brand
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.metrics.pairwise import cosine_similarity

encoder = OneHotEncoder(
    sparse_output=False,
    handle_unknown="ignore"
)

brand_encoded = encoder.fit_transform(
    recommendation_features[["brand"]]
)

brand_columns = encoder.get_feature_names_out(["brand"])

brand_encoded_df = pd.DataFrame(
    brand_encoded,
    columns=brand_columns
)

recommendation_encoded = pd.concat(
    [
        recommendation_features[["price_usd", "rating"]].reset_index(drop=True),
        brand_encoded_df.reset_index(drop=True)
    ],
    axis=1
)

# Scale features
scaler = StandardScaler()

X_recommendation = scaler.fit_transform(
    recommendation_encoded
)

# -----------------------------
# User inputs
# -----------------------------

st.write(
    "Enter your preferred mobile brand, price, and rating "
    "to find similar mobile products."
)

col1, col2, col3 = st.columns(3)

with col1:
    brand_list = sorted(
        product_data["brand"].unique()
    )

    selected_brand = st.selectbox(
        "🏷️ Select Brand",
        brand_list
    )

with col2:
    selected_price = st.number_input(
        "💰 Enter Price (USD)",
        min_value=0.0,
        value=500.0,
        step=10.0
    )

with col3:
    selected_rating = st.slider(
        "⭐ Select Rating",
        min_value=1.0,
        max_value=5.0,
        value=3.0,
        step=1.0
    )

# -----------------------------
# Recommendation button
# -----------------------------
if st.button("🔍 Get Recommendations"):

    # Create user input
    user_input = pd.DataFrame({
        "brand": [selected_brand],
        "price_usd": [selected_price],
        "rating": [selected_rating]
    })

    # Encode user brand
    user_brand_encoded = encoder.transform(
        user_input[["brand"]]
    )

    user_brand_df = pd.DataFrame(
        user_brand_encoded,
        columns=brand_columns
    )

    # Combine features
    user_encoded = pd.concat(
        [
            user_input[["price_usd", "rating"]].reset_index(drop=True),
            user_brand_df.reset_index(drop=True)
        ],
        axis=1
    )

    # Scale user input
    user_scaled = scaler.transform(
        user_encoded
    )

    # Calculate similarity
    similarity_scores = cosine_similarity(
        user_scaled,
        X_recommendation
    )[0]

    # Get top 5 products
    top_indices = similarity_scores.argsort()[::-1][:5]

    # Create recommendation table
    recommendations = product_data.loc[
        top_indices,
        ["brand", "price_usd", "rating"]
    ].copy()

    # Add similarity score
    recommendations["similarity_score"] = (
        similarity_scores[top_indices]
    )

    # Reset index
    recommendations = recommendations.reset_index(drop=True)

    # -----------------------------
    # Display recommendations
    # -----------------------------

    st.subheader("🎯 Recommended Mobile Products")

    # Top recommendation
    top_product = recommendations.iloc[0]

    st.success(
        f"🏆 Top Recommendation: {top_product['brand']} "
        f"Mobile - ${top_product['price_usd']:.2f} "
        f"⭐ {top_product['rating']:.0f} "
        f"| Similarity: {top_product['similarity_score']:.2f}"
    )

    st.write("### 📱 Top 5 Similar Products")

    display_recommendations = recommendations.copy()

    display_recommendations["price_usd"] = (
    display_recommendations["price_usd"].round(2)
    )

    display_recommendations["rating"] = (
    display_recommendations["rating"].astype(int)
    )

    display_recommendations["similarity_score"] = (
    display_recommendations["similarity_score"].round(3)
)

    display_recommendations.columns = [
    "Brand",
    "Price (USD)",
    "Rating",
    "Similarity Score"
    ]

    st.dataframe(
    display_recommendations,
    use_container_width=True,
    hide_index=True
    )