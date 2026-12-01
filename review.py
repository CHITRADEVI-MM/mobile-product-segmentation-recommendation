import os
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import streamlit as st
import pandas as pd
import plotly.express as px
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.metrics.pairwise import cosine_similarity

# -----------------------------
# Page Configuration
# -----------------------------
st.set_page_config(
    page_title="Mobile Product Segmentation",
    page_icon="📱",
    layout="wide"
)

st.title("📱 Mobile Product Segmentation & Recommendation System")
st.write("Interactive analysis of customer segments (K-Means, K = 3) and similarity-based mobile product recommendations.")

# -----------------------------
# Load Data (Cached & Relative Paths)
# -----------------------------
@st.cache_data
def load_data():
    cluster_path = os.path.join(BASE_DIR, "mobile_clustered_data.csv")
    product_path = os.path.join(BASE_DIR, "product_data.csv")
    c_df = pd.read_csv(cluster_path)
    p_df = pd.read_csv(product_path)
    return c_df, p_df

cluster_df, product_data = load_data()

# Consistent cluster labels & colors across all charts
cluster_label_map = {
    0: "Cluster 0 (Moderately Satisfied)",
    1: "Cluster 1 (Dissatisfied)",
    2: "Cluster 2 (Highly Satisfied)"
}
cluster_df["Cluster_Label"] = cluster_df["cluster"].map(cluster_label_map)

color_map = {
    "Cluster 0 (Moderately Satisfied)": "#3B82F6",  # Blue
    "Cluster 1 (Dissatisfied)": "#EF4444",          # Red
    "Cluster 2 (Highly Satisfied)": "#10B981"       # Green
}

# -----------------------------
# Section 1: K = 3 Cluster Analysis
# -----------------------------
st.header("K = 3 Cluster Analysis")

# Row 1: Cluster Distribution & Rating Distribution
col1, col2 = st.columns(2)

with col1:
    st.subheader("📊 Cluster Distribution")
    cluster_counts = cluster_df["Cluster_Label"].value_counts().reset_index()
    cluster_counts.columns = ["Cluster", "Reviews"]

    fig1 = px.pie(
        cluster_counts,
        names="Cluster",
        values="Reviews",
        hole=0.45,
        color="Cluster",
        color_discrete_map=color_map
    )
    fig1.update_traces(textposition="inside", textinfo="percent+label")
    fig1.update_layout(showlegend=False, margin=dict(t=20, b=20, l=20, r=20))
    st.plotly_chart(fig1, use_container_width=True)

with col2:
    st.subheader("⭐ Rating Distribution by Cluster")
    rating_counts = cluster_df.groupby(["rating", "Cluster_Label"]).size().reset_index(name="Reviews")

    fig2 = px.bar(
        rating_counts,
        x="rating",
        y="Reviews",
        color="Cluster_Label",
        barmode="group",
        color_discrete_map=color_map,
        labels={"rating": "Rating", "Cluster_Label": "Segment"}
    )
    fig2.update_layout(margin=dict(t=20, b=20, l=20, r=20), legend_title_text="")
    st.plotly_chart(fig2, use_container_width=True)

# Row 2: Sentiment Distribution & Helpful Votes
col1, col2 = st.columns(2)

with col1:
    st.subheader("😊 Sentiment Across Clusters")
    sentiment_counts = cluster_df.groupby(["sentiment", "Cluster_Label"]).size().reset_index(name="Reviews")

    fig3 = px.bar(
        sentiment_counts,
        x="sentiment",
        y="Reviews",
        color="Cluster_Label",
        barmode="group",
        category_orders={"sentiment": ["Negative", "Neutral", "Positive"]},
        color_discrete_map=color_map,
        labels={"sentiment": "Sentiment", "Cluster_Label": "Segment"}
    )
    fig3.update_layout(margin=dict(t=20, b=20, l=20, r=20), legend_title_text="")
    st.plotly_chart(fig3, use_container_width=True)

with col2:
    st.subheader("👍 Average Helpful Votes")
    helpful_votes = cluster_df.groupby("Cluster_Label")["helpful_votes"].mean().round(2).reset_index()

    fig4 = px.bar(
        helpful_votes,
        x="Cluster_Label",
        y="helpful_votes",
        color="Cluster_Label",
        text="helpful_votes",
        color_discrete_map=color_map,
        labels={"Cluster_Label": "Segment", "helpful_votes": "Avg Helpful Votes"}
    )
    fig4.update_traces(textposition="outside")
    fig4.update_layout(showlegend=False, margin=dict(t=20, b=20, l=20, r=20))
    st.plotly_chart(fig4, use_container_width=True)

# Row 3: Review Year Trend & Verified Purchase
col1, col2 = st.columns(2)

with col1:
    st.subheader("📅 Clusters Across Review Years")
    year_cluster = cluster_df.groupby(["review_year", "Cluster_Label"]).size().reset_index(name="Reviews")

    fig5 = px.line(
        year_cluster,
        x="review_year",
        y="Reviews",
        color="Cluster_Label",
        markers=True,
        color_discrete_map=color_map,
        labels={"review_year": "Review Year", "Cluster_Label": "Segment"}
    )
    fig5.update_xaxes(dtick=1)
    fig5.update_layout(margin=dict(t=20, b=20, l=20, r=20), legend_title_text="")
    st.plotly_chart(fig5, use_container_width=True)

with col2:
    st.subheader("🛒 Verified Purchase by Cluster (%)")
    verified_pct = (
        pd.crosstab(cluster_df["Cluster_Label"], cluster_df["verified_purchase"], normalize="index") * 100
    ).round(1).reset_index().melt(id_vars="Cluster_Label", var_name="Verified", value_name="Percentage")
    verified_pct["Verified"] = verified_pct["Verified"].map({True: "Verified", False: "Not Verified"})

    fig6 = px.bar(
        verified_pct,
        x="Cluster_Label",
        y="Percentage",
        color="Verified",
        barmode="stack",
        text="Percentage",
        color_discrete_map={"Verified": "#14B8A6", "Not Verified": "#F97316"},
        labels={"Cluster_Label": "Segment"}
    )
    fig6.update_traces(texttemplate="%{text:.1f}%", textposition="inside")
    fig6.update_layout(margin=dict(t=20, b=20, l=20, r=20))
    st.plotly_chart(fig6, use_container_width=True)

# -----------------------------
# Section 2: Cluster Insights
# -----------------------------
st.subheader("💡 Cluster Insights")
st.write("The three customer segments are primarily differentiated by overall rating, feature ratings, sentiment, and review engagement—not by price.")

col1, col2, col3 = st.columns(3)

with col1:
    st.info(
        "### 🔵 Cluster 0\n"
        "**Moderately Satisfied Customers**\n\n"
        "• Average rating: **3.20**\n"
        "• Feature ratings: **2.64 – 2.66**\n"
        "• Mixed sentiment\n"
        "• Avg helpful votes: **3.88**"
    )

with col2:
    st.error(
        "### 🔴 Cluster 1\n"
        "**Dissatisfied Customers**\n\n"
        "• Average rating: **1.75**\n"
        "• Feature ratings: **1.49 – 1.50**\n"
        "• Mostly negative sentiment\n"
        "• Avg helpful votes: **1.96**"
    )

with col3:
    st.success(
        "### 🟢 Cluster 2\n"
        "**Highly Satisfied Customers**\n\n"
        "• Average rating: **4.36**\n"
        "• Feature ratings: **3.94 – 3.97**\n"
        "• Mostly positive sentiment\n"
        "• Avg helpful votes: **5.05**"
    )

# Row 4: Feature Satisfaction Comparison & Bubble Analysis
col1, col2 = st.columns(2)

with col1:
    st.subheader("📱 Customer Satisfaction by Feature")
    feature_cols = [
        "rating", "battery_life_rating", "camera_rating",
        "performance_rating", "design_rating", "display_rating"
    ]
    feature_names = {
        "rating": "Overall Rating",
        "battery_life_rating": "Battery",
        "camera_rating": "Camera",
        "performance_rating": "Performance",
        "design_rating": "Design",
        "display_rating": "Display"
    }
    sat_df = cluster_df.groupby("Cluster_Label")[feature_cols].mean().round(2).reset_index()
    sat_melted = sat_df.melt(id_vars="Cluster_Label", var_name="Feature", value_name="Average Score")
    sat_melted["Feature"] = sat_melted["Feature"].map(feature_names)

    fig7 = px.bar(
        sat_melted,
        x="Feature",
        y="Average Score",
        color="Cluster_Label",
        barmode="group",
        color_discrete_map=color_map,
        labels={"Cluster_Label": "Segment"}
    )
    fig7.update_layout(margin=dict(t=20, b=20, l=20, r=20), legend_title_text="")
    st.plotly_chart(fig7, use_container_width=True)

with col2:
    st.subheader("🫧 Cluster Bubble Analysis")
    bubble_data = cluster_df.groupby("Cluster_Label").agg(
        price_usd=("price_usd", "mean"),
        rating=("rating", "mean"),
        helpful_votes=("helpful_votes", "mean")
    ).round(2).reset_index()

    fig8 = px.scatter(
        bubble_data,
        x="price_usd",
        y="rating",
        size="helpful_votes",
        color="Cluster_Label",
        hover_name="Cluster_Label",
        size_max=55,
        color_discrete_map=color_map,
        labels={
            "price_usd": "Average Price (USD)",
            "rating": "Average Rating",
            "helpful_votes": "Avg Helpful Votes"
        }
    )
    fig8.update_layout(margin=dict(t=20, b=20, l=20, r=20), legend_title_text="")
    st.plotly_chart(fig8, use_container_width=True)

# -----------------------------
# Section 3: Product Recommendation
# -----------------------------
st.divider()
st.header("📱 Product Recommendation Engine")
st.write("Enter your preferred mobile brand, price, and rating to find the most similar smartphone models.")

@st.cache_resource
def build_recommender(df_prod):
    features = df_prod[["brand", "price_usd", "rating"]].copy()
    enc = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
    brand_enc = enc.fit_transform(features[["brand"]])
    b_cols = enc.get_feature_names_out(["brand"])

    encoded_df = pd.concat([
        features[["price_usd", "rating"]].reset_index(drop=True),
        pd.DataFrame(brand_enc, columns=b_cols)
    ], axis=1)

    scl = StandardScaler()
    X_rec = scl.fit_transform(encoded_df)
    return enc, b_cols, scl, X_rec

encoder, brand_columns, scaler, X_recommendation = build_recommender(product_data)

col1, col2, col3 = st.columns(3)

with col1:
    brand_list = sorted(product_data["brand"].unique())
    selected_brand = st.selectbox("🏷️ Select Brand", brand_list)

with col2:
    selected_price = st.number_input("💰 Enter Price (USD)", min_value=0.0, value=500.0, step=10.0)

with col3:
    selected_rating = st.slider("⭐ Select Rating", min_value=1.0, max_value=5.0, value=3.0, step=0.5)

if st.button("🔍 Get Recommendations", type="primary"):
    user_input = pd.DataFrame({
        "brand": [selected_brand],
        "price_usd": [selected_price],
        "rating": [selected_rating]
    })

    user_brand_df = pd.DataFrame(encoder.transform(user_input[["brand"]]), columns=brand_columns)
    user_encoded = pd.concat([
        user_input[["price_usd", "rating"]].reset_index(drop=True),
        user_brand_df.reset_index(drop=True)
    ], axis=1)

    user_scaled = scaler.transform(user_encoded)
    similarity_scores = cosine_similarity(user_scaled, X_recommendation)[0]
    top_indices = similarity_scores.argsort()[::-1][:5]

    # Build display columns safely (works with both old and new product_data.csv)
    cols_to_show = ["brand"]
    if "model" in product_data.columns:
        cols_to_show.append("model")
    cols_to_show.extend(["price_usd", "rating"])
    if "dominant_cluster" in product_data.columns:
        cols_to_show.append("dominant_cluster")

    recommendations = product_data.loc[top_indices, cols_to_show].copy()
    recommendations["similarity_score"] = similarity_scores[top_indices].round(3)
    recommendations = recommendations.reset_index(drop=True)

    st.subheader("🎯 Recommended Mobile Products")
    top_product = recommendations.iloc[0]
    model_text = f" {top_product['model']}" if "model" in recommendations.columns else " Mobile"

    st.success(
        f"🏆 Top Recommendation: **{top_product['brand']}{model_text}** — "
        f"${top_product['price_usd']:.2f} | ⭐ {top_product['rating']:.2f} | "
        f"Similarity: **{top_product['similarity_score']:.3f}**"
    )

    display_df = recommendations.copy()
    display_df["price_usd"] = display_df["price_usd"].round(2)
    display_df["rating"] = display_df["rating"].round(2)
    if "dominant_cluster" in display_df.columns:
        display_df["dominant_cluster"] = display_df["dominant_cluster"].map(cluster_label_map)

    rename_map = {
        "brand": "Brand",
        "model": "Model",
        "price_usd": "Price (USD)",
        "rating": "Avg Rating",
        "dominant_cluster": "Customer Segment",
        "similarity_score": "Similarity Score"
    }
    display_df = display_df.rename(columns=rename_map)

    st.dataframe(display_df, use_container_width=True, hide_index=True)

    # Interactive bar chart of Top 5 similarity scores
    y_col = "Model" if "Model" in display_df.columns else "Brand"
    fig_rec = px.bar(
        display_df,
        x="Similarity Score",
        y=y_col,
        orientation="h",
        color="Brand",
        text="Similarity Score",
        title="Top 5 Recommendations by Cosine Similarity"
    )
    fig_rec.update_layout(yaxis=dict(autorange="reversed"), margin=dict(t=40, b=20, l=20, r=20))
    st.plotly_chart(fig_rec, use_container_width=True)