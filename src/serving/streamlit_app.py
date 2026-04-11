import streamlit as st
import requests
import pandas as pd

# ── Page Config ───────────────────────────────────────────
st.set_page_config(
    page_title="E-Commerce Recommender",
    page_icon="🛍️",
    layout="wide"
)

API_URL = "http://127.0.0.1:8001"

# ── Header ────────────────────────────────────────────────
st.title("🛍️ E-Commerce Recommender System")
st.markdown("""
*Two-stage recommendation pipeline: ALS Retrieval → LightGBM Ranking*
""")

st.divider()

# ── Sidebar ───────────────────────────────────────────────
st.sidebar.title("Navigation")
page = st.sidebar.radio(
    "Choose a page:",
    [
        "🎯 Get Recommendations",
        "🔍 Similar Products",
        "🔥 Popular Products",
        "📊 System Info"
    ]
)

# ── Page 1 — Get Recommendations ─────────────────────────
if page == "🎯 Get Recommendations":
    st.header("🎯 Get Recommendations")

    st.markdown("""
    Enter a User ID to get personalized recommendations.
    If the user is new the system will use the cold start pipeline.
    """)

    # Sample user IDs for demo
    sample_users = [
        "AGKHLEW2SOWHNMFQIJGBECAF7INQ",
        "AFZUK3MTBIBEDQOPAK3OATUOUKLA",
        "AFKNVFEXRGUGJAGMENCOWLVDYVCQ",
        "NEW_USER_123"
    ]

    col1, col2 = st.columns([3, 1])

    with col1:
        user_id = st.text_input(
            "Enter User ID:",
            value=sample_users[0],
            placeholder="Enter user ID or type NEW_USER_123 for cold start"
        )

    with col2:
        k = st.number_input(
            "Number of recommendations:",
            min_value=1,
            max_value=20,
            value=10
        )

    # Sample user buttons
    st.markdown("**Quick select sample users:**")
    cols = st.columns(4)
    for i, uid in enumerate(sample_users):
        with cols[i]:
            label = uid[:20] + "..." if len(uid) > 20 else uid
            if st.button(label, key=f"user_{i}"):
                user_id = uid

    if st.button("🚀 Get Recommendations", type="primary"):
        with st.spinner("Fetching recommendations..."):
            try:
                response = requests.get(
                    f"{API_URL}/recommend/{user_id}",
                    params={"k": k}
                )
                data = response.json()

                # Show pipeline info
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Pipeline", data['pipeline_used'].split("→")[0].strip())
                with col2:
                    st.metric("Latency", f"{data['latency_ms']} ms")
                with col3:
                    st.metric("Recommendations", len(data['recommendations']))

                st.divider()

                # Show pipeline badge
                pipeline = data['pipeline_used']
                if 'Cold Start' in pipeline:
                    st.warning(f"🆕 Cold Start Pipeline: {pipeline}")
                else:
                    st.success(f"✅ Collaborative Pipeline: {pipeline}")

                st.subheader("Top Recommendations")

                # Display recommendations
                for i, rec in enumerate(data['recommendations']):
                    with st.expander(
                        f"#{i+1} — {rec['title'][:70]}",
                        expanded=i < 3
                    ):
                        col1, col2, col3, col4 = st.columns(4)
                        with col1:
                            st.metric("Score", round(rec['score'], 4))
                        with col2:
                            st.metric("Avg Rating", rec['avg_rating'])
                        with col3:
                            st.metric("Rating Count", rec['rating_count'])
                        with col4:
                            rec_type = rec['recommendation_type']
                            if rec_type == 'cold_start':
                                st.metric("Type", "🆕 Cold Start")
                            else:
                                st.metric("Type", "🤝 Collaborative")

                        st.caption(f"ASIN: {rec['parent_asin']}")

            except Exception as e:
                st.error(f"Error connecting to API: {e}")
                st.info("Make sure the API is running on port 8001")

# ── Page 2 — Similar Products ─────────────────────────────
elif page == "🔍 Similar Products":
    st.header("🔍 Similar Products")

    st.markdown("""
    Find products similar to a given item using
    **Sentence Transformer embeddings** (content-based cold start).
    """)

    item_idx = st.number_input(
        "Enter Item Index (0 to 24134):",
        min_value=0,
        max_value=24134,
        value=0
    )

    k = st.number_input(
        "Number of similar items:",
        min_value=1,
        max_value=20,
        value=5
    )

    if st.button("🔍 Find Similar Products", type="primary"):
        with st.spinner("Finding similar products..."):
            try:
                response = requests.get(
                    f"{API_URL}/similar/{item_idx}",
                    params={"k": k}
                )
                data = response.json()

                st.success(f"Query: **{data['query_title']}**")
                st.caption(f"Latency: {data['latency_ms']} ms")

                st.subheader("Similar Products")

                for i, item in enumerate(data['similar_items']):
                    with st.expander(
                        f"#{i+1} — {item['title'][:70]}",
                        expanded=i < 3
                    ):
                        col1, col2, col3 = st.columns(3)
                        with col1:
                            st.metric(
                                "Similarity",
                                round(item['similarity'], 3)
                            )
                        with col2:
                            st.metric("Avg Rating", item['avg_rating'])
                        with col3:
                            st.metric(
                                "Rating Count",
                                item['rating_count']
                            )
                        st.caption(f"ASIN: {item['parent_asin']}")

            except Exception as e:
                st.error(f"Error: {e}")

# ── Page 3 — Popular Products ─────────────────────────────
elif page == "🔥 Popular Products":
    st.header("🔥 Popular Products")

    st.markdown("""
    Most popular products — used as fallback for
    brand new users with zero interaction history.
    """)

    k = st.number_input(
        "Number of products:",
        min_value=1,
        max_value=20,
        value=10
    )

    if st.button("🔥 Show Popular Products", type="primary"):
        with st.spinner("Loading popular products..."):
            try:
                response = requests.get(
                    f"{API_URL}/popular",
                    params={"k": k}
                )
                data = response.json()

                # Show as table
                df = pd.DataFrame(data['popular_items'])
                df = df[[
                    'title',
                    'avg_rating',
                    'rating_count',
                    'parent_asin'
                ]]
                df.columns = [
                    'Product Title',
                    'Avg Rating',
                    'Rating Count',
                    'ASIN'
                ]
                df.index = range(1, len(df) + 1)

                st.dataframe(df, use_container_width=True)

            except Exception as e:
                st.error(f"Error: {e}")

# ── Page 4 — System Info ──────────────────────────────────
elif page == "📊 System Info":
    st.header("📊 System Info")

    try:
        response = requests.get(f"{API_URL}/health")
        data = response.json()

        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Status", "🟢 Healthy")
        with col2:
            st.metric("Total Users", f"{data['total_users']:,}")
        with col3:
            st.metric("Total Items", f"{data['total_items']:,}")

    except:
        st.error("API not reachable")

    st.divider()
    st.subheader("Pipeline Architecture")

    st.markdown("""""")

    st.subheader("Dataset Stats")

    stats = {
        "Total Reviews": "701,528",
        "Unique Users": "631,986",
        "Unique Products": "112,565",
        "Matrix Sparsity": "99.999%",
        "Cold Start Users": "98.6%",
        "Cold Start Items": "75.5%",
        "Training Interactions": "49,179",
        "Date Range": "2000 - 2023"
    }

    col1, col2 = st.columns(2)
    items = list(stats.items())
    for i, (key, val) in enumerate(items):
        with col1 if i % 2 == 0 else col2:
            st.metric(key, val)

    st.divider()
    st.subheader("Model Performance")

    perf = {
        "Hit Rate@10 (Retrieval)": "1.3%",
        "Hit Rate@50 (Retrieval)": "2.1%",
        "Hit Rate@100 (Retrieval)": "3.0%",
        "NDCG@10 (Ranker)": "0.975"
    }

    for key, val in perf.items():
        st.metric(key, val)