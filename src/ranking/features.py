import pandas as pd
import numpy as np
import pickle
import faiss
import implicit
import sys
import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
sys.path.append('.')
from src.retrieval.dataset import load_and_encode


def build_features(top_k_retrieval=100):

    print("Loading data and models...")

    # Load train and val data
    train_data, val_data, user_enc, item_enc = load_and_encode(
        'data/processed/train_clean.csv'
    )

    # Load metadata
    metadata = pd.read_csv('data/processed/metadata_clean.csv')

    # Load original clean data for timestamps
    train_clean = pd.read_csv('data/processed/train_clean.csv')
    train_clean['timestamp'] = pd.to_datetime(train_clean['timestamp'])

    # Load ALS model
    als_model = implicit.cpu.als.AlternatingLeastSquares()
    als_model = als_model.load('data/processed/als_model.npz')

    # Load FAISS index
    index = faiss.read_index('data/processed/faiss_index.bin')

    print("Building item features...")

    # ── Item Features ─────────────────────────────────────
    item_idx_map = dict(
        zip(item_enc.classes_, range(len(item_enc.classes_)))
    )

    metadata['item_idx'] = metadata['parent_asin'].map(item_idx_map)
    metadata = metadata.dropna(subset=['item_idx'])
    metadata['item_idx'] = metadata['item_idx'].astype(int)

    # Extract main category from categories column
    def get_main_category(cat):
        if isinstance(cat, list) and len(cat) > 0:
            return str(cat[0])
        if isinstance(cat, str):
            try:
                import ast
                parsed = ast.literal_eval(cat)
                if isinstance(parsed, list) and len(parsed) > 0:
                    return str(parsed[0])
            except:
                pass
        return 'unknown'

    metadata['main_cat'] = metadata['categories'].apply(get_main_category)

    # Item popularity percentile
    metadata['popularity_percentile'] = (
        metadata['rating_number'].rank(pct=True)
    )

    # Log rating count
    metadata['log_rating_count'] = np.log1p(metadata['rating_number'])

    item_features = metadata[[
        'item_idx',
        'average_rating',
        'rating_number',
        'log_rating_count',
        'popularity_percentile',
        'main_cat'
    ]].set_index('item_idx')

    print("Building user features...")

    # ── User Features ─────────────────────────────────────

    # Add item_idx and category to train_data
    train_data['item_idx_mapped'] = train_data['item_idx']

    # Map item_idx back to parent_asin to get category
    idx_to_asin = dict(
        zip(range(len(item_enc.classes_)), item_enc.classes_)
    )
    train_data['parent_asin'] = train_data['item_idx'].map(idx_to_asin)
    train_data = train_data.merge(
        metadata[['item_idx', 'main_cat', 'average_rating']],
        left_on='item_idx',
        right_on='item_idx',
        how='left'
    )

    # User activity
    user_activity = train_data.groupby('user_idx').size().reset_index()
    user_activity.columns = ['user_idx', 'user_activity']

    # User average rating
    user_avg_rating = train_data.groupby(
        'user_idx'
    )['rating'].mean().reset_index()
    user_avg_rating.columns = ['user_idx', 'user_avg_rating']

    # User category affinity
    # For each user count interactions per category
    user_cat_counts = train_data.groupby(
        ['user_idx', 'main_cat']
    ).size().reset_index()
    user_cat_counts.columns = ['user_idx', 'main_cat', 'cat_count']

    # Total interactions per user
    user_total = train_data.groupby('user_idx').size().reset_index()
    user_total.columns = ['user_idx', 'total_count']

    user_cat_counts = user_cat_counts.merge(user_total, on='user_idx')
    user_cat_counts['cat_affinity'] = (
        user_cat_counts['cat_count'] / user_cat_counts['total_count']
    )

    # User's most purchased category
    user_top_cat = user_cat_counts.sort_values(
        'cat_affinity', ascending=False
    ).groupby('user_idx').first()[['main_cat']].reset_index()
    user_top_cat.columns = ['user_idx', 'top_category']

    # User most recent interaction timestamp
    train_clean_with_idx = train_clean.copy()
    train_clean_with_idx['user_idx'] = user_enc.transform(
        train_clean_with_idx['user_id']
    )
    user_last_seen = train_clean_with_idx.groupby(
        'user_idx'
    )['timestamp'].max().reset_index()
    user_last_seen.columns = ['user_idx', 'last_seen']

    # Combine user features
    user_features = user_activity \
        .merge(user_avg_rating, on='user_idx') \
        .merge(user_top_cat, on='user_idx', how='left') \
        .merge(user_last_seen, on='user_idx', how='left')
    user_features = user_features.set_index('user_idx')

    # Build user-category affinity lookup
    user_cat_affinity = user_cat_counts.set_index(['user_idx', 'main_cat'])

    print("Generating training pairs with FAISS retrieval...")

    # Reference date for recency calculation
    reference_date = pd.Timestamp('2022-01-01')

    rows = []
    user_factors = als_model.user_factors
    sample_users = train_data['user_idx'].unique()

    for i, user_idx in enumerate(sample_users):

        if i % 5000 == 0:
            print(f"  Processing user {i:,} / {len(sample_users):,}...")

        # Get user vector
        user_vec = user_factors[user_idx:user_idx+1].copy()
        faiss.normalize_L2(user_vec)

        # Retrieve top 100 candidates
        scores, item_indices = index.search(user_vec, top_k_retrieval)
        scores = scores[0]
        item_indices = item_indices[0]

        # Positive items
        positive_items = set(
            train_data[
                train_data['user_idx'] == user_idx
            ]['item_idx'].values
        )

        # Get user features
        if user_idx in user_features.index:
            u_activity     = user_features.loc[user_idx, 'user_activity']
            u_avg_rating   = user_features.loc[user_idx, 'user_avg_rating']
            u_top_cat      = user_features.loc[user_idx, 'top_category']
            u_last_seen    = user_features.loc[user_idx, 'last_seen']

            # Recency score — days since user last interacted
            if pd.notna(u_last_seen):
                days_since = (reference_date - u_last_seen).days
                recency_score = np.exp(-days_since / 365)
            else:
                recency_score = 0
        else:
            u_activity    = 0
            u_avg_rating  = 0
            u_top_cat     = 'unknown'
            recency_score = 0

        for rank, (item_idx, score) in enumerate(
            zip(item_indices, scores)
        ):
            if item_idx < 0:
                continue

            label = 1 if item_idx in positive_items else 0

            # Get item features
            if item_idx in item_features.index:
                avg_rating           = item_features.loc[item_idx, 'average_rating']
                log_rating_count     = item_features.loc[item_idx, 'log_rating_count']
                popularity_pct       = item_features.loc[item_idx, 'popularity_percentile']
                item_cat             = item_features.loc[item_idx, 'main_cat']
            else:
                avg_rating       = 0
                log_rating_count = 0
                popularity_pct   = 0
                item_cat         = 'unknown'

            # Category match — does item match user's top category?
            cat_match = 1 if item_cat == u_top_cat else 0

            # Category affinity score
            try:
                cat_aff = user_cat_affinity.loc[
                    (user_idx, item_cat), 'cat_affinity'
                ]
            except KeyError:
                cat_aff = 0

            # Rating deviation
            # Is this item rated higher than user usually rates?
            rating_deviation = avg_rating - u_avg_rating

            rows.append({
                'user_idx':           user_idx,
                'item_idx':           item_idx,
                'label':              label,
                'retrieval_score':    score,
                'retrieval_rank':     rank,
                'avg_rating':         avg_rating,
                'log_rating_count':   log_rating_count,
                'popularity_pct':     popularity_pct,
                'user_activity':      u_activity,
                'user_avg_rating':    u_avg_rating,
                'recency_score':      recency_score,
                'cat_match':          cat_match,
                'cat_affinity':       cat_aff,
                'rating_deviation':   rating_deviation
            })

    df = pd.DataFrame(rows)

    print(f"\nFeature dataset stats:")
    print(f"Total rows:     {len(df):,}")
    print(f"Positive pairs: {df['label'].sum():,}")
    print(f"Negative pairs: {(df['label']==0).sum():,}")
    print(f"Positive rate:  {df['label'].mean():.2%}")

    # Save
    os.makedirs('data/processed', exist_ok=True)
    df.to_csv('data/processed/ranking_features.csv', index=False)
    print("\nSaved ranking_features.csv")

    return df


if __name__ == "__main__":
    df = build_features(top_k_retrieval=100)
    print("\nSample:")
    print(df.head())