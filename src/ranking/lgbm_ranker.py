import pandas as pd
import numpy as np
import lightgbm as lgb
import pickle
import os
import sys
sys.path.append('.')
from src.retrieval.dataset import load_and_encode


def train_ranker():

    print("Loading feature dataset...")
    df = pd.read_csv('data/processed/ranking_features.csv')

    # ── Feature columns ───────────────────────────────────
    feature_cols = [
        'retrieval_score',
        'retrieval_rank',
        'avg_rating',
        'log_rating_count',
        'popularity_pct',
        'user_activity',
        'user_avg_rating',
        'recency_score',
        'cat_match',
        'cat_affinity',
        'rating_deviation'
    ]

    # ── Train/Val split ───────────────────────────────────
    # Use 80% of users for training, 20% for validation
    all_users = df['user_idx'].unique()
    np.random.seed(42)
    np.random.shuffle(all_users)

    split = int(0.8 * len(all_users))
    train_users = all_users[:split]
    val_users = all_users[split:]

    train_df = df[df['user_idx'].isin(train_users)].copy()
    val_df = df[df['user_idx'].isin(val_users)].copy()

    print(f"Train users: {len(train_users):,}")
    print(f"Val users:   {len(val_users):,}")

    # ── Prepare data for LightGBM ranker ─────────────────
    # LightGBM ranker needs:
    # - X: feature matrix
    # - y: labels (0 or 1)
    # - group: how many rows belong to each user
    #          this tells LightGBM to rank WITHIN each user
    #          not across all users

    X_train = train_df[feature_cols].values
    y_train = train_df['label'].values
    # Group = number of candidates per user
    # Every user has exactly 100 candidates
    group_train = train_df.groupby('user_idx').size().values

    X_val = val_df[feature_cols].values
    y_val = val_df['label'].values
    group_val = val_df.groupby('user_idx').size().values

    print(f"\nTrain shape: {X_train.shape}")
    print(f"Val shape:   {X_val.shape}")

    # ── Train LightGBM Ranker ─────────────────────────────
    print("\nTraining LightGBM ranker...")

    train_data = lgb.Dataset(
        X_train,
        label=y_train,
        group=group_train,
        feature_name=feature_cols
    )

    val_data = lgb.Dataset(
        X_val,
        label=y_val,
        group=group_val,
        feature_name=feature_cols,
        reference=train_data
    )

    params = {
        'objective':      'lambdarank',  # ranking objective
        'metric':         'ndcg',        # evaluate with NDCG
        'ndcg_eval_at':   [10],          # NDCG@10
        'learning_rate':  0.05,
        'num_leaves':     31,
        'min_data_in_leaf': 20,
        'verbose':        -1             # suppress warnings
    }

    callbacks = [
        lgb.early_stopping(stopping_rounds=10, verbose=True),
        lgb.log_evaluation(period=10)
    ]

    model = lgb.train(
        params,
        train_data,
        num_boost_round=200,
        valid_sets=[val_data],
        callbacks=callbacks
    )

    # ── Evaluate ──────────────────────────────────────────
    print("\nEvaluating...")
    val_df = val_df.copy()
    val_df['predicted_score'] = model.predict(X_val)

    # Calculate Hit Rate@10
    hits = 0
    total = 0

    for user_idx, group in val_df.groupby('user_idx'):
        # Sort by predicted score descending
        group = group.sort_values('predicted_score', ascending=False)

        # Get top 10 items
        top_10 = group.head(10)['item_idx'].values

        # Get items user actually liked
        positive_items = group[group['label'] == 1]['item_idx'].values

        # Check if any positive item is in top 10
        if len(positive_items) > 0:
            if any(item in top_10 for item in positive_items):
                hits += 1
            total += 1

    hit_rate = hits / total if total > 0 else 0
    print(f"Hit Rate@10: {hit_rate:.4f}")

    # ── Feature Importance ────────────────────────────────
    print("\nFeature Importance:")
    importance = pd.DataFrame({
        'feature': feature_cols,
        'importance': model.feature_importance(importance_type='gain')
    }).sort_values('importance', ascending=False)
    print(importance.to_string(index=False))

    # ── Save model ────────────────────────────────────────
    os.makedirs('data/processed', exist_ok=True)
    model.save_model('data/processed/lgbm_ranker.txt')
    print("\nModel saved to data/processed/lgbm_ranker.txt")

    return model


if __name__ == "__main__":
    train_ranker()