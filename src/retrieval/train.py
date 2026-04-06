import pandas as pd
import numpy as np
import pickle
import os
import sys
sys.path.append('.')
from scipy.sparse import csr_matrix
import implicit
from src.retrieval.dataset import load_and_encode


# ── Build Sparse Matrix ───────────────────────────────────
def build_sparse_matrix(df, num_users, num_items):
    """
    Convert interactions dataframe into a sparse matrix
    
    Sparse matrix looks like:
              Item0  Item1  Item2 ...
    User0  [   1      0      0   ]
    User1  [   0      1      1   ]
    User2  [   1      0      1   ]
    
    1 = interacted, 0 = not interacted
    Most values are 0 (sparse)
    """
    rows = df['user_idx'].values   # user indices
    cols = df['item_idx'].values   # item indices
    data = np.ones(len(df))        # all interactions = 1

    matrix = csr_matrix(
        (data, (rows, cols)),
        shape=(num_users, num_items)
    )
    return matrix


# ── Evaluation ────────────────────────────────────────────
def evaluate(model, user_item_matrix, val_df, num_items, k=10):
    hits = 0
    total = 0

    for _, row in val_df.iterrows():
        user_idx = int(row['user_idx'])
        true_item = int(row['item_idx'])

        # Pass single row of user matrix
        user_row = user_item_matrix[user_idx]

        item_ids, scores = model.recommend(
            user_idx,
            user_row,
            N=k,
            filter_already_liked_items=True
        )

        if true_item in item_ids:
            hits += 1
        total += 1

    return hits / total


# ── Training ──────────────────────────────────────────────
def train():

    # Load and prepare data
    train_data, val_data, user_enc, item_enc = load_and_encode(
        'data/processed/train_clean.csv'
    )

    num_users = len(user_enc.classes_)
    num_items = len(item_enc.classes_)

    print(f"Training Matrix Factorization Model")
    print(f"Users: {num_users:,} | Items: {num_items:,}")
    print(f"Train interactions: {len(train_data):,}")
    print("-" * 50)

    # Build sparse matrix
    user_item_matrix = build_sparse_matrix(train_data, num_users, num_items)

    # Train ALS model
    # ALS = Alternating Least Squares
    # Industry standard for implicit feedback recommendation
    model = implicit.als.AlternatingLeastSquares(
        factors=64,          # embedding dimension
        iterations=20,       # number of training iterations
        regularization=0.1,  # prevents overfitting
        alpha=40,            # confidence scaling for implicit feedback
        random_state=42
    )

    print("Training ALS model...")
    model.fit(user_item_matrix)
    print("Training complete.")

    # Evaluate
    print("\nEvaluating...")
    hit_rate = evaluate(model, user_item_matrix, val_data, num_items, k=10)
    print(f"Hit Rate@10: {hit_rate:.4f}")

    hit_rate_50 = evaluate(model, user_item_matrix, val_data, num_items, k=50)
    print(f"Hit Rate@50: {hit_rate_50:.4f}")

    hit_rate_100 = evaluate(model, user_item_matrix, val_data, num_items, k=100)
    print(f"Hit Rate@100: {hit_rate_100:.4f}")

    # Save model and matrix
    os.makedirs('data/processed', exist_ok=True)
    model.save('data/processed/als_model')

    with open('data/processed/user_item_matrix.pkl', 'wb') as f:
        pickle.dump(user_item_matrix, f)

    print("\nModel saved.")
    return model, user_enc, item_enc


if __name__ == "__main__":
    train()