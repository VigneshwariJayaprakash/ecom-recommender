import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
import pickle
import os

def load_and_encode(train_path):
    # Load data
    train = pd.read_csv(train_path)
    train['timestamp'] = pd.to_datetime(train['timestamp'])

    # Sort by user and timestamp
    train = train.sort_values(['user_id', 'timestamp']).reset_index(drop=True)

    # Leave-one-out split
    # For each user, their LAST interaction is the test item
    # Everything before is training
    train['rank'] = train.groupby('user_id')['timestamp'].rank(
        method='first', ascending=False
    )

    # Last interaction per user = validation
    val = train[train['rank'] == 1].copy()

    # Everything else = training
    train_data = train[train['rank'] > 1].copy()

    # Encode user and item IDs
    user_encoder = LabelEncoder()
    item_encoder = LabelEncoder()

    user_encoder.fit(train['user_id'])
    item_encoder.fit(train['parent_asin'])

    train_data['user_idx'] = user_encoder.transform(train_data['user_id'])
    train_data['item_idx'] = item_encoder.transform(train_data['parent_asin'])

    val['user_idx'] = user_encoder.transform(val['user_id'])
    val['item_idx'] = item_encoder.transform(val['parent_asin'])

    # Save encoders
    os.makedirs('data/processed', exist_ok=True)
    with open('data/processed/user_encoder.pkl', 'wb') as f:
        pickle.dump(user_encoder, f)
    with open('data/processed/item_encoder.pkl', 'wb') as f:
        pickle.dump(item_encoder, f)

    print(f"Train interactions: {len(train_data):,}")
    print(f"Val interactions:   {len(val):,}")
    print(f"Users:              {len(user_encoder.classes_):,}")
    print(f"Items:              {len(item_encoder.classes_):,}")

    return train_data, val, user_encoder, item_encoder

if __name__ == "__main__":
    train, val, user_enc, item_enc = load_and_encode(
        'data/processed/train_clean.csv'
    )
    print("\nSample train:")
    print(train[['user_id', 'parent_asin', 'user_idx', 'item_idx']].head())
    print("\nSample val:")
    print(val[['user_id', 'parent_asin', 'user_idx', 'item_idx']].head())