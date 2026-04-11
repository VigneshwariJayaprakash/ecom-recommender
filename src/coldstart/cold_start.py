import pandas as pd
import numpy as np
import faiss
import pickle
import os
import sys
sys.path.append('.')


class ColdStartHandler:
    """
    Handles two cold start scenarios:

    1. Cold Start Item:
       New product with zero reviews
       → Find similar products using content embeddings

    2. Cold Start User:
       New user with zero or one interaction
       → Recommend popular items in their category
       → Or find similar users based on first interaction
    """

    def __init__(self):
        print("Loading cold start handler...")

        # Load content FAISS index
        self.content_index = faiss.read_index(
            'data/processed/content_faiss_index.bin'
        )

        # Load content embeddings
        self.embeddings = np.load(
            'data/processed/content_embeddings.npy'
        )

        # Load product list
        self.products = pd.read_csv(
            'data/processed/embedded_products.csv'
        )

        # Load metadata for popularity features
        self.metadata = pd.read_csv(
            'data/processed/metadata_clean.csv'
        )

        # Load item encoder
        with open('data/processed/item_encoder.pkl', 'rb') as f:
            self.item_encoder = pickle.load(f)

        print(f"Loaded {len(self.products):,} products")
        print(f"Content index: {self.content_index.ntotal:,} vectors")

    def similar_items(self, item_idx, k=10):
        """
        Find k most similar items to a given item
        using content embeddings.

        Used when:
        - Item is new and has no purchase history
        - We want to find similar products to recommend
        """
        # Get embedding for this item
        query_vec = self.embeddings[item_idx:item_idx+1].copy()
        faiss.normalize_L2(query_vec)

        # Search for similar items
        # k+1 because the item itself will be #1
        distances, indices = self.content_index.search(query_vec, k+1)

        # Remove the query item itself from results
        results = []
        for idx, dist in zip(indices[0], distances[0]):
            if idx != item_idx:
                results.append({
                    'item_idx': idx,
                    'similarity': dist,
                    'title': self.products['title'].iloc[idx][:60]
                })

        return results[:k]

    def recommend_for_new_user(self, first_item_idx=None, k=10):
        """
        Recommend items for a brand new user.

        Strategy:
        1. If user interacted with one item → find similar items
        2. If user has zero interactions → recommend popular items
        """
        if first_item_idx is not None:
            # Strategy 1: User clicked/bought one item
            # Find similar items based on content
            print(f"Cold start user — using first interaction as signal")
            similar = self.similar_items(first_item_idx, k=k)
            return similar
        else:
            # Strategy 2: Completely new user
            # Recommend most popular items
            print(f"Cold start user — no interactions, using popularity")
            popular = self.metadata.nlargest(k, 'rating_number')
            results = []
            for _, row in popular.iterrows():
                if row['parent_asin'] in self.item_encoder.classes_:
                    item_idx = self.item_encoder.transform(
                        [row['parent_asin']]
                    )[0]
                    results.append({
                        'item_idx': item_idx,
                        'similarity': row['rating_number'],
                        'title': row['title'][:60]
                    })
            return results[:k]

    def is_cold_start_item(self, item_idx, min_interactions=5):
        """
        Check if an item is a cold start item
        (fewer than min_interactions reviews)
        """
        metadata = self.metadata.copy()
        item_encoder = self.item_encoder

        if item_idx >= len(item_encoder.classes_):
            return True

        asin = item_encoder.classes_[item_idx]
        item_meta = metadata[metadata['parent_asin'] == asin]

        if len(item_meta) == 0:
            return True

        return item_meta['rating_number'].values[0] < min_interactions


def test_cold_start():
    """
    Test the cold start handler with real examples
    """
    handler = ColdStartHandler()

    print("\n" + "="*60)
    print("TEST 1 — Similar items for item 0")
    print("="*60)
    query_title = handler.products['title'].iloc[0][:60]
    print(f"Query item: {query_title}")
    print("\nSimilar items:")
    similar = handler.similar_items(item_idx=0, k=5)
    for i, item in enumerate(similar):
        print(f"  {i+1}. [{item['similarity']:.3f}] {item['title']}")

    print("\n" + "="*60)
    print("TEST 2 — New user with one interaction (item 0)")
    print("="*60)
    recs = handler.recommend_for_new_user(first_item_idx=0, k=5)
    print("Recommendations:")
    for i, item in enumerate(recs):
        print(f"  {i+1}. [{item['similarity']:.3f}] {item['title']}")

    print("\n" + "="*60)
    print("TEST 3 — Brand new user with zero interactions")
    print("="*60)
    recs = handler.recommend_for_new_user(first_item_idx=None, k=5)
    print("Popular item recommendations:")
    for i, item in enumerate(recs):
        print(f"  {i+1}. {item['title']}")


if __name__ == "__main__":
    test_cold_start()