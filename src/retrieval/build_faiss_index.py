import numpy as np
import faiss
import pickle
import os
import sys
sys.path.append('.')
import implicit
from src.retrieval.dataset import load_and_encode
from scipy.sparse import csr_matrix


def build_faiss_index():

    # Load trained ALS model
    print("Loading ALS model...")
    model = implicit.cpu.als.AlternatingLeastSquares()
    model = model.load('data/processed/als_model.npz')

    # Get item embeddings from trained model
    # These are the vectors the model learned for each product
    item_factors = model.item_factors
    print(f"Item embeddings shape: {item_factors.shape}")
    # Should be: (24135, 64) — 24135 products, 64 dimensions each

    # Normalize embeddings
    # This makes dot product = cosine similarity
    faiss.normalize_L2(item_factors)

    # Build FAISS index
    # IndexFlatIP = Inner Product (dot product) search
    embedding_dim = item_factors.shape[1]
    index = faiss.IndexFlatIP(embedding_dim)

    # Add all item vectors to the index
    index.add(item_factors)
    print(f"FAISS index built with {index.ntotal} items")

    # Save FAISS index
    os.makedirs('data/processed', exist_ok=True)
    faiss.write_index(index, 'data/processed/faiss_index.bin')
    print("FAISS index saved.")

    # Quick test — retrieve top 10 items for first user
    print("\nQuick test — top 10 items for user 0:")
    user_factors = model.user_factors
    user_vec = user_factors[0:1]
    faiss.normalize_L2(user_vec)

    distances, indices = index.search(user_vec, 10)
    print(f"Top 10 item indices: {indices[0]}")
    print(f"Similarity scores:   {distances[0].round(3)}")


if __name__ == "__main__":
    build_faiss_index()