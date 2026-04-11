import pandas as pd
import numpy as np
import faiss
import os
import sys
sys.path.append('.')


def generate_embeddings():
    """
    Convert product descriptions into vectors using
    Sentence Transformers and store in a FAISS index.

    This solves the cold start problem:
    - New items with zero reviews can still be recommended
    - We find similar items based on description meaning
    """

    print("Loading metadata...")
    metadata = pd.read_csv('data/processed/metadata_clean.csv')

    print(f"Products to embed: {len(metadata):,}")

    # ── Load Sentence Transformer ──────────────────────────
    # all-MiniLM-L6-v2 is a small but powerful model
    # - Fast: embeds thousands of texts in seconds
    # - Good quality: captures semantic meaning well
    # - Output: 384-dimensional vectors
    print("\nLoading Sentence Transformer model...")
    print("(This may take a minute on first run — downloading model)")

    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer('all-MiniLM-L6-v2')

    # ── Generate Embeddings ────────────────────────────────
    print("\nGenerating embeddings for all products...")
    print("This converts each product description into a 384d vector")

    # The text column we built in Phase 1
    # Contains: title + description + features combined
    texts = metadata['text'].fillna('').tolist()

    # batch_size=64 means process 64 products at a time
    # show_progress_bar shows a progress bar
    embeddings = model.encode(
        texts,
        batch_size=64,
        show_progress_bar=True,
        convert_to_numpy=True
    )

    print(f"\nEmbeddings shape: {embeddings.shape}")
    # Should be: (24135, 384)
    # 24135 products, each with 384 numbers

    # ── Build FAISS Index ──────────────────────────────────
    print("\nBuilding FAISS index for content-based search...")

    # Normalize for cosine similarity
    faiss.normalize_L2(embeddings)

    # Build index
    embedding_dim = embeddings.shape[1]  # 384
    index = faiss.IndexFlatIP(embedding_dim)
    index.add(embeddings)

    print(f"FAISS index built with {index.ntotal:,} products")

    # ── Save everything ────────────────────────────────────
    os.makedirs('data/processed', exist_ok=True)

    # Save embeddings as numpy array
    np.save('data/processed/content_embeddings.npy', embeddings)

    # Save FAISS index
    faiss.write_index(
        index,
        'data/processed/content_faiss_index.bin'
    )

    # Save product list in same order as embeddings
    metadata[['parent_asin', 'title', 'text']].to_csv(
        'data/processed/embedded_products.csv',
        index=False
    )

    print("\nSaved:")
    print("  content_embeddings.npy     ← raw embeddings")
    print("  content_faiss_index.bin    ← searchable FAISS index")
    print("  embedded_products.csv      ← product list")

    # ── Quick Test ─────────────────────────────────────────
    print("\nQuick test — find products similar to index 0:")
    print(f"Query product: {metadata['title'].iloc[0][:60]}")

    query_vec = embeddings[0:1].copy()
    distances, indices = index.search(query_vec, 5)

    print("\nTop 5 similar products:")
    for rank, (idx, dist) in enumerate(
        zip(indices[0], distances[0])
    ):
        title = metadata['title'].iloc[idx][:50]
        print(f"  {rank+1}. [{dist:.3f}] {title}")

    return embeddings, index


if __name__ == "__main__":
    embeddings, index = generate_embeddings()