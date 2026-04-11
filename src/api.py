import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'

import sys
sys.path.append('.')

import numpy as np
import pandas as pd
import faiss
import pickle
import implicit
import time

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional
import lightgbm as lgb

# ── Initialize FastAPI ────────────────────────────────────
app = FastAPI(
    title="E-Commerce Recommender API",
    description="Two-stage recommendation system with cold start handling",
    version="1.0.0"
)

# Allow Streamlit to call this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"]
)

# ── Response Models ───────────────────────────────────────
class RecommendationItem(BaseModel):
    item_idx: int
    parent_asin: str
    title: str
    score: float
    avg_rating: float
    rating_count: int
    recommendation_type: str  # 'collaborative' or 'cold_start'

class RecommendationResponse(BaseModel):
    user_id: str
    recommendations: List[RecommendationItem]
    pipeline_used: str
    latency_ms: float

# ── Load All Models at Startup ────────────────────────────
print("Loading models...")

# ALS retrieval model
als_model = implicit.cpu.als.AlternatingLeastSquares()
als_model = als_model.load('data/processed/als_model.npz')

# FAISS collaborative index
collab_index = faiss.read_index('data/processed/faiss_index.bin')

# FAISS content index
content_index = faiss.read_index(
    'data/processed/content_faiss_index.bin'
)

# Content embeddings
content_embeddings = np.load(
    'data/processed/content_embeddings.npy'
)

# LightGBM ranker
lgbm_model = lgb.Booster(
    model_file='data/processed/lgbm_ranker.txt'
)

# Encoders
with open('data/processed/user_encoder.pkl', 'rb') as f:
    user_encoder = pickle.load(f)
with open('data/processed/item_encoder.pkl', 'rb') as f:
    item_encoder = pickle.load(f)

# User-item matrix for ALS
with open('data/processed/user_item_matrix.pkl', 'rb') as f:
    user_item_matrix = pickle.load(f)

# Metadata
metadata = pd.read_csv('data/processed/metadata_clean.csv')
metadata_lookup = metadata.set_index('parent_asin')

# Embedded products list
embedded_products = pd.read_csv(
    'data/processed/embedded_products.csv'
)

print("All models loaded successfully.")

# ── Helper Functions ──────────────────────────────────────

def get_item_details(item_idx: int) -> dict:
    """Get product details for a given item index"""
    try:
        asin = item_encoder.classes_[item_idx]
        if asin in metadata_lookup.index:
            row = metadata_lookup.loc[asin]
            return {
                'parent_asin': asin,
                'title': str(row['title'])[:80],
                'avg_rating': float(row['average_rating']),
                'rating_count': int(row['rating_number'])
            }
    except:
        pass
    return {
        'parent_asin': 'unknown',
        'title': f'Product {item_idx}',
        'avg_rating': 0.0,
        'rating_count': 0
    }


def rank_candidates(
    user_idx: int,
    candidate_item_indices: list,
    candidate_scores: list
) -> list:
    """
    Re-rank candidates using LightGBM
    Returns sorted list of (item_idx, score) tuples
    """
    if len(candidate_item_indices) == 0:
        return []

    # Build features for each candidate
    rows = []
    for rank, (item_idx, score) in enumerate(
        zip(candidate_item_indices, candidate_scores)
    ):
        try:
            asin = item_encoder.classes_[item_idx]
            if asin in metadata_lookup.index:
                meta = metadata_lookup.loc[asin]
                avg_rating = float(meta['average_rating'])
                log_rating_count = np.log1p(
                    float(meta['rating_number'])
                )
                popularity_pct = float(
                    meta['rating_number']
                ) / metadata['rating_number'].max()
            else:
                avg_rating = 0
                log_rating_count = 0
                popularity_pct = 0
        except:
            avg_rating = 0
            log_rating_count = 0
            popularity_pct = 0

        rows.append([
            score,           # retrieval_score
            rank,            # retrieval_rank
            avg_rating,      # avg_rating
            log_rating_count, # log_rating_count
            popularity_pct,  # popularity_pct
            1,               # user_activity (default)
            4.0,             # user_avg_rating (default)
            0.5,             # recency_score (default)
            0,               # cat_match (default)
            0,               # cat_affinity (default)
            0                # rating_deviation (default)
        ])

    features = np.array(rows, dtype=np.float32)
    lgbm_scores = lgbm_model.predict(features)

    # Sort by LightGBM score
    ranked = sorted(
        zip(candidate_item_indices, lgbm_scores),
        key=lambda x: x[1],
        reverse=True
    )
    return ranked


# ── API Endpoints ─────────────────────────────────────────

@app.get("/")
def root():
    return {
        "message": "E-Commerce Recommender API",
        "endpoints": [
            "/recommend/{user_id}",
            "/similar/{item_idx}",
            "/popular",
            "/health"
        ]
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "models_loaded": True,
        "total_users": len(user_encoder.classes_),
        "total_items": len(item_encoder.classes_)
    }


@app.get("/recommend/{user_id}", response_model=RecommendationResponse)
def recommend(user_id: str, k: int = 10):
    """
    Get top-k recommendations for a user.

    If user is known → ALS retrieval + LightGBM ranking
    If user is new   → Cold start (popular items)
    """
    start_time = time.time()

    # Check if user is known
    if user_id in user_encoder.classes_:
        # ── Collaborative Filtering Pipeline ──────────────
        user_idx = user_encoder.transform([user_id])[0]
        user_vec = als_model.user_factors[user_idx:user_idx+1].copy()
        faiss.normalize_L2(user_vec)

        # Retrieve top 100 candidates
        scores, item_indices = collab_index.search(user_vec, 100)
        scores = scores[0].tolist()
        item_indices = item_indices[0].tolist()

        # Re-rank with LightGBM
        ranked = rank_candidates(user_idx, item_indices, scores)
        top_k = ranked[:k]

        recommendations = []
        for item_idx, score in top_k:
            details = get_item_details(item_idx)
            recommendations.append(RecommendationItem(
                item_idx=item_idx,
                parent_asin=details['parent_asin'],
                title=details['title'],
                score=round(float(score), 4),
                avg_rating=details['avg_rating'],
                rating_count=details['rating_count'],
                recommendation_type='collaborative'
            ))

        pipeline = "ALS Retrieval → LightGBM Ranking"

    else:
        # ── Cold Start Pipeline ───────────────────────────
        popular = metadata.nlargest(k * 2, 'rating_number')
        recommendations = []

        for _, row in popular.iterrows():
            if len(recommendations) >= k:
                break
            if row['parent_asin'] in item_encoder.classes_:
                item_idx = item_encoder.transform(
                    [row['parent_asin']]
                )[0]
                recommendations.append(RecommendationItem(
                    item_idx=int(item_idx),
                    parent_asin=row['parent_asin'],
                    title=str(row['title'])[:80],
                    score=float(row['rating_number']),
                    avg_rating=float(row['average_rating']),
                    rating_count=int(row['rating_number']),
                    recommendation_type='cold_start'
                ))

        pipeline = "Cold Start → Popular Items"

    latency = (time.time() - start_time) * 1000

    return RecommendationResponse(
        user_id=user_id,
        recommendations=recommendations,
        pipeline_used=pipeline,
        latency_ms=round(latency, 2)
    )


@app.get("/similar/{item_idx}")
def similar_items(item_idx: int, k: int = 10):
    """
    Find k most similar items to a given item
    using content embeddings (Sentence Transformers)
    """
    start_time = time.time()

    if item_idx >= len(content_embeddings):
        raise HTTPException(
            status_code=404,
            detail=f"Item {item_idx} not found"
        )

    query_vec = content_embeddings[item_idx:item_idx+1].copy()
    faiss.normalize_L2(query_vec)

    distances, indices = content_index.search(query_vec, k+1)

    results = []
    for idx, dist in zip(indices[0], distances[0]):
        if idx == item_idx:
            continue
        details = get_item_details(int(idx))
        results.append({
            'item_idx': int(idx),
            'parent_asin': details['parent_asin'],
            'title': details['title'],
            'similarity': round(float(dist), 4),
            'avg_rating': details['avg_rating'],
            'rating_count': details['rating_count']
        })

    latency = (time.time() - start_time) * 1000

    return {
        'query_item_idx': item_idx,
        'query_title': get_item_details(item_idx)['title'],
        'similar_items': results[:k],
        'latency_ms': round(latency, 2)
    }


@app.get("/popular")
def popular_items(k: int = 10):
    """
    Get k most popular items
    Used as fallback for cold start users
    """
    popular = metadata.nlargest(k * 2, 'rating_number')
    results = []

    for _, row in popular.iterrows():
        if len(results) >= k:
            break
        if row['parent_asin'] in item_encoder.classes_:
            item_idx = item_encoder.transform(
                [row['parent_asin']]
            )[0]
            results.append({
                'item_idx': int(item_idx),
                'parent_asin': row['parent_asin'],
                'title': str(row['title'])[:80],
                'avg_rating': float(row['average_rating']),
                'rating_count': int(row['rating_number'])
            })

    return {'popular_items': results}