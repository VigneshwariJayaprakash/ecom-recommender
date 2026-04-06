# E-Commerce Hybrid Recommender System

A production-style two-stage recommendation system built on 700k+ Amazon Beauty reviews.

## Architecture
- **Stage 1 — Retrieval:** ALS Matrix Factorization + FAISS ANN search (top 100 candidates)
- **Stage 2 — Ranking:** LightGBM ranker with CTR + CVR objectives (top 10 final)
- **Cold Start:** Sentence Transformer embeddings for new items/users

## Dataset
Amazon Reviews 2023 — Beauty & Personal Care category
- 701,528 reviews
- 631,986 users
- 112,565 products

## Results
| Metric | Score |
|---|---|
| Hit Rate@10 | 1.3% |
| Hit Rate@50 | 2.1% |
| Hit Rate@100 | 3.0% |

## Tech Stack
Python, PyTorch, TensorFlow Recommenders, LightGBM, FAISS, 
Sentence Transformers, FastAPI, Streamlit, MLflow, Docker

## Project Structure