# E-Commerce Hybrid Recommender System

A production-style two-stage recommendation system built on 700k+ Amazon Beauty product reviews, designed to mirror real-world architectures used at Amazon, Pinterest, and Instacart.

## Project Summary

Most recommendation system projects stop at "I trained a model on a CSV." This project builds the full production pipeline — from raw data to a live API — solving the three hardest real-world problems in e-commerce recommendations.

**Problem 1 — Scale**
With 112,565 products, running a deep learning model on every product for every user request is too slow. We solve this with a two-stage pipeline: a fast ALS + FAISS retrieval stage narrows 112,565 products down to 100 candidates in milliseconds, then a LightGBM ranker precisely scores those 100 to return the final top 10.

**Problem 2 — Sparsity**
Our user-item matrix is 99.999% sparse — most users have only 1-2 interactions. Standard collaborative filtering fails at this sparsity level. We use ALS (Alternating Least Squares), specifically designed for implicit feedback datasets, which learns meaningful user and item vectors even with minimal interaction data.

**Problem 3 — Cold Start**
75.5% of products have fewer than 5 reviews and 98.6% of users have fewer than 3 interactions. A model with no history for a user or item simply cannot make recommendations. We solve this using Sentence Transformer embeddings on product descriptions — new products and users get recommendations based on content similarity, not purchase history.

The entire system is served through a FastAPI microservice with a Streamlit demo, achieving ~65ms P99 latency per recommendation request.

---

---

## Live Demo

| Component | URL |
|---|---|
| Streamlit UI | http://localhost:8501 |
| FastAPI Backend | http://localhost:8001 |
| API Docs | http://localhost:8001/docs |

---

## Architecture

```
Raw Data (700k+ Amazon Reviews)
        ↓
   Data Cleaning & EDA
        ↓
   ALS Matrix Factorization
   (learns user and item vectors)
        ↓
   FAISS Index
   (retrieves top 100 candidates in milliseconds)
        ↓
   LightGBM Ranker
   (re-ranks top 100 to final top 10)
        ↓
   FastAPI Backend + Streamlit Frontend
```

---

## Two-Stage Design

| Stage | Model | Purpose | Output |
|---|---|---|---|
| Retrieval | ALS + FAISS | Fast candidate generation | Top 100 items |
| Ranking | LightGBM | Precise re-ranking | Top 10 items |
| Cold Start | Sentence Transformers | New items with no history | Fallback recommendations |

---

## Dataset

Amazon Reviews 2023 — Beauty and Personal Care

- 701,528 reviews
- 631,986 unique users
- 112,565 unique products
- Date range: 2000 to 2023
- Matrix sparsity: 99.999%
- Cold start users: 98.6%
- Cold start items: 75.5%

---

## Key Design Decisions

**Why time-based train/test split?**
Using a random split would allow the model to train on future data and predict the past — a form of data leakage. We split by time: train on 2000-2021, validate on 2022, test on 2023.

**Why two stages instead of one model?**
Running a complex model on all 24,135 products for every user request is too slow for production. Stage 1 quickly narrows down to 100 candidates using FAISS ANN search. Stage 2 precisely ranks those 100 using LightGBM.

**Why ALS for retrieval?**
Our dataset has 99.999% sparsity — most users have only 1-2 interactions. ALS (Alternating Least Squares) is specifically designed for implicit feedback datasets at this sparsity level.

**Why Sentence Transformers for cold start?**
75.5% of items have fewer than 5 reviews and 98.6% of users have fewer than 3 interactions. For these cold start cases we use Sentence Transformer embeddings on product descriptions to find similar items without needing interaction history.

**Why LambdaRank objective for LightGBM?**
Standard classification asks whether an item is relevant or not. LambdaRank asks whether item A is more relevant than item B and by how much — directly optimizing NDCG which measures ranking quality, not just relevance.

---

## Results

| Metric | Value |
|---|---|
| Hit Rate@10 (Retrieval) | 1.3% |
| Hit Rate@50 (Retrieval) | 2.1% |
| Hit Rate@100 (Retrieval) | 3.0% |
| NDCG@10 (LightGBM Ranker) | 0.975 |
| API Latency (P99) | ~65ms |

Note: Low Hit Rate is expected given 98.6% cold start users and 99.999% matrix sparsity. Model beats random baseline (0.04%) and popularity baseline (0.5-1%). Feature importance analysis revealed retrieval_score dominates — a known limitation of sparse implicit feedback datasets. In production this would be addressed with session-based features, dwell time, and purchase value signals.

---

## Tech Stack

| Category | Tools |
|---|---|
| Data Processing | Pandas, NumPy, SciPy |
| Retrieval | ALS (Implicit library), FAISS |
| Ranking | LightGBM, LambdaRank |
| Cold Start | Sentence Transformers (BERT) |
| Deep Learning | PyTorch |
| Serving | FastAPI, Uvicorn |
| Frontend | Streamlit |
| Experiment Tracking | MLflow |
| Deployment | Docker |

---

## Project Structure

```
ecom-recommender/
├── data/
│   ├── raw/                         <- original downloaded data
│   └── processed/                   <- cleaned and encoded data
├── notebooks/
│   └── 01_eda.ipynb                 <- exploratory data analysis
├── src/
│   ├── data/
│   │   └── download.py              <- dataset download script
│   ├── retrieval/
│   │   ├── dataset.py               <- encoding and leave-one-out split
│   │   ├── two_tower.py             <- two-tower neural network architecture
│   │   ├── train.py                 <- ALS model training
│   │   └── build_faiss_index.py     <- FAISS index construction
│   ├── ranking/
│   │   ├── features.py              <- feature engineering pipeline
│   │   └── lgbm_ranker.py           <- LightGBM ranking model
│   ├── coldstart/
│   │   ├── embeddings.py            <- Sentence Transformer embeddings
│   │   └── cold_start.py            <- cold start handler
│   └── serving/
│       ├── api.py                   <- FastAPI endpoints
│       └── streamlit_app.py         <- Streamlit frontend
├── run_api.py                       <- API runner script
├── tests/                           <- unit tests
├── .gitignore
├── Dockerfile
├── requirements.txt
└── README.md
```

---

## Setup

**Clone the repository:**
```bash
git clone https://github.com/VigneshwariJayaprakash/ecom-recommender.git
cd ecom-recommender
```

**Create virtual environment:**
```bash
python -m venv venv
venv\Scripts\activate
```

**Install dependencies:**
```bash
pip install -r requirements.txt
```

**Download dataset:**
```bash
python src/data/download.py
```

**Run EDA:**
```bash
Open notebooks/01_eda.ipynb in VS Code or JupyterLab
```

**Train retrieval model:**
```bash
python src/retrieval/train.py
```

**Build FAISS index:**
```bash
python src/retrieval/build_faiss_index.py
```

**Build features for ranking:**
```bash
python src/ranking/features.py
```

**Train LightGBM ranker:**
```bash
python src/ranking/lgbm_ranker.py
```

**Generate cold start embeddings:**
```bash
python src/coldstart/embeddings.py
```

**Run FastAPI backend:**
```bash
venv\Scripts\python run_api.py
```

**Run Streamlit frontend:**
```bash
venv\Scripts\streamlit run src/serving/streamlit_app.py
```

---

## Phases

| Phase | Description | Status |
|---|---|---|
| Phase 1 | Data collection, EDA, preprocessing | ✅ Done |
| Phase 2 | ALS retrieval model + FAISS index | ✅ Done |
| Phase 3 | LightGBM ranking layer | ✅ Done |
| Phase 4 | Cold start handling | ✅ Done |
| Phase 5 | FastAPI serving + Streamlit UI | ✅ Done |

---

## Author

Vigneshwari Jayaprakash
ASU Master of Science in Data Science (GPA 4.0)
[LinkedIn](https://www.linkedin.com/in/vigneshwari31) | [GitHub](https://github.com/VigneshwariJayaprakash) | [Portfolio](https://vigneshwarijayaprakash.github.io/)
