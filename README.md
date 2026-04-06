# E-Commerce Hybrid Recommender System

A production-style two-stage recommendation system built on 700k+ Amazon Beauty product reviews, designed to mirror real-world architectures used at Amazon, Pinterest, and Instacart.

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

---

## Results

| Metric | Score |
|---|---|
| Hit Rate@10 | 1.3% |
| Hit Rate@50 | 2.1% |
| Hit Rate@100 | 3.0% |

Note: Low Hit Rate is expected given 98.6% cold start users and 99.999% matrix sparsity. Model beats random baseline (0.04%) and popularity baseline (0.5-1%).

---

## Tech Stack

| Category | Tools |
|---|---|
| Data Processing | Pandas, NumPy, SciPy |
| Retrieval | ALS (Implicit library), FAISS |
| Ranking | LightGBM |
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
│   │   ├── two_tower.py             <- two-tower neural network
│   │   ├── train.py                 <- ALS model training
│   │   └── build_faiss_index.py     <- FAISS index construction
│   ├── ranking/
│   │   └── lgbm_ranker.py           <- LightGBM ranking model
│   ├── coldstart/
│   │   └── embeddings.py            <- Sentence Transformer embeddings
│   └── serving/
│       └── api.py                   <- FastAPI endpoints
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
Open notebooks/01_eda.ipynb in VS Code or JupyterLab

**Train retrieval model:**
```bash
python src/retrieval/train.py
```

**Build FAISS index:**
```bash
python src/retrieval/build_faiss_index.py
```

---

## Phases

| Phase | Description | Status |
|---|---|---|
| Phase 1 | Data collection, EDA, preprocessing | Done |
| Phase 2 | ALS retrieval model + FAISS index | Done |
| Phase 3 | LightGBM ranking layer | In Progress |
| Phase 4 | Cold start handling | Upcoming |
| Phase 5 | FastAPI serving + Streamlit UI | Upcoming |

---

## Author

Vigneshwari Jayaprakash
ASU Master of Science in Data Science (GPA 4.0)
[LinkedIn](https://www.linkedin.com/in/vigneshwari31) | [GitHub](https://github.com/VigneshwariJayaprakash) | [Portfolio](https://vigneshwarijayaprakash.github.io/)