# OTTO – Multi-Objective Recommender System

![Python](https://img.shields.io/badge/Python-3.13-blue?logo=python)
![SQL](https://img.shields.io/badge/SQL-Data%20Engineering-orange)
![DuckDB](https://img.shields.io/badge/DuckDB-Analytics-yellow)
![LightGBM](https://img.shields.io/badge/LightGBM-LambdaMART-green)
![Kaggle](https://img.shields.io/badge/Kaggle-Notebook-20BEFF?logo=kaggle)
![Status](https://img.shields.io/badge/Status-V4%20Portfolio-success)

## 1. Project Overview

This project implements a large-scale, session-based,
multi-objective recommendation system based on the
OTTO Recommender System Kaggle competition.

The objective is to predict the next products that
customers are most likely to click, add to their cart,
or purchase during an e-commerce session.

The solution combines scalable data engineering,
exploratory data analysis, candidate generation,
product embeddings, approximate nearest-neighbor
search, feature engineering, and machine learning
ranking models.

The project was developed entirely in Python and SQL
within the Kaggle environment.

## 2. Key Achievements

| Indicator | Result |
|---|---:|
| Total interactions processed | 223,644,219 |
| Training sessions | 12,899,779 |
| Test sessions | 1,671,803 |
| Unique training products | 1,855,603 |
| Training data compression | 85.20% |
| Co-visitation relationships | 73,067,989 |
| Word2Vec product embeddings | 1,576,706 |
| Engineered features | 68 |
| LightGBM ranking models | 3 |
| Local Weighted Recall@20 | 0.613423 |
| Observed inference time reduction | 27.11% |

## 3. Business Problem

E-commerce platforms generate millions of customer
interactions every day. Transforming these interactions
into relevant product recommendations can help improve
product discovery, customer engagement, and purchasing
opportunities.

This project addresses three recommendation objectives:

- **Clicks:** Predict products customers are likely to view.
- **Carts:** Predict products customers are likely to add to their cart.
- **Orders:** Predict products customers are likely to purchase.

The system generates up to 20 ranked product
recommendations for each objective and customer session.

## 4. Dataset

The project uses the official OTTO Multi-Objective
Recommender System competition dataset.

| Dataset | Sessions | Interactions |
|---|---:|---:|
| Training | 12,899,779 | 216,716,096 |
| Test | 1,671,803 | 6,928,123 |
| Total | 14,571,582 | 223,644,219 |

### Data Schema

| Column | Description |
|---|---|
| session | Unique session identifier |
| aid | Product identifier |
| ts | Interaction timestamp |
| type | Click, cart, or order |

Dataset source:

[OTTO Kaggle Competition](https://www.kaggle.com/competitions/otto-recommender-system)

## 5. System Architecture

```mermaid
flowchart TD
    A[Raw JSONL Data] --> B[Data Extraction and Transformation]
    B --> C[Optimized Parquet Storage]
    C --> D[DuckDB Analytics and EDA]
    D --> E[Temporal Validation Split]
    E --> F[Popularity and Session History]
    E --> G[Co-visitation Matrices]
    E --> H[Word2Vec Embeddings]
    H --> I[FAISS HNSW Index]
    F --> J[Candidate Generation]
    G --> J
    I --> J
    J --> K[Feature Engineering - 68 Features]
    K --> L[LightGBM Clicks Ranker]
    K --> M[LightGBM Carts Ranker]
    K --> N[LightGBM Orders Ranker]
    L --> O[Top 20 Recommendations]
    M --> O
    N --> O
    O --> P[Weighted Recall Evaluation]
    O --> Q[Batch Inference and Checkpoints]
```

## 6. Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python, SQL |
| Data Engineering | DuckDB, PyArrow, Parquet |
| Data Processing | Pandas, NumPy |
| Exploratory Analysis | Matplotlib |
| Representation Learning | Gensim, Word2Vec |
| Similarity Search | FAISS, HNSW |
| Machine Learning | LightGBM, Scikit-learn |
| Learning to Rank | LambdaMART |
| Performance Optimization | Numba, Caching |
| Development Environment | Kaggle, Jupyter Notebook |
| Version Control | GitHub |

## 7. Data Engineering Pipeline

### 7.1 Data Extraction and Transformation

The original JSONL files were processed incrementally
using a memory-efficient streaming approach.

The extracted interactions were converted into
structured Parquet files using optimized data types
and Zstandard compression.

| Storage | Training Dataset |
|---|---:|
| Original JSONL | 10.531 GiB |
| Optimized Parquet | 1.559 GiB |
| Storage reduction | 85.20% |

This approach reduced storage requirements and
enabled efficient analytical queries with DuckDB.

### 7.2 Data Quality

Data quality checks included:

- Missing value detection.
- Data type validation.
- Interaction type verification.
- Session and product consistency.
- Duplicate interaction analysis.
- Timestamp validation.

### 7.3 Temporal Validation

A chronological validation strategy was implemented
to reduce temporal data leakage.

Historical interactions were used to build the
recommendation sources, while future interactions
were used as ground-truth labels.

A sample of 100,000 validation sessions was divided into:

- 30,000 sessions for ranking development and training.
- 70,000 sessions for local ranking evaluation.

The evaluation subset was also used during model
development and is not an independent final test set.

## 8. Model Development

The recommendation system was developed through
four incremental versions.

### V1 — Popularity and Session History

The baseline combines recent session interactions
with globally popular products for each objective.

This version provides a simple and interpretable
reference for evaluating subsequent improvements.

### V2 — Co-visitation Matrices

Three co-visitation matrices were constructed:

- Click-to-click relationships.
- Cart and order relationships.
- Buy-to-buy relationships.

The matrices capture associations between products
that appear together within customer sessions.

A partitioned processing strategy was implemented
to handle large-scale product relationships.

| Matrix | Relationships |
|---|---:|
| Clicks | 32,426,926 |
| Carts and Orders | 32,520,434 |
| Buy-to-Buy | 8,120,629 |
| Total | 73,067,989 |

### V3 — Word2Vec and FAISS

Product interactions were treated as sequential
behavioral data to learn product representations.

Word2Vec was trained using the Skip-gram architecture.

| Parameter | Value |
|---|---:|
| Embedding dimension | 64 |
| Context window | 10 |
| Epochs | 5 |
| Training sequences | 10,584,517 |
| Training tokens | 147,756,400 |
| Product embeddings | 1,576,706 |

FAISS HNSW was used to perform approximate
nearest-neighbor searches over product embeddings.

The embedding source was evaluated and tuned before
being integrated into the ranking pipeline.

Word2Vec alone did not substantially improve the
heuristic baseline, highlighting the importance of
experimental evaluation and source weighting.

### V4 — LightGBM LambdaMART

The final version implements a two-stage
recommendation architecture:

1. Candidate generation from multiple recommendation sources.
2. Candidate ranking using supervised machine learning.

Up to 400 candidate products are generated per
session and objective.

Three independent LightGBM LambdaMART models
were trained for clicks, carts, and orders.

## 9. Feature Engineering

A total of 68 features were engineered.

| Feature Category | Number |
|---|---:|
| Candidate generation features | 25 |
| Product-level features | 11 |
| Session-level features | 15 |
| Session-product features | 14 |
| Additional temporal and availability features | 3 |
| Total | 68 |

The features capture:

- Product popularity and interaction frequencies.
- Session duration and customer activity.
- Product recency and repetition.
- Co-visitation relationship strength.
- Word2Vec similarity.
- Candidate source membership and ranking.
- Previous interactions with candidate products.

The feature engineering pipeline uses SQL joins,
aggregations, temporal calculations, and
memory-efficient batch processing.

## 10. Evaluation Metric

The project uses Weighted Recall@20, following
the competition's multi-objective evaluation metric.

The objective weights are:

| Objective | Weight |
|---|---:|
| Clicks | 10% |
| Carts | 30% |
| Orders | 60% |

Weighted Recall@20 is calculated as:

$$
Score = 0.1R_{clicks} + 0.3R_{carts} + 0.6R_{orders}
$$

This metric gives greater importance to purchasing
behavior while also considering customer engagement.

## 11. Experimental Results

### Initial Development Experiments

Evaluated on the initial 100,000-session
local validation sample.

| Model | Weighted Recall@20 |
|---|---:|
| V1 — Popularity and History | 0.519605 |
| V2 — Co-visitation | 0.600756 |
| V3 — Initial Word2Vec Integration | 0.599773 |

### Final Model Comparison

The following models were compared on the same
70,000-session local evaluation subset.

| Model | Weighted Recall@20 |
|---|---:|
| V2 — Co-visitation | 0.603402 |
| V3 — Optimized Word2Vec | 0.603493 |
| **V4 — LightGBM LambdaMART** | **0.613423** |

V4 achieved approximately 1.65% relative improvement
over the optimized V3 model.

### Performance by Objective

| Objective | Recall@20 |
|---|---:|
| Clicks | 0.524935 |
| Carts | 0.461283 |
| Orders | 0.704241 |
| **Weighted Recall@20** | **0.613423** |

![Final Model Performance](figures/final_performance.png)

The final model achieved a local Weighted Recall@20
of approximately **61.34%**.

These results represent local development validation
and are not official Kaggle leaderboard scores.

## 12. Performance Optimization

Several optimization techniques were implemented
to improve computational efficiency:

- Streaming JSONL extraction.
- Compressed Parquet storage.
- Partitioned co-visitation computation.
- DuckDB SQL-based feature engineering.
- Compact NumPy neighbor representations.
- FAISS approximate nearest-neighbor search.
- Cached neighbor access.
- Numba-compiled candidate scoring.
- Batch inference with persistent checkpoints.

### Inference Benchmark

| Implementation | Time per Batch |
|---|---:|
| Original pipeline | 97.34 seconds |
| Cache optimization (estimated) | 82.04 seconds |
| Cache + Numba | 70.95 seconds |

The observed processing time decreased by 27.11%
relative to the original benchmark.

Candidate equivalence was verified on the benchmark
sample before enabling the optimizations.

![Inference Optimization](figures/final_optimization.png)

## 13. Repository Structure

```text
OTTO-Multi-Objective-Recommender-System/
│
├── notebooks/
│   └── OTTO_Recommender_System.ipynb
│
├── figures/
│   ├── final_performance.png
│   └── final_optimization.png
│
├── results/
│   ├── final_model_comparison.csv
│   ├── final_performance.csv
│   ├── final_optimization.csv
│   └── final_project_report.json
│
├── README.md
├── requirements.txt
└── .gitignore
```

Large datasets, trained models, embeddings, and
inference checkpoints are stored separately on Kaggle.

## 14. Getting Started

### Clone the Repository

```bash
git clone https://github.com/saadechchahbi-maker/OTTO-Multi-Objective-Recommender-System.git

cd OTTO-Multi-Objective-Recommender-System
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Run the Project

The recommended execution environment is Kaggle,
where the official competition dataset can be attached.

1. Open the notebook.
2. Attach the OTTO competition dataset.
3. Configure the dataset and working directory paths.
4. Execute the data preparation and training stages.
5. Evaluate the recommendation models.
6. Run inference in batches if required.

The notebook contains experimental, training,
restoration, and inference cells. Execute the relevant
stages selectively rather than running every cell
automatically.

Some stages depend on previously saved Kaggle artifacts.

### Kaggle Notebook

[Open the Kaggle Project](https://www.kaggle.com/code/saadechchahbi/otto-multi-objective-recommender-system)

Notebook access may depend on its visibility settings.

## 15. Project Status and Limitations

The V4 portfolio version includes:

- Completed data preparation.
- Completed exploratory data analysis.
- Completed candidate generation experiments.
- Trained Word2Vec embeddings.
- Completed feature engineering.
- Three trained LightGBM ranking models.
- Local model evaluation.
- Validated inference pipeline.
- Performance optimization.
- Saved models and inference checkpoints.

Full competition test inference is currently paused.

| Inference Progress | Status |
|---|---:|
| Total batches | 335 |
| Completed batches | 25 |
| Remaining batches | 310 |
| Saved recommendation lists | 375,000 |

The remaining inference can be resumed from saved
checkpoints after restoring the required environment
and artifacts.

No official Kaggle leaderboard score is claimed
for this version.

## 16. Future Improvements

- Complete inference on the full competition test set.
- Generate the final submission file.
- Evaluate the official test score if submissions remain available.
- Improve candidate retrieval and ranking efficiency.
- Explore additional behavioral and temporal features.
- Evaluate the model on an independent validation dataset.
- Develop an interactive recommendation dashboard.

## 17. Skills Demonstrated

This project demonstrates practical experience in:

- Large-scale data processing.
- SQL analytics and data transformation.
- Exploratory data analysis.
- Data quality and validation.
- Memory-efficient data engineering.
- Feature engineering.
- Recommendation systems.
- Machine learning and learning to rank.
- Model evaluation and experimental comparison.
- Computational performance optimization.
- Technical documentation and version control.

## 18. References

- OTTO Multi-Objective Recommender System Competition.
- LightGBM Documentation.
- DuckDB Documentation.
- Gensim Word2Vec Documentation.
- FAISS Documentation.
- Apache Parquet Documentation.

## 19. Author

**Saad Ech-Chahbi**

Data Analytics | Data Engineering | Machine Learning

- GitHub: [saadechchahbi-maker](https://github.com/saadechchahbi-maker)
- Kaggle: [saadechchahbi](https://www.kaggle.com/saadechchahbi)

---

This project was developed for educational purposes
and as part of a professional data science portfolio.
