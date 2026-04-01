# BERTopic — All Clusters (All Languages)

- Reviews used: **33193**

- DB: `../db/reviews.sqlite`
- Filter: cluster IS NOT NULL, min_len=5
- Embed model: `all-MiniLM-L6-v2`

## Reduced to n=5
- Topics (excl. outliers -1): **4**
- Coherence (c_v): **0.785**
- Topics file: `topics_all_k5.csv`
- Doc-topics file: `doc_topics_all_k5.csv`
- Model file: `bertopic_all_k5.model`

## Reduced to n=10
- Topics (excl. outliers -1): **9**
- Coherence (c_v): **0.843**
- Topics file: `topics_all_k10.csv`
- Doc-topics file: `doc_topics_all_k10.csv`
- Model file: `bertopic_all_k10.model`
