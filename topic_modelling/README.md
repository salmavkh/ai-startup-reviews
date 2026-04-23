# Topic Modelling Quickstart

Main pipeline: **BERTopic** via `topic_modelling/bertopic_per_cluster.py`.

Run from repo root.

## 1) Main BERTopic run (all clusters, N=10)

Here, **N = number of topics**.

```bash
python topic_modelling/bertopic_per_cluster.py \
  --db db/reviews.sqlite \
  --reduce-to 10 \
  --out-dir topic_modelling/bertopic_by_cluster
```

Notes:
- Runs all clusters by default.
- Add `--clusters 1 3` to run only selected clusters.
- `N` is controlled by `--reduce-to` (e.g., `--reduce-to 5`, `--reduce-to 10`, or any `N` you want).

## 2) Generate wordclouds from BERTopic output

```bash
python topic_modelling/generate_wordclouds_from_cluster_topics.py \
  --run-dir topic_modelling/bertopic_by_cluster \
  --out-subdir wordcloud
```

Outputs:
- `topic_modelling/bertopic_by_cluster/summary.md`
- `topic_modelling/bertopic_by_cluster/topics_cluster_*.csv`
- `topic_modelling/bertopic_by_cluster/wordcloud/cluster_*_wordcloud.png`

## 3) Other model scripts (for comparison)

You can use `N=5`, `N=10`, or any other `N`:
- BERTopic: `--reduce-to N`
- LSA/NMF/LDA: `--n-topics N`
- PAM: `--k2 N`
- Top2Vec: `--num-topics N`

```bash
# LSA
python topic_modelling/lsa_per_cluster.py --db db/reviews.sqlite --n-topics 10 --out-dir topic_modelling/lsa_by_cluster

# NMF
python topic_modelling/nmf_per_cluster.py --db db/reviews.sqlite --n-topics 10 --out-dir topic_modelling/nmf_by_cluster

# LDA
python topic_modelling/lda_per_cluster.py --db db/reviews.sqlite --n-topics 10 --out-dir topic_modelling/lda_by_cluster

# PAM (use k2 as topic count)
python topic_modelling/pam_per_cluster.py --db db/reviews.sqlite --k2 10 --out-dir topic_modelling/pam_by_cluster

# Top2Vec
python topic_modelling/top2vec_per_cluster.py --db db/reviews.sqlite --num-topics 10 --out topic_modelling/topic2vec_results
```
