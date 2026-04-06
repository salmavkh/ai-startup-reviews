# Topic Modelling: Final Pipeline

Run all commands from the project root:

`/Users/salmavkh/ubc26/fourth year/honours/week 5/get_ai_startup_reviews`

## Goal

Final workflow:

1. Fine-tune the embedder
2. Run BERTopic with the fine-tuned embedder
3. Run cluster/topic analysis
4. Generate Venn overlap visualization

## Scripts Used (In Order)

1. `topic_modelling/finetune_embeddings_sbert.py`
2. `topic_modelling/run_bertopic_with_finetuned_embedder.py`
3. `topic_modelling/analyze_topics_by_cluster.py`
4. `topic_modelling/make_topic_venn.py`

Note: `run_bertopic_with_finetuned_embedder.py` calls `topic_modelling/bertopic_pasted_style_exclude_companies.py` internally, so company-name exclusion is applied during topic modelling/representation.

## Step 1: Fine-Tune Embedder

```bash
python topic_modelling/finetune_embeddings_sbert.py \
  --db db/reviews.sqlite \
  --out-dir topic_modelling/models/review_embedder_v1 \
  --base-model sentence-transformers/all-MiniLM-L6-v2 \
  --limit 35000 \
  --max-train-pairs 80000 \
  --epochs 20 \
  --batch-size 64
```

Main output:

- `topic_modelling/models/review_embedder_v1/`

## Step 2: BERTopic With Fine-Tuned Embedder

```bash
python topic_modelling/run_bertopic_with_finetuned_embedder.py \
  --embedder-dir topic_modelling/models/review_embedder_v1 \
  --db db/reviews.sqlite \
  --limit 35000 \
  --n 30 \
  --out-root topic_modelling/bertopic_finetuned_embedder \
  --apply-outlier-reduction \
  --outlier-strategy distributions \
  --outlier-threshold 0.15 \
  --use-openai-topic-summaries
```

Main output directory:

- `topic_modelling/bertopic_finetuned_embedder_n30/`

## Step 3: Cluster/Topic Analysis

```bash
python topic_modelling/analyze_topics_by_cluster.py \
  --run-dir topic_modelling/bertopic_finetuned_embedder_n30 \
  --db db/reviews.sqlite \
  --doc-topics-file topic_modelling/bertopic_finetuned_embedder_n30/doc_topics_all_n30.csv \
  --topics-file topic_modelling/bertopic_finetuned_embedder_n30/topics_all_n30.csv \
  --openai-summaries-file topic_modelling/bertopic_finetuned_embedder_n30/openai_topic_summaries.csv
```

Main output directory:

- `topic_modelling/bertopic_finetuned_embedder_n30/cluster_analysis/`

## Step 4: Venn Visualization

```bash
python topic_modelling/make_topic_venn.py \
  --run-dir topic_modelling/bertopic_finetuned_embedder_n30 \
  --clusters 1,2,3,4 \
  --min-share 0.02 \
  --min-doc-count 40 \
  --max-topics-in-region-label 0
```

This keeps numbers in Venn regions and uses topic labels in the legend (prefers OpenAI labels when available).

Main outputs:

- `topic_modelling/bertopic_finetuned_embedder_n30/cluster_analysis/viz_topic_overlap_venn4.png`
- `topic_modelling/bertopic_finetuned_embedder_n30/cluster_analysis/venn_region_topics.csv`

## Dependencies

At minimum, ensure BERTopic/SBERT stack is installed. For Venn plotting:

```bash
python -m pip install venn
```

## Optional Notes

- Change `--n` in Step 2 if you want a different final topic count.
- If you change `--n`, update Step 3/4 paths accordingly (for example `..._n50`).
