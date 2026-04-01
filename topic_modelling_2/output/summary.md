# BERTopic Fine-Tune Workflow

## Run Settings
- db: `db/reviews.sqlite`
- out_dir: `/Users/salmavkh/ubc26/fourth year/honours/week 5/get_ai_startup_reviews/topic_modelling_2/output`
- rows_used: **32098**
- min_len: **20**
- limit: **35000**
- english_only: **False**
- embed_model: `all-MiniLM-L6-v2`
- embedding_cache: `/Users/salmavkh/ubc26/fourth year/honours/week 5/get_ai_startup_reviews/topic_modelling_2/output/embeddings.npy`

## Stage Metrics
### baseline
- topics (excl. -1): **217**
- outliers: **11163** (34.8%)
- avg max_probability: **0.246**
- coherence (c_v): **0.385**
- topic diversity: **0.512**
- topic_info_csv: `baseline_topic_info.csv`
- doc_topics_csv: `baseline_doc_topics.csv`

### tuned
- topics (excl. -1): **1111**
- outliers: **16420** (51.2%)
- avg max_probability: **0.231**
- coherence (c_v): **0.362**
- topic diversity: **0.286**
- topic_info_csv: `tuned_topic_info.csv`
- doc_topics_csv: `tuned_doc_topics.csv`

### tuned_ngrams
- topics (excl. -1): **1111**
- outliers: **16420** (51.2%)
- avg max_probability: **0.231**
- coherence (c_v): **nan**
- topic diversity: **0.959**
- topic_info_csv: `tuned_ngrams_topic_info.csv`
- doc_topics_csv: `tuned_ngrams_doc_topics.csv`

### tuned_pos
- topics (excl. -1): **1111**
- outliers: **16420** (51.2%)
- avg max_probability: **0.231**
- coherence (c_v): **nan**
- topic diversity: **0.967**
- topic_info_csv: `tuned_pos_topic_info.csv`
- doc_topics_csv: `tuned_pos_doc_topics.csv`

### tuned_llm
- topics (excl. -1): **1111**
- outliers: **16420** (51.2%)
- avg max_probability: **0.231**
- coherence (c_v): **nan**
- topic diversity: **0.815**
- topic_info_csv: `tuned_llm_topic_info.csv`
- doc_topics_csv: `tuned_llm_doc_topics.csv`

## Artifacts
- final_model: `/Users/salmavkh/ubc26/fourth year/honours/week 5/get_ai_startup_reviews/topic_modelling_2/output/final_bertopic.model`
