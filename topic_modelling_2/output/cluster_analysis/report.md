# Cluster Topic Comparison Report

## Inputs
- run_dir: `/Users/salmavkh/ubc26/fourth year/honours/week 5/get_ai_startup_reviews/topic_modelling_2/output`
- doc_topics_file: `tuned_llm_doc_topics.csv`
- topics_file: `tuned_llm_topic_info.csv`
- total_docs_joined: **32098**
- non_outlier_docs: **15678**

## Cluster Summary
```text
 cluster  docs_total  docs_non_outlier  outlier_docs  outlier_rate  active_topics  avg_probability_all  avg_probability_non_outlier  topic_entropy_norm
       1       12533              6544          5989      0.477858            786             0.243052                     0.440541            0.949255
       2        9420              4284          5136      0.545223            641             0.214092                     0.428770            0.913099
       3        1463               599           864      0.590567             66             0.244693                     0.497279            0.859735
       4        8682              4251          4431      0.510366            667             0.230465                     0.433811            0.929918
```

## Top Distinctive Topics Per Cluster
### Cluster 1
```text
 topic_id                   topic_display  doc_count  share_in_cluster  lift_vs_global
       24                AI companionship         46          0.007029        2.395782
       32              Annoyance with ads         42          0.006418        2.395782
        1                 Skin health app         90          0.013753        2.369455
       18 Payment and subscription issues         47          0.007182        2.297995
        2 Browser Reviews and Comparisons         82          0.012531        2.207350
        5            Positive app reviews         43          0.006571        1.287733
```

### Cluster 2
```text
 topic_id              topic_display  doc_count  share_in_cluster  lift_vs_global
        6    Video creation platform         75          0.017507        3.659664
       23   Music recognition issues         46          0.010738        3.659664
       30 Excellent customer support         43          0.010037        3.659664
       20          AI Video Creation         47          0.010971        3.659664
       39        Runway ML criticism         41          0.009570        3.659664
       42          AI video creation         40          0.009337        3.659664
        0  Text-to-speech technology        118          0.027544        3.628910
       33    Song recognition issues         40          0.009337        3.570404
```

### Cluster 3
```text
 topic_id         topic_display  doc_count  share_in_cluster  lift_vs_global
        4 HR analytics platform         83          0.138564       26.173623
```

### Cluster 4
```text
 topic_id            topic_display  doc_count  share_in_cluster  lift_vs_global
       43      Benefits of ChatGPT         40          0.009410        3.688073
       14 Smooth riding experience         52          0.012232        3.618487
        8      Benefits of ChatGPT         60          0.014114        3.404375
        3   Comparisons of ChatGPT         51          0.011997        2.187113
```

## Visualizations
- `viz_outlier_rate_by_cluster.png`
- `viz_topic_cluster_share_heatmap.png`
- `viz_topic_cluster_lift_heatmap.png`
- `viz_cluster_overlap_weighted_jaccard.png`
- `viz_topic_overlap_membership_heatmap.png`
- `viz_topic_overlap_signatures.png`

