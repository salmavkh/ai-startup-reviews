# Cluster Topic Comparison Report

## Inputs
- run_dir: `/Users/salmavkh/ubc26/fourth year/honours/week 5/get_ai_startup_reviews/topic_modelling_2/bertopic_pasted_style_n30`
- doc_topics_file: `doc_topics_all_n30.csv`
- topics_file: `topics_all_n30.csv`
- total_docs_joined: **33193**
- non_outlier_docs: **21567**

## Cluster Summary
```text
 cluster  docs_total  docs_non_outlier  outlier_docs  outlier_rate  active_topics  avg_probability_all  avg_probability_non_outlier  topic_entropy_norm
       1       13050              8289          4761      0.364828             27             0.569430                     0.751370            0.823929
       2        9665              6228          3437      0.355613             23             0.558397                     0.726450            0.677334
       3        1463               799           664      0.453862              6             0.599954                     0.807762            0.081835
       4        9015              6251          2764      0.306600             27             0.575080                     0.727220            0.764581
```

## Top Distinctive Topics Per Cluster
### Cluster 1
```text
 topic_id                 topic_display  doc_count  share_in_cluster  lift_vs_global
       25            Paraphrasing tools        138          0.016649        2.601882
       18  AI companionship experiences        251          0.030281        2.591557
       27           AI Image Generation         92          0.011099        2.546523
       23               Skin health app        159          0.019182        2.522556
       20              AI writing tools        201          0.024249        2.466879
       11      App functionality issues        844          0.101822        2.464633
       15           Character AI issues        421          0.050790        2.345594
       21 Search Functionality Feedback        159          0.019182        2.110710
        2   Subscription service issues       1422          0.171553        1.893488
       22   Character-driven narratives        128          0.015442        1.762121
```

### Cluster 2
```text
 topic_id               topic_display  doc_count  share_in_cluster  lift_vs_global
        1           AI video creation       1995          0.320328        3.435358
        5      User Experience Issues       1320          0.211946        3.309950
       24 Customer service excellence        100          0.016057        2.234135
       26        Functionality issues         56          0.008992        1.920029
        0         AI Voice Generation        889          0.142742        1.338490
       13        Best AI Applications        222          0.035645        1.090448
       12        AI photo app reviews        226          0.036288        1.073549
        4        Positive app reviews        296          0.047527        0.777120
       10    App functionality issues        203          0.032595        0.769957
       16           Positive Feedback         80          0.012845        0.677342
```

### Cluster 3
```text
 topic_id               topic_display  doc_count  share_in_cluster  lift_vs_global
        7 Platform usability feedback        778          0.973717        22.24593
```

### Cluster 4
```text
 topic_id               topic_display  doc_count  share_in_cluster  lift_vs_global
       19      Positive AI experience        247          0.039514        3.450168
       17 Positive feedback on Claude        389          0.062230        3.441321
        8  Driverless car experiences       1015          0.162374        3.291279
       14 Exceptional Service Quality        642          0.102704        3.146318
       28     Customer support issues         71          0.011358        3.140538
        3 Translation software issues       1196          0.191329        2.851694
        9         Benefits of ChatGPT        729          0.116621        2.773068
        6   Customer Service Feedback        498          0.079667        1.424696
       13        Best AI Applications        222          0.035514        1.086436
       16           Positive Feedback        124          0.019837        1.046017
```

## Visualizations
- `viz_outlier_rate_by_cluster.png`
- `viz_topic_cluster_share_heatmap.png`
- `viz_topic_cluster_lift_heatmap.png`
- `viz_cluster_overlap_weighted_jaccard.png`
- `viz_topic_overlap_membership_heatmap.png`
- `viz_topic_overlap_signatures.png`

