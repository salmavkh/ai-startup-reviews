# Cluster Topic Comparison Report

## Inputs
- run_dir: `/Users/salmavkh/ubc26/fourth year/honours/week 5/get_ai_startup_reviews/topic_modelling_2/bertopic_pasted_style_n30`
- doc_topics_file: `doc_topics_all_n30.csv`
- topics_file: `topics_all_n30.csv`
- total_docs_joined: **33193**
- non_outlier_docs: **29533**

## Cluster Summary
```text
 cluster  docs_total  docs_non_outlier  outlier_docs  outlier_rate  active_topics  avg_probability_all  avg_probability_non_outlier  topic_entropy_norm
       1       13050             11252          1798      0.137778             29             0.569430                     0.622579            0.852078
       2        9665              8866           799      0.082669             27             0.558397                     0.587292            0.717450
       3        1463              1365            98      0.066986             21             0.599954                     0.616471            0.406725
       4        9015              8050           965      0.107044             29             0.575080                     0.617314            0.819898
```

## Top Distinctive Topics Per Cluster
### Cluster 1
```text
 topic_id                          topic_display  doc_count  share_in_cluster  lift_vs_global
       18                 AI companion criticism        265          0.023551        2.547775
       25 Negative Experience with Writing Tools        216          0.019197        2.342698
       23                  Skin cancer detection        178          0.015819        2.335973
       11                   App usability issues        965          0.085763        2.302568
       20                        AI Writing Tool        252          0.022396        2.154468
       15                    Character AI Issues        860          0.076431        2.044595
        2       Subscription and Customer Issues       1717          0.152595        1.856857
       21                        AI Search Tools        293          0.026040        1.671813
       27                    AI-generated images        148          0.013153        1.560056
       12                 App performance issues        557          0.049502        1.553615
```

### Cluster 2
```text
 topic_id                topic_display  doc_count  share_in_cluster  lift_vs_global
        1            AI Video Creation       2907          0.327882        3.227778
        5     User Experience Feedback       1344          0.151590        3.175119
       24 Customer service experiences        262          0.029551        1.770248
        0    Text-to-Speech Technology       1066          0.120235        1.335925
       12       App performance issues        323          0.036431        1.143386
       26       User experience issues        248          0.027972        1.122416
       27          AI-generated images         82          0.009249        1.096969
       13          Positive AI reviews        222          0.025039        1.048923
       10      Login and access issues        246          0.027746        0.755937
        6  User Experience and Support        415          0.046808        0.742019
```

### Cluster 3
```text
 topic_id                  topic_display  doc_count  share_in_cluster  lift_vs_global
        7 Business intelligence software        974          0.713553       17.575783
       24   Customer service experiences         47          0.034432        2.062651
       26         User experience issues         60          0.043956        1.763796
        6    User Experience and Support        120          0.087912        1.393617
       21                AI Search Tools         29          0.021245        1.364002
       16          Positive app feedback         44          0.032234        0.906647
```

### Cluster 4
```text
 topic_id                       topic_display  doc_count  share_in_cluster  lift_vs_global
       19             Positive AI Experiences        410          0.050932        3.642047
       17            AI programming assistant        449          0.055776        3.636301
        8             Ride-sharing experience       1078          0.133913        3.292967
       28           Customer support failures         88          0.010932        2.961883
       14         Robot delivery frustrations        696          0.086460        2.891747
        3                AI translation tools       1235          0.153416        2.810694
        9 Benefits and limitations of ChatGPT        953          0.118385        2.768224
       22       Conversational AI experiences        234          0.029068        1.320730
        6         User Experience and Support        645          0.080124        1.270160
       13                 Positive AI reviews        222          0.027578        1.155249
```

## Visualizations
- `viz_outlier_rate_by_cluster.png`
- `viz_topic_cluster_share_heatmap.png`
- `viz_topic_cluster_lift_heatmap.png`
- `viz_cluster_overlap_weighted_jaccard.png`
- `viz_topic_overlap_membership_heatmap.png`
- `viz_topic_overlap_signatures.png`

