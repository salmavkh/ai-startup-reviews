# Cluster Topic Comparison Report

## Inputs
- run_dir: `/Users/salmavkh/ubc26/fourth year/honours/week 5/get_ai_startup_reviews/topic_modelling_2/best_config_output`
- doc_topics_file: `doc_topics.csv`
- topics_file: `topic_info.csv`
- total_docs_joined: **32098**
- non_outlier_docs: **21512**

## Cluster Summary
```text
 cluster  docs_total  docs_non_outlier  outlier_docs  outlier_rate  active_topics  avg_probability_all  avg_probability_non_outlier  topic_entropy_norm
       1       12533              8223          4310      0.343892            149             0.252721                     0.365029            0.827001
       2        9420              6588          2832      0.300637            145             0.258313                     0.351600            0.725752
       3        1463              1087           376      0.257006             22             0.330840                     0.431778            0.677515
       4        8682              5614          3068      0.353375            141             0.264207                     0.383791            0.784388
```

## Top Distinctive Topics Per Cluster
### Cluster 1
```text
 topic_id                                                                                                                                topic_display  doc_count  share_in_cluster  lift_vs_global
       28                    team, helpful, review provided promotion, provided promotion, useful, review, review provided, use, great, notes meetings        182          0.022133        2.616077
       87 texts, best app paraphrasing, paraphrasing best app, good app, best paraphrasing app, app paraphrasing, app good, simple easy use, apps, use         61          0.007418        2.616077
      112                                     app, ads app, app really, app ads, app anymore, chat ad, enjoy app, time click chat, app store, ads time         44          0.005351        2.616077
       40                               quillbot premium, premium, microsoft, software, use, check, microsoft word, version, quillbot ai, ai generated        142          0.017269        2.597783
       19            experience, experience replika, subscription, replika good, great, replika app, conversations, replika best, support, use replika        249          0.030281        2.595232
       63                  used app, app years ago, app regularly, app, app years, use app, came high risk, app check, skinvision app, skin vision app         87          0.010580        2.586349
       78  perplexity good app, perplexity best app, ios app, app perplexity, ai tools, reliable, chat gpt google, app students, tried perplexity, use         67          0.008148        2.577605
       96                            app used, characters app, app just, app, ve using app, used love app, app years, love app, using app, app anymore         53          0.006445        2.567631
```

### Cluster 2
```text
 topic_id                                                                                                                                                    topic_display  doc_count  share_in_cluster  lift_vs_global
       23                support, service, elevenlabs offers, love elevenlabs, elevenlabs delivers, youtube, credits, elevenlabs incredibly, like best elevenlabs, pricing        232          0.035216        3.265331
      113                                                                                service, free, help, use, clients, great, need, editing, easy use, able translate         44          0.006679        3.265331
       11                                                                      voice, great, easy use, heygen easy use, quality, lip syncing, lip sync, free, syncing, use        323          0.049029        3.265331
       37                                         app better shazam, app shazam, shazam app, app, shazam google, use shazam, used app, using shazam, shazam works, youtube        152          0.023072        3.265331
       50 ai customer, ai customer support, ai, ai support, ai offers, leonardo ai customer, experience leonardo ai, leonardo ai amazing, leonardo ai support, leonardo ai        112          0.017001        3.265331
      106          speech text, speech text api, recordings, video interviews, assemblyai speech text, developer friendly, interviews, audio, speech recognition, text api         47          0.007134        3.265331
        4                                      studio, synthesia easy use, software, voice, voices, easy use, create professional, use synthesia, synthesia easy, platform        815          0.123710        3.257337
        7                                                                  great app, great, used great, used work, used app, good app, working, trying, works, doesn work        492          0.074681        3.206672
```

### Cluster 3
```text
 topic_id                                                                                                             topic_display  doc_count  share_in_cluster  lift_vs_global
       58                                      apps, product, use, analytics, easy use, sharing, using, data, technologies, analyst         98          0.090156       19.790248
       22                                       bi tools, support, charts, bi tool, easy use, ui, build, tools, company, dashboards        233          0.214351       19.705675
       72                                          apps, ui, native, use, features, easy use, tableau, collaborate, using, analyses         70          0.064397       19.511512
       84 use, users, non technical users, metabase does, metabase works, dislike metabase, sharing, metabase, user, metabase great         63          0.057958       19.481026
       47                      reviews, user friendly, ui, friendly, great, data place, reporting, profile, helpful, charthop great        115          0.105796       19.451954
       49                                       use, platform, user, friendly, users, easy use, user friendly, using, reporting, ui        111          0.102116       19.439979
       93                         collaborative, onboarding, tool, tools, access, gsheet, support, real time, access rights, google         53          0.048758       18.401459
       12                           customer, support, functionality, great, results, easy use, reporting, business, helps, reports        293          0.269549       17.952145
```

### Cluster 4
```text
 topic_id                                                                                                               topic_display  doc_count  share_in_cluster  lift_vs_global
       95       software, ai tool, prompt ai, chatgpt best ai, applications, chatgpt ai, powerful ai tool, assistant, ai, assignments         54          0.009619        3.831849
       45                                service, pro, alternative, use, technical, machine, great, translation app, version, quality        120          0.021375        3.831849
       90 ai assistant, text sounds, useful, conversations, ai tools, ai helps, assistant, ai tool, ai excellent, claude ai assistant         60          0.010688        3.831849
       82                                            use, plan, chat bots claude, llm, just, llms, better, limit, like chatgpt, sorry         65          0.011578        3.831849
       39                                                  legit, legit best, way, verify, use, tell, really, just, seriously, helped        143          0.025472        3.805239
       16                               helped, voice, helpful, incredible, pi helped, great, listens, pi amazing, pi great, friendly        276          0.049163        3.763667
       34                            service, charge, use, refund, customer, great service, convenient, app, delivery service, unlock        155          0.027610        3.759092
       98                   easy use app, drone apps, telemetry data, drone app, app, telemetry, sd, phone, skydio app, ve used drone         51          0.009084        3.758160
```

## Visualizations
- `viz_outlier_rate_by_cluster.png`
- `viz_topic_cluster_share_heatmap.png`
- `viz_topic_cluster_lift_heatmap.png`
- `viz_cluster_overlap_weighted_jaccard.png`
- `viz_topic_overlap_membership_heatmap.png`
- `viz_topic_overlap_signatures.png`

