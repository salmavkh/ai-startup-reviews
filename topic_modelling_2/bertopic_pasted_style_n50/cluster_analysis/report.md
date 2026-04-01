# Cluster Topic Comparison Report

## Inputs
- run_dir: `/Users/salmavkh/ubc26/fourth year/honours/week 5/get_ai_startup_reviews/topic_modelling_2/bertopic_pasted_style_n50`
- doc_topics_file: `doc_topics_all_n50.csv`
- topics_file: `topics_all_n50.csv`
- total_docs_joined: **33193**
- non_outlier_docs: **21567**

## Cluster Summary
```text
 cluster  docs_total  docs_non_outlier  outlier_docs  outlier_rate  active_topics  avg_probability_all  avg_probability_non_outlier  topic_entropy_norm
       1       13050              8289          4761      0.364828             41             0.546943                     0.742306            0.862556
       2        9665              6228          3437      0.355613             41             0.515797                     0.708094            0.740992
       3        1463               799           664      0.453862             10             0.552154                     0.784153            0.625040
       4        9015              6251          2764      0.306600             38             0.561599                     0.723418            0.732669
```

## Top Distinctive Topics Per Cluster
### Cluster 1
```text
 topic_id                                                                                                                topic_display  doc_count  share_in_cluster  lift_vs_global
       25           otter, meetings, meeting, notes, transcription, transcribe, recording, interviews, summary, action, transcript, ve        288          0.034745        2.601882
       40             paraphrasing, grammar, writing, keyboard, sentences, paraphrase, word, plagiarism, content, text, words, checker        138          0.016649        2.601882
       26                     companion, pro, ve, money, years, talk, conversations, friend, feel, relationship, company, subscription        251          0.030281        2.591557
       46                  images, discord, image, art, create, prompts, prompt, generated, create images, creative, quality, generate         92          0.011099        2.546523
       35                               skin, doctor, doctors, checked, check, care, medical, dr, risk, cancer, high risk, appointment        159          0.019182        2.522556
       11                                            book, read, page, scan, reading, books, kindle, skips, words, cover, reads, pages        638          0.076969        2.492494
       14 transcription, meeting, notes, recording, meetings, transcript, transcribe, audio, record, minutes, transcribing, recordings        526          0.063458        2.479330
       30                                 copy, writing, content, blog, tool, posts, tools, write, ideas, social, writer, social media        201          0.024249        2.466879
       28              keyboard, grammar, paraphrase, paraphrasing, word, checker, typing, grammarly, copy, sentence, words, sentences        206          0.024852        2.382168
       17                                          bots, character, characters, chats, filter, chat, bot, just, old, site, delete, don        421          0.050790        2.345594
```

### Cluster 2
```text
 topic_id                                                                                                         topic_display  doc_count  share_in_cluster  lift_vs_global
        8          videos, video, avatars, content, create, training, time, production, professional, avatar, quality, creating        832          0.133590        3.462909
       21                videos, video, avatars, avatar, content, quality, create, professional, creation, time, lip, realistic        335          0.053789        3.462909
       23                 videos, video, easy, create, training, creating, time, content, ease, professional, product, creation        252          0.040462        3.435642
       37 sql, cloud, transformations, documentation, models, transformation, warehouse, code, tests, engineering, testing, ide        156          0.025048        3.397572
       12                   avatar, avatars, video, videos, create, easy, content, time, creating, templates, training, quality        457          0.073378        3.396029
       39                              video, credits, videos, month, plan, pay, money, paid, scam, generate, watermark, second        119          0.019107        3.323276
        2                         song, songs, music, identify, lyrics, years, recognize, doesn, play, anymore, search, spotify       1320          0.211946        3.309950
        7               voice, voices, audio, speech, quality, text, cloning, natural, text speech, clone, sound, voice cloning        776          0.124599        3.005836
       34                images, image, art, generator, mark, fin, support, generation, quality, pictures, generate, generating        146          0.023443        2.619610
       36                      customer, customer service, service, anna, fin, support, mark, helpful, quick, kind, fast, rohan        100          0.016057        2.234135
```

### Cluster 3
```text
 topic_id                                                                                                      topic_display  doc_count  share_in_cluster  lift_vs_global
       41            reports, sql, query, queries, analytics, analysis, report, visualization, easy, company, team, platform        126          0.157697       26.992491
       43      org, chart, hr, planning, compensation, employees, team, employee, reporting, headcount, organization, people        124          0.155194       26.776551
       29                    python, sql, notebook, sql python, analysis, charts, code, dashboards, easy, cells, tool, share        208          0.260325       26.735419
       18 dashboards, reports, easy, sql, analytics, team, visualizations, dashboard, visualization, reporting, users, excel        317          0.396746       26.409320
```

### Cluster 4
```text
 topic_id                                                                                                                 topic_display  doc_count  share_in_cluster  lift_vs_global
       27                         pi, friend, talk, talking, conversation, life, companion, conversations, love, real, person, personal        247          0.039514        3.450168
       19                                     claude, gemini, chatgpt, responses, coding, limit, better, limits, far, writing, chat, ve        389          0.062230        3.441321
        6                                           ride, car, smooth, safe, uber, driver, experience, driving, cars, felt, drive, trip        933          0.149256        3.384865
        9                                 delivery, robot, order, service, food, robots, address, items, location, ordered, house, cute        642          0.102704        3.146318
       48                        support, chatgpt, chatgpt plus, service, plus, refund, despite, received, repeated, account, 4o, email         71          0.011358        3.140538
        1    translation, translate, language, english, translations, translator, languages, google, translating, french, text, spanish       1196          0.191329        2.851694
        5                             chatgpt, gpt, information, chat gpt, helps, answers, chat, writing, code, tasks, responses, ideas        729          0.116621        2.773068
       42 experience, safe, amazing experience, fun, comfortable, futuristic, amazing, cool, felt, technology, cool experience, awesome         82          0.013118        2.503662
       15                                       answers, amazing, world, better, far, ve, information, love, seen, human, worst, answer        216          0.034554        1.455540
        3                              easy, helpful, helps, useful, accurate, content, help, information, work, answers, love, writing        498          0.079667        1.424696
```

## Visualizations
- `viz_outlier_rate_by_cluster.png`
- `viz_topic_cluster_share_heatmap.png`
- `viz_topic_cluster_lift_heatmap.png`
- `viz_cluster_overlap_weighted_jaccard.png`
- `viz_topic_overlap_membership_heatmap.png`
- `viz_topic_overlap_signatures.png`

