# Code workflow: where does the code go in Parts 1, 2 and 3?

How to read this file: an indented line is called by the line above it. `file.py: function()` says where the function is. `→` is what comes out. `×34` means it runs 34 times in one run of that part. The numbers were counted while the code was running.

## The big picture

```
terminal: python run_all.py
   │
   ▼
run_all.py: main()
   ├── _setup_logging()          → results/logs/run.log
   ├── checks that ratings.dat and movies.dat exist
   ├── run_part1.py: run_part1()
   ├── run_part2.py: run_part2()
   └── run_part3.py: run_part3()
```

`--parts 3` runs only that part. All settings come from `config.py`. The parts do not pass data to each other: each one reads the files and splits the ratings again. Part 3 borrows `_evaluation_data()` and `FAMILY_INFO` from `run_part2.py`, but it does not need Part 2 to run first.

Every part follows the same main idea:

```
read data → split by time → fit the model → score the movies → top 10 → measures → CSV and figures
```

## What every part does first: the data

```
ratings.dat, movies.dat
   ▼
load_data.py: load_ratings()         → table of ratings
load_data.py: load_movies()          → table of movies (title, year, genres)
   └── both use _read_dat_file()       reads the file, splits lines at "::"
load_data.py: build_id_mappings()    → list of all users and all 3,883 movies
load_data.py: add_matrix_indices()   → adds user_index and movie_index, counted from 0
load_data.py: build_movie_features() → genre table and decade table (Parts 2 and 3 only)
split_data.py: split_ratings_by_time()  → train 80%, validation 10%, test 10%
```

Then the part joins train + validation with `pd.concat`, because the final models learn from both.

| | learns from | measured on |
|---|---|---|
| `val` (choose settings) | train | validation, 490 users |
| `test` (final result) | train + validation | test, 1,154 users |

## How one model is measured

Parts 1 and 2 do this for every model, so it is the most important path in the code. Part 1 starts it in `_evaluate_fitted_model()`. Part 2 prepares the first three lines once in `_evaluation_data()` and does the rest in `_evaluate()`.

```
split_data.py: select_users_to_evaluate()   → which users we measure
split_data.py: find_relevant_movies()       → correct answers: movies rated 4 or 5
split_data.py: build_user_movie_matrix()    → movies each user has already rated
   ▼
evaluate_model.py: recommend_top_movies()   → top 10 movies for each user
   ├── model.score(users)                     a score for every user and every movie
   ├── scores of already rated movies become -infinity
   └── sort from high to low, take the first 10
   ▼
evaluate_model.py: evaluate_lists()         → summary (averages), per_user (one row per user)
   ├── for every user:
   │     ├── metrics.py: precision_at_k()
   │     ├── metrics.py: recall_at_k()
   │     └── metrics.py: ndcg_at_k()
   └── once, for all lists together:
         └── metrics.py: catalogue_coverage()
   ▼
confidence_interval.py: mean_with_confidence_interval()   → the ± part
save_results.py: build_result_row()                       → one row for results.csv
```

In Part 1, `evaluate_model.py: evaluate_model()` calls `recommend_top_movies()` and `evaluate_lists()`. Part 2 calls these two directly, because it also needs the lists themselves for the group results. The ± and the result row are not made for every measurement: the sensitivity runs of Part 1 skip both, and the sparsity runs of Part 2 skip the result row and get their ± over seeds, not users.

## What happens inside fit() and score()?

`models/base.py` says that every model has `fit()`, `score()` and `params()`. So the measuring code does not need to know which model it has.

```
most_popular.py   fit()    counts the ratings of each movie
                           └── is_recent()   only in the 90-day version
                  score()  the same counts for every user

item_knn.py       fit()
                   ├── _compute_movie_similarity()   cosine, jaccard or adjusted cosine
                   │     ├── build_user_movie_matrix()
                   │     └── _cosine_from_dot_products()   not for jaccard
                   ├── _keep_nearest_neighbors()     keeps the k most similar movies
                   └── build_user_movie_matrix()     0/1 table of rated movies
                  score()  sums the similarities to the movies the user rated

user_knn.py       fit()    build_user_movie_matrix(); for pearson a second table of stars minus average
                  score()  similarity to all users → k neighbours → sum for each movie

bpr.py            fit()    random vectors; then for every epoch and every batch of 1,000 ratings:
                           ├── picks a random unrated movie for each rating
                           └── _gradient_step()      changes the vectors a little
                  score()  user vector · movie vector + movie bias

content_based.py  fit()    movie vectors (genres + decade); user profile = weighted sum of them
                  score()  cosine of profile and movie, with _unit_rows()
```

In user-kNN the similarity is calculated in `score()`, not in `fit()`. In item-kNN it is calculated in `fit()`.

## Part 1, step by step

File: `src/experiments/run_part1.py`

```
run_part1()
 │
 ├── 1. DATA             load_* → build_id_mappings → add_matrix_indices
 │
 ├── 2. SPLIT            split_ratings_by_time()
 │    ├── summarize_data.py: summarize_data()
 │    │     ├── _dataset_stats()    numbers about the data (uses _top_share() ×2)
 │    │     ├── _split_stats()      numbers about the three parts
 │    │     └── _plot_all()         4 figures
 │    │                             → results/eda_stats.json, results/figures/*.png
 │    └── select_users_to_evaluate() ×2   only to write the user counts to the log
 │
 ├── 3. MOST POPULAR     for val, then for test:
 │    └── _create_most_popular_models()    3 versions
 │         └── for each: fit() → _evaluate_fitted_model() → save_result()     ×6
 │
 ├── 4. ITEM-KNN         3 similarities × 5 values of k, on validation
 │    ├── for each: fit(train) → _evaluate_fitted_model() → save_result()     ×15
 │    ├── → results/part1_item_knn_grid.csv
 │    ├── takes the highest NDCG: adjusted cosine, k = 50
 │    ├── fit(train + validation) → measured on test → save_result()          ×1
 │    └── save_results_csv()  → results/results.csv (Part 1 rows)
 │
 └── 5. SENSITIVITY      at least 5, 1 or 20 training ratings
      ├── 3 filters × 4 models: _evaluate_fitted_model()                      ×12
      └── → results/part1_sensitivity.csv
```

`_evaluate_fitted_model()` runs 6 + 15 + 1 + 12 = **34 times**. `save_result()` is a small function inside `run_part1()`. It calls `mean_with_confidence_interval()` and `build_result_row()`, and writes one line to the log.

## Part 2, step by step

File: `src/experiments/run_part2.py`

```
run_part2()
 │
 ├── DATA AND SPLIT      as above, plus build_movie_features()
 │    └── _evaluation_data() ×2      once for validation, once for test
 │
 ├── 1. TUNING           for each of the 5 models, for each setting in GRIDS:
 │    │                  (15 + 15 + 15 + 15 + 3 = 63 settings)
 │    ├── _build_model()             creates the model with this setting
 │    ├── model.fit(train)
 │    ├── _evaluate(validation)      recommend_top_movies() → evaluate_lists()
 │    ├── mean_with_confidence_interval(), build_result_row()
 │    └── keeps the setting with the highest NDCG  → best_settings
 │
 ├── 2. TEST             4 models × 1 seed + BPR × 5 seeds = 9 runs
 │    ├── _build_model() → fit(train + validation) → _evaluate(test)
 │    ├── mean_with_confidence_interval(), build_result_row()
 │    └── keeps lists and measures   → test_runs
 │
 ├── 3. COMPARE          each model with item-kNN
 │    ├── mean_with_confidence_interval()   NDCG difference, user by user
 │    └── → results/part2_models.csv
 │
 ├── 4. GROUPS           for the 9 test runs
 │    ├── disaggregate.py: disaggregate()                                     ×9
 │    │     ├── find_relevant_movies() ×2     early and late test period
 │    │     └── evaluate_lists() ×6           6 groups, the same top-10 lists
 │    └── → results/part2_disaggregated.csv
 │
 ├── 5. SPARSITY         100%, 50%, 20% of the training ratings
 │    ├── 100%: uses the 9 test runs again, no new training
 │    ├── 50% and 20%: 2 sizes × 5 models × 5 seeds = 50 runs
 │    │     └── sample() → _build_model() → fit(subsample) → _evaluate(test)
 │    ├── median_popularity()        how well known the recommended movies are ×59
 │    └── → results/part2_sparsity.csv
 │
 └── OUTPUTS
      ├── save_results_csv()                  → results/results.csv (Part 2 rows)
      ├── plot_part2.py: plot_sparsity()      → figures/part2_sparsity.png
      └── plot_part2.py: plot_disaggregated() → figures/part2_disaggregated.png
```

63 + 9 + 50 = **122 models** are trained and measured. Most of the time goes to BPR: `_gradient_step()` runs 216,825 times.

## Part 3, step by step

File: `src/experiments/run_part3.py`

```
run_part3()
 │
 ├── DATA AND SPLIT      as above, plus build_movie_features()
 │    └── run_part2.py: _evaluation_data() ×1    test only, there is no tuning on validation
 │
 ├── 1. BASE MODEL       one time only
 │    ├── ItemKNN(k = 50, adjusted cosine)
 │    ├── fit(train + validation)
 │    ├── score(test users)                      → base_scores
 │    └── beyond_accuracy.py: genre_jaccard_similarity()   → movie × movie similarity
 │
 ├── 2. LAMBDA SWEEP     for each λ from 1.0 to 0.0                           ×11
 │    ├── mmr.py: mmr_rerank()                   → new top-10 lists
 │    ├── evaluate_model.py: evaluate_lists()    precision, recall, NDCG, coverage
 │    └── beyond_accuracy.py:
 │          ├── intra_list_diversity()           how different the movies in a list are
 │          ├── gini()                           how unequally movies are recommended
 │          ├── calibration_error()              distance from the user's genre mix
 │          └── long_tail_share()                share of less known movies
 │                                               → runs[λ]
 │
 ├── 3. COMPARE          each λ with λ = 1, user by user
 │    ├── mean_with_confidence_interval()        11 for the scores + 10 for the differences
 │    ├── build_result_row()                                                  ×11
 │    └── → results/part3_tradeoff.csv
 │
 ├── 4. GROUPS           only λ = 1.0 and λ = 0.5
 │    ├── disaggregate.py: disaggregate()                                     ×2
 │    └── → results/part3_disaggregated.csv
 │
 └── OUTPUTS
      ├── save_results_csv()             → results/results.csv (Part 3 rows)
      └── plot_part3.py: plot_frontier() → figures/part3_frontier.png
```

Inside `mmr_rerank()`, for every user:

```
already rated movies get -infinity
   ▼
take the 100 movies with the highest scores       (the pool)
   ▼
scale their scores to 0–1                         (relevance)
   ▼
take the similarities between these 100 movies
   ▼
place 1:       the movie with the highest relevance
places 2–10:   the movie with the highest  λ · relevance − (1 − λ) · highest similarity to a picked movie
   ▼
top 10
```

Part 3 does not use `recommend_top_movies()`. `mmr_rerank()` takes its place, and after that the path is the same: `evaluate_lists()`.

## How the three parts differ

| | Part 1 | Part 2 | Part 3 |
|---|---|---|---|
| Models | Most Popular, item-kNN | these 2 + user-kNN, BPR, content-based | item-kNN + MMR |
| Who makes the top 10? | `recommend_top_movies()` | `recommend_top_movies()` | `mmr_rerank()` |
| Who calculates the main measures? | `evaluate_lists()` | `evaluate_lists()` | `evaluate_lists()` |
| What is tried? | 15 settings for item-kNN | 63 settings for 5 models | 11 values of λ |
| Where is it tried? | validation | validation | test (our limitation) |
| Extra analysis | user filter | groups, sparsity | variety, popularity, groups |

## How results.csv is kept

`save_results_csv()` reads the old file, removes only the rows of the part that is running, and adds that part's new rows at the end. So running one part does not delete the results of the others, but it can change the order of the rows. Running all three parts in order gives the usual order again.

## Where the tests fit in

The tests are not part of `run_all.py`. `python -m pytest tests -q` runs them separately: `test_metrics.py` tests `metrics.py`, `test_models.py` tests the three new Part 2 models, `test_mmr.py` tests `mmr.py`, and `test_beyond_accuracy.py` tests `beyond_accuracy.py`.
