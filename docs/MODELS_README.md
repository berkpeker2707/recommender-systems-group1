# The models: logic, settings and code

Use this file when somebody says "show me the code". Every model has the same four parts: the idea, the settings, the code with an explanation, and questions somebody may ask. The line numbers and code below are copied from the repo.

| Model | File | Final setting | Show these lines first |
|---|---|---|---|
| Most Popular | [most_popular.py](recommender-systems-group1/src/models/most_popular.py) | ratings of 4 or 5, all time | 42 and 47 |
| Item-kNN | [item_knn.py](recommender-systems-group1/src/models/item_knn.py) | adjusted cosine, k = 50 | 38–45 and 84 |
| User-kNN | [user_knn.py](recommender-systems-group1/src/models/user_knn.py) | Pearson, k = 200 | 45–49 and 73 |
| BPR | [bpr.py](recommender-systems-group1/src/models/bpr.py) | 10 epochs, regularization 0.03 | 63–76 |
| Content-based | [content_based.py](recommender-systems-group1/src/models/content_based.py) | centered, decade weight 0.25 | 41, 60 and 64 |
| MMR (Part 3, not a model: it re-orders a list) | [mmr.py](recommender-systems-group1/src/models/mmr.py) | λ = 0.8 | 28 and 35–42 |

## What all models share

Every model is a class that inherits from `Recommender` in [base.py](recommender-systems-group1/src/models/base.py) and has three functions. `fit()` learns from the training ratings. `score()` returns a table with one row per user and one column per movie, where a higher score means "recommend earlier". `params()` returns the settings, so that they can be saved in `results.csv`. Because of this, the same evaluation code works for every model.

The models do not make the top 10 themselves. [evaluate_model.py](recommender-systems-group1/src/evaluation/evaluate_model.py#L13) does it for all of them: it gives the movies a user has already rated a score of −infinity, sorts the rest and takes the first 10. If two movies have the same score, the one with the lower index comes first.

```python
scores = np.asarray(model.score(users), dtype=np.float64)
# movies the user already saw in training get -inf, so they can never be in the top 10
scores[seen_movies[users].nonzero()] = -np.inf
# sort from highest score to lowest (that's why -scores) and take the first 10
# stable: if two movies have the same score, the lower movie index comes first
return np.argsort(-scores, axis=1, kind="stable")[:, :list_size]
```

Many models start from a user × movie table, made by `build_user_movie_matrix()` in [split_data.py](recommender-systems-group1/src/split_data.py). With `"binary"` a rated movie is 1. With `"rating"` it is the number of stars. The table is **sparse**: it stores only the filled cells, because about 96% are empty.

## How config.py reaches a model

`config.py` only holds values. In [run_part2.py](recommender-systems-group1/src/experiments/run_part2.py#L57), `GRIDS` builds all combinations from them. `_build_model()` then creates a model from one combination. This is the BPR case:

```python
case "bpr":
    return BPR(
        config.BPR_FACTORS,
        settings["reg"],
        config.BPR_LEARNING_RATE,
        settings["epochs"],
        seed=seed,
    )
```

Every combination is trained on train and measured on validation, and the one with the highest NDCG@10 wins. The winner is trained again on train + validation and measured on test. The final settings are therefore not written in `config.py`, they are found by the code. Part 3 is the exception: `PART3_BASE_MODEL` holds the item-kNN setting that won.

Note that the default values inside the classes, such as `n_epochs: int = 20` in BPR, are not our final settings. `_build_model()` gives the models their real values.

---

## 1. Most Popular

**Idea.** Count how many ratings each movie has. Recommend the movies with the highest counts. It is not personal.

**Settings.**

```python
MOST_POPULAR_VARIANTS = {
    # name: (time window in days before the train cut, or None = all time; positives only?)
    "pop_alltime_count": (None, False), # all time, count all ratings
    "pop_alltime_positive": (None, True), # all time, count only positives (4 & 5's for example)
    "pop_recent90_count": (90, False), # last 90 days with positive and negative ratings
}
```

**Code: fit()** ([line 23](recommender-systems-group1/src/models/most_popular.py#L23))

```python
def fit(self, training_ratings: pd.DataFrame, _n_users: int, n_movies: int) -> Self:
    movies = training_ratings["movie_index"].to_numpy()
    is_positive = training_ratings["rating"].to_numpy() >= self.relevant_threshold

    def is_recent(days: int) -> np.ndarray:
        # window ends at the last train interaction, not "now"
        unix_times = training_ratings["unix_time"].to_numpy()
        return unix_times >= unix_times.max() - days * SECONDS_PER_DAY

    match self.window_days, self.positives_only:
        case None, False:
            counted_movies = movies
        case None, True:
            counted_movies = movies[is_positive]
        case days, False:
            counted_movies = movies[is_recent(days)]
        case days, True:
            counted_movies = movies[is_recent(days) & is_positive]

    self.rating_counts = np.bincount(counted_movies, minlength=n_movies).astype(np.float32)
    return self
```

Line 25 marks the ratings of 4 or 5. Lines 32–40 choose which ratings are counted, depending on the version. Line 42 does the real work: `np.bincount` counts how many times each movie index appears. The 90-day window ends at the last training rating, not today.

**Code: score()** ([line 47](recommender-systems-group1/src/models/most_popular.py#L47))

```python
def score(self, user_indices: np.ndarray) -> np.ndarray:
    # same scores for everyone, one row per user
    return np.tile(self.rating_counts, (len(user_indices), 1))
```

`np.tile` copies the same counts once for every user.

**Why are the lists not exactly the same for everyone?** Because movies a user has already rated are removed later, in `recommend_top_movies()`.

**Why is there a case with a window and only positives?** The class supports it (line 39), but no version in `config.py` uses it.

---

## 2. Item-kNN

**Idea.** Two movies are similar if the same users rated them in a similar way. A movie's score is the sum of its similarities to the movies the user rated.

**Settings.**

```python
ITEM_KNN_NEIGHBOR_COUNTS = [10, 20, 50, 100, 200]
ITEM_KNN_SIMILARITY_MEASURES = ["cosine", "jaccard", "adjusted_cosine"]
```

k is how many similar movies each movie keeps.

**Code: similarity** ([line 23](recommender-systems-group1/src/models/item_knn.py#L23))

```python
match similarity_measure:
    case "cosine":
        # binary ratings, so the dot product is just the co-rating count
        similarity = _cosine_from_dot_products((rated_matrix.T @ rated_matrix).toarray())
    case "jaccard":
        rated_both_counts = (rated_matrix.T @ rated_matrix).toarray()
        rating_counts = np.diag(rated_both_counts)
        rated_either_counts = rating_counts[:, None] + rating_counts[None, :] - rated_both_counts
        similarity = rated_both_counts / np.maximum(rated_either_counts, 1e-12)
    case "adjusted_cosine":
        # center per user so harsh and generous raters are comparable
        rating_matrix = build_user_movie_matrix(training_ratings, n_users, n_movies, values="rating")
        ratings_per_user = np.diff(rating_matrix.indptr)
        user_means = np.asarray(rating_matrix.sum(axis=1)).ravel() / np.maximum(ratings_per_user, 1)
        centered_ratings = rating_matrix.copy()
        centered_ratings.data = centered_ratings.data - np.repeat(user_means, ratings_per_user).astype(np.float32)
        similarity = _cosine_from_dot_products((centered_ratings.T @ centered_ratings).toarray())
    case _:
        raise ValueError(f"unknown similarity {similarity_measure!r}")

np.fill_diagonal(similarity, 0.0)
return similarity.astype(np.float32)
```

`rated_matrix.T @ rated_matrix` gives a movie × movie table. With 0/1 values, each cell is the number of users who rated both movies, and the diagonal is the number of users who rated that movie. Cosine and Jaccard are calculated from these counts. Adjusted cosine uses the stars: line 42 finds each user's average, line 44 subtracts it from that user's ratings, and line 45 takes the cosine of the result. Line 49 sets the diagonal to 0, because a movie must not be its own neighbour.

`_cosine_from_dot_products()` divides each dot product by the lengths of the two columns:

```python
def _cosine_from_dot_products(dot_products: np.ndarray) -> np.ndarray:
    norm = np.sqrt(np.diag(dot_products))
    return dot_products / np.maximum(np.outer(norm, norm), 1e-12)
```

The `1e-12` prevents a division by zero for movies without ratings.

**Code: keep k neighbours** ([line 53](recommender-systems-group1/src/models/item_knn.py#L53))

```python
n_movies = similarity.shape[0]
n_neighbors = min(n_neighbors, n_movies - 1)
neighbor_columns = np.argpartition(-similarity, n_neighbors, axis=1)[:, :n_neighbors]
neighbor_values = np.take_along_axis(similarity, neighbor_columns, axis=1)
neighbor_values = np.where(neighbor_values > 0, neighbor_values, 0.0)
neighbor_rows = np.repeat(np.arange(n_movies), n_neighbors)
neighbors = sp.csr_matrix((neighbor_values.ravel(), (neighbor_rows, neighbor_columns.ravel())),
                          shape=similarity.shape)
neighbors.eliminate_zeros()
return neighbors
```

Line 57 finds the k most similar movies of each row. `argpartition` is faster than a full sort, because we do not need the neighbours in order. Line 59 sets negative similarities to 0, so a movie can have fewer than k neighbours.

**Code: score()** ([line 84](recommender-systems-group1/src/models/item_knn.py#L84))

```python
def score(self, user_indices: np.ndarray) -> np.ndarray:
    # sum each movie's similarity to everything the user rated
    return np.asarray((self.rated_matrix[user_indices] @ self.neighbor_similarity.T).todense())
```

This one matrix multiplication does the sum: for each user and each candidate movie, it adds the similarities of the candidate's neighbours that the user rated. `rated_matrix` is 0/1, so the stars do not count here.

**Do the stars matter or not?** For the similarity, yes (adjusted cosine). For the score, no: having rated the movie is enough.

**Why is the sum not divided by anything?** Dividing gives a predicted star, but we only need a ranking. The result is that movies similar to many of the user's movies get high scores.

**Why does it collapse with 20% of the data?** Rare movies may share only one to three users with another movie. If those agree, the similarity is almost 1. We do not shrink such similarities and do not ask for a minimum number of shared users.

---

## 3. User-kNN

**Idea.** Find the k users most similar to you and recommend what they rated. A movie's score is the sum of the similarities of the neighbours who rated it.

**Settings.**

```python
USER_KNN_NEIGHBOR_COUNTS = [10, 20, 50, 100, 200]
USER_KNN_SIMILARITY_MEASURES = ["cosine", "jaccard", "pearson"]
```

**Code: fit()** ([line 25](recommender-systems-group1/src/models/user_knn.py#L25))

```python
def fit(self, training_ratings: pd.DataFrame, n_users: int, n_movies: int) -> Self:
    # user x movie table, 1 = rated; and how many movies each user rated
    self.rated_matrix = build_user_movie_matrix(training_ratings, n_users, n_movies, "binary")
    self.rating_counts = np.asarray(self.rated_matrix.sum(axis=1)).ravel()
    self.compare_matrix = self.rated_matrix
    if self.similarity_measure == "pearson":
        # pearson = cosine after subtracting each user's mean rating
        ratings = build_user_movie_matrix(training_ratings, n_users, n_movies, "rating")
        ratings_per_user = np.diff(ratings.indptr)
        user_means = np.asarray(ratings.sum(axis=1)).ravel() / np.maximum(ratings_per_user, 1)
        ratings.data -= np.repeat(user_means, ratings_per_user).astype(np.float32)
        self.compare_matrix = ratings
    # length of each user's row, for cosine and pearson
    squared = self.compare_matrix.multiply(self.compare_matrix)
    self.row_lengths = np.sqrt(np.asarray(squared.sum(axis=1)).ravel())
    return self
```

There are two tables. `rated_matrix` is always 0/1 and is used for the score. `compare_matrix` is used for the similarity: it is the same 0/1 table for cosine and Jaccard, and stars minus the user's average for Pearson (lines 30–36). Line 39 calculates the length of each user's row.

**Code: score()** ([line 42](recommender-systems-group1/src/models/user_knn.py#L42))

```python
user_indices = np.asarray(user_indices)
# 1. similarity to every other user; with 0/1 rows the dot product = movies rated by both
dot_products = (self.compare_matrix[user_indices] @ self.compare_matrix.T).toarray()
match self.similarity_measure:
    case "cosine" | "pearson":
        lengths = np.outer(self.row_lengths[user_indices], self.row_lengths)
        similarity = dot_products / np.maximum(lengths, 1e-12)
    case "jaccard":
        # rated both / rated at least one
        counts = self.rating_counts
        rated_either = counts[user_indices][:, None] + counts[None, :] - dot_products
        similarity = dot_products / np.maximum(rated_either, 1e-12)
    case _:
        raise ValueError(f"unknown similarity {self.similarity_measure!r}")
similarity[np.arange(len(user_indices)), user_indices] = 0.0  # not your own neighbour

# 2. keep the n_neighbors most similar users; every other user gets weight 0
n_neighbors = min(self.n_neighbors, similarity.shape[1] - 1)
neighbor_columns = np.argsort(-similarity, axis=1, kind="stable")[:, :n_neighbors]
neighbor_weights = np.zeros_like(similarity)
np.put_along_axis(
    neighbor_weights,
    neighbor_columns,
    np.take_along_axis(similarity, neighbor_columns, axis=1),
    axis=1,
)
neighbor_weights = neighbor_weights.clip(min=0)  # drop negative similarities

# 3. movie score = sum of the similarities of the neighbours who rated it
# example: neighbours A (0.5) and B (0.3) rated the movie, C did not -> 0.8
return neighbor_weights @ self.rated_matrix
```

Step 1 finds the similarity of each user to every other user. Cosine and Pearson share the same formula (lines 47–49), because Pearson is the cosine of the centred ratings. Line 57 makes sure that users are not their own neighbours. Step 2 keeps the k highest similarities and sets the rest to 0. Step 3 multiplies the neighbour weights by the 0/1 table, which is exactly the sum we want.

**Where is the similarity calculated?** In `score()`, only for the users we ask about. Item-kNN does it in `fit()`.

**Why does Pearson use `rated_matrix` for the score?** The stars help to find people with the same taste. After that, the score only asks whether they rated the movie. A neighbour who gave the movie 1 star still adds to its score.

**Is this the textbook Pearson?** Almost. The textbook often uses only the movies both users rated. We use each user's average over everything they rated, and the row length includes all rated movies.

---

## 4. BPR matrix factorization

**Idea.** Every user and every movie has a vector of 64 numbers, and every movie has a bias. Score = user vector · movie vector + movie bias. Training takes a movie *i* the user rated and a random movie *j* the user did not rate, and makes *i* score higher than *j*.

**Settings.**

```python
BPR_FACTORS = 64 # fixed num; the length of every user and movie vector
BPR_LEARNING_RATE = 0.05 # fixed num
BPR_EPOCHS = [5, 10, 20] # how many times training goes over all ratings
BPR_REGULARIZATIONS = [0.001, 0.003, 0.01, 0.03, 0.1] # tuned: penalty on large vectors
```

The first two are fixed and the last two are tuned. The batch size (1,000) is not in `config.py`; it is a default value in the class, on line 25.

**Code: fit()** ([line 32](recommender-systems-group1/src/models/bpr.py#L32))

```python
def fit(self, training_ratings: pd.DataFrame, n_users: int, n_movies: int) -> Self:
    rng = np.random.default_rng(self.seed)
    # small random start values (all zeros would give every movie the same update)
    self.user_factors = rng.normal(0, 0.1, (n_users, self.n_factors)).astype(np.float32)
    self.movie_factors = rng.normal(0, 0.1, (n_movies, self.n_factors)).astype(np.float32)
    self.movie_bias = np.zeros(n_movies, dtype=np.float32)

    # every training rating is a pair (u, i); has_rated[u, j] = True if u rated j
    users = training_ratings["user_index"].to_numpy()
    movies = training_ratings["movie_index"].to_numpy()
    has_rated = np.zeros((n_users, n_movies), dtype=bool)
    has_rated[users, movies] = True

    for _ in range(self.n_epochs):
        order = rng.permutation(len(users))  # every pair once per epoch, in a new order
        for start in range(0, len(order), self.batch_size):
            batch = order[start : start + self.batch_size]
            u, i = users[batch], movies[batch]
            # a random movie j for each user, drawn again while the user has rated it
            j = rng.integers(n_movies, size=len(u))
            while has_rated[u, j].any():
                redraw = has_rated[u, j]
                j[redraw] = rng.integers(n_movies, size=redraw.sum())
            self._gradient_step(u, i, j)
    return self
```

Lines 35–37 give the vectors small random values and the biases 0. Line 42 makes a table that says which movies each user rated. Each epoch goes over all ratings once, in a new random order (line 46), in batches of 1,000. Line 51 picks a random movie *j* for each rating, and lines 52–54 draw again if the user has already rated it. Line 55 does the learning.

**Code: one learning step** ([line 58](recommender-systems-group1/src/models/bpr.py#L58))

```python
p_u, q_i, q_j = self.user_factors[u], self.movie_factors[i], self.movie_factors[j]
b_i, b_j = self.movie_bias[i], self.movie_bias[j]
# how much higher i scores than j
score_difference = (p_u * (q_i - q_j)).sum(axis=1) + b_i - b_j
# sigmoid(-difference): big when i is not above j yet, almost 0 when it already is
weight = (1.0 / (1.0 + np.exp(score_difference)))[:, None]

learning_rate, regularization = self.learning_rate, self.regularization
# move u towards i and away from j; raise b_i, lower b_j; shrink everything a little
# np.add.at instead of "+=": it also adds correctly when a user or movie appears twice
np.add.at(
    self.user_factors, u, learning_rate * (weight * (q_i - q_j) - regularization * p_u)
)
np.add.at(self.movie_factors, i, learning_rate * (weight * p_u - regularization * q_i))
np.add.at(self.movie_factors, j, learning_rate * (-weight * p_u - regularization * q_j))
np.add.at(self.movie_bias, i, learning_rate * (weight[:, 0] - regularization * b_i))
np.add.at(self.movie_bias, j, learning_rate * (-weight[:, 0] - regularization * b_j))
```

Line 63 is how much higher *i* scores than *j*. Line 65 turns this into a weight between 0 and 1: if *i* is already far above *j* the weight is almost 0, and if it is below the weight is large. Then everything moves a little: the user vector moves towards *i* and away from *j*, the bias of *i* goes up, the bias of *j* goes down, and the regularization part pulls every number towards 0. The difference in line 63 is `p_u · q_i + b_i − (p_u · q_j + b_j)`, written in a shorter way.

**Code: score()** ([line 79](recommender-systems-group1/src/models/bpr.py#L79))

```python
def score(self, user_indices: np.ndarray) -> np.ndarray:
    return self.user_factors[user_indices] @ self.movie_factors.T + self.movie_bias
```

**Why `np.add.at` and not `+=`?** A user or a movie can appear more than once in a batch. With `+=`, only one of the changes would be kept. `np.add.at` adds all of them.

**Why start with random numbers?** If all vectors were 0, the gradients of the vectors would also be 0 and they would never learn. Only the biases would change.

**Why five seeds?** The start values, the order of the ratings and the movies *j* are random, so each run is a little different. We report the mean of five runs.

**Does a 1-star rating count as positive?** Yes. Every rated movie can be *i*, because our input is 0/1. The stars are not used in BPR.

**Is an unrated movie really bad?** Not necessarily, the user may just not know it. BPR only assumes that a rated movie should be above an unrated one.

---

## 5. Content-based

**Idea.** Describe each movie by its genres and release decade. Add up the movies a user rated to get a profile. Recommend the movies that point in the same direction as the profile. Other users are not used.

**Settings.**

```python
CONTENT_YEAR_WEIGHTS = [0.0, 0.25, 0.5, 1.0, 2.0]  # 0 = genres only
CONTENT_PROFILE_WEIGHTINGS = ["centered", "liked", "all"]
```

**Code: fit()** ([line 40](recommender-systems-group1/src/models/content_based.py#L40))

```python
def fit(self, training_ratings: pd.DataFrame, n_users: int, n_movies: int) -> Self:
    self.movie_vectors = np.hstack([self.genre_matrix, self.year_weight * self.decade_matrix])

    # user x movie table of weights, filled with the ratings first
    weights = build_user_movie_matrix(training_ratings, n_users, n_movies, values="rating")
    ratings_per_user = np.diff(weights.indptr)
    match self.profile_weighting:
        case "centered":
            # example: mean 2.25, so a rating of 3 counts +0.75 and a rating of 1 counts -1.25
            user_means = np.asarray(weights.sum(axis=1)).ravel() / np.maximum(
                ratings_per_user, 1
            )
            weights.data -= np.repeat(user_means, ratings_per_user).astype(np.float32)
        case "liked":
            weights.data = (weights.data >= self.relevant_threshold).astype(np.float32)
        case "all":
            weights.data = np.ones_like(weights.data)
        case _:
            raise ValueError(f"unknown profile weighting {self.profile_weighting!r}")
    # profile = sum of weight x movie vector, one row per user
    self.user_profiles = np.asarray(weights @ self.movie_vectors)
    return self
```

Line 41 puts 18 genre columns and 7 decade columns next to each other, after multiplying the decades by `year_weight`. These columns come from `build_movie_features()` in [load_data.py](recommender-systems-group1/src/data/load_data.py). Lines 46–58 decide how much each rated movie counts: *centered* is the stars minus the user's average, *liked* is 1 for 4–5 stars and 0 otherwise, and *all* is always 1. Line 60 makes the profiles: for each user, the sum of weight × movie vector.

**Code: score()** ([line 63](recommender-systems-group1/src/models/content_based.py#L63))

```python
def _unit_rows(matrix: np.ndarray) -> np.ndarray:
    """Every row divided by its length, so a dot product of two rows is their cosine."""
    return matrix / np.maximum(np.linalg.norm(matrix, axis=1, keepdims=True), 1e-12)

def score(self, user_indices: np.ndarray) -> np.ndarray:
    return _unit_rows(self.user_profiles[user_indices]) @ _unit_rows(self.movie_vectors).T
```

`_unit_rows()` divides each row by its length. After that, a dot product is a cosine.

**Why is the NDCG so low?** The model cannot tell many movies apart: there are only 667 different combinations of genres and decade, and 549 movies are exactly "Drama, 1990s". Such movies get the same score, and then the lower movie index decides which one is recommended. It also knows nothing about how good or popular a movie is.

**Can it recommend a movie nobody rated?** Yes, because it only needs the genres and the year. The kNN models cannot give such a movie a score above 0.

---

## 6. MMR (Part 3)

**Idea.** MMR does not learn anything. It takes item-kNN's scores and builds a more varied top 10. Each step picks the movie with the highest λ × relevance − (1 − λ) × highest similarity to a movie already picked.

**Settings.**

```python
PART3_BASE_MODEL = {"similarity": "adjusted_cosine", "k": 50}
PART3_CANDIDATE_POOL = 100 # MMR re-ranks each user's 100 best unseen movies
# MMR trade-off: 1.0 = the plain base ranking, 0.0 = diversity only
MMR_LAMBDAS = [1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.0]
MMR_DISAGGREGATED_LAMBDAS = [1.0, 0.5] # the lambdas that get the per-group breakdown
CALIBRATION_ALPHA = 0.01 # smoothing in the calibration error, so the KL never divides by 0
```

λ = 0.8 is not in `config.py` as a final value. All 11 values are run, and we chose 0.8 from the test results, which is a limitation.

**Code: mmr_rerank()** ([line 13](recommender-systems-group1/src/models/mmr.py#L13))

```python
def mmr_rerank(
    base_scores, seen_movies, users, genre_similarity, lam: float, pool_size: int, list_size: int
):
    scores = np.array(base_scores, dtype=np.float64)
    # movies the user already saw can never be candidates, as in recommend_top_movies
    scores[seen_movies[users].nonzero()] = -np.inf
    lists = np.zeros((len(users), list_size), dtype=np.int64)
    for row, user_scores in enumerate(scores):
        # the pool_size best unseen movies of this user (stable: ties go to the lower movie index)
        # sorted by movie index afterwards, so argmax below also gives ties to the lower movie index
        pool = np.sort(np.argsort(-user_scores, kind="stable")[:pool_size])
        relevance = user_scores[pool]
        # item-kNN scores are unbounded sums that are bigger for users with many ratings, while the
        # genre similarity is always in [0, 1]. without scaling the scores to [0, 1] inside the pool,
        # the same lam would be a different trade-off for every user
        relevance = (relevance - relevance.min()) / max(relevance.max() - relevance.min(), 1e-12)
        # pool x pool
        pool_similarity = genre_similarity[np.ix_(pool, pool)]
        # per candidate: its highest similarity to a movie already in the list (0 while the list is empty)
        max_similarity = np.zeros(len(pool))
        is_picked = np.zeros(len(pool), dtype=bool)
        for position in range(list_size):
            mmr = lam * relevance - (1 - lam) * max_similarity
            mmr[is_picked] = -np.inf
            # the list is empty at first, so there is no penalty and the top-scored movie goes first
            # (taken from relevance directly, because at lam = 0 every candidate has mmr = 0)
            best = np.argmax(relevance) if position == 0 else np.argmax(mmr)
            lists[row, position] = pool[best]
            is_picked[best] = True
            max_similarity = np.maximum(max_similarity, pool_similarity[best])
    return lists
```

Line 18 removes the movies the user has already rated. Line 23 takes the 100 best movies. Line 28 scales their scores to 0–1 (min-max). Line 30 takes the genre similarities of these 100 movies. The loop fills the 10 places: line 35 is the MMR formula, line 36 stops a movie from being picked twice, line 39 takes the best one, and line 42 updates each movie's highest similarity to the list.

**Why does place 1 use `relevance`?** The list is empty, so there is no similarity penalty. With λ = 0 every movie would have an MMR score of 0, so the code takes the most relevant one directly.

**Why update `max_similarity` instead of calculating it again?** Only the movie that was just picked can raise the highest similarity. Comparing with that one movie gives the same result with less work.

**Where does the genre similarity come from?** From `genre_jaccard_similarity()` in [beyond_accuracy.py](recommender-systems-group1/src/evaluation/beyond_accuracy.py): shared genres divided by all genres the two movies have together.

---

## How do we know the code is right?

The tests in [tests](recommender-systems-group1/tests) use small examples that can be calculated by hand. `test_models.py` checks user-kNN and content-based on worked examples, and checks that BPR learns two groups with different tastes. `test_mmr.py` checks MMR, also that λ = 1 gives the same lists as item-kNN. There is no test file only for Most Popular, and item-kNN is only used inside the MMR test. To run them: `python -m pytest tests -q`.

## Did you use a library?

> We used NumPy, pandas and SciPy for tables and matrix calculations, but no recommender library. The logic of the models is our own code.

## If they say "show me the code"

> Every model has fit, which learns, and score, which gives every movie a number. The same function then makes the top 10 for all of them, so the comparison is fair.

Then open the model's file and go to the lines in the table at the top of this page.
