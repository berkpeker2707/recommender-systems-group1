"""
MMR re-ranker (maximal marginal relevance, Lecture 5.1).

Builds each top-10 list one movie at a time from the user's best base-model candidates:
  next = the candidate with the highest  lam * relevance - (1 - lam) * (highest similarity to a picked movie)
lam = 1 keeps the base ranking, lam = 0 only avoids movies that look like the ones already picked.
"""

import numpy as np


# returns the top list_size movie_index for each user, the same shape as recommend_top_movies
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
