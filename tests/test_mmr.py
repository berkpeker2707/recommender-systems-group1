"""
Checks the MMR re-ranker on a toy catalogue of 4 movies and 3 genres (Action, Drama, Comedy):
  m0 {Action}, m1 {Action}, m2 {Comedy}, m3 {Action, Drama}
  one user with base scores 4, 3, 2, 1 -> relevance scaled to [0, 1]: 1, 2/3, 1/3, 0
run with: python -m pytest tests -q
"""

import numpy as np
import pandas as pd
import scipy.sparse as sp

from src.evaluation.beyond_accuracy import genre_jaccard_similarity
from src.evaluation.evaluate_model import recommend_top_movies
from src.models.item_knn import ItemKNN
from src.models.mmr import mmr_rerank
from src.split_data import build_user_movie_matrix

GENRES = np.array([[1, 0, 0], [1, 0, 0], [0, 0, 1], [1, 1, 0]], dtype=np.float32)
SIMILARITY = genre_jaccard_similarity(GENRES)
BASE_SCORES = np.array([[4.0, 3.0, 2.0, 1.0]])
NOTHING_SEEN = sp.csr_matrix((1, 4), dtype=np.float32)
USER = np.array([0])


def _rerank(lam, seen_movies=NOTHING_SEEN):
    return mmr_rerank(BASE_SCORES, seen_movies, USER, SIMILARITY, lam, pool_size=4, list_size=3)


def test_lambda_one_keeps_the_base_order():
    assert _rerank(1.0).tolist() == [[0, 1, 2]]


def test_lambda_zero_picks_a_different_genre_second():
    # m0 first (top score). similarity to m0: m1 = 1, m2 = 0, m3 = 0.5 -> m2 (Comedy) is second
    # then m1 has 1 (to m0) and m3 has 0.5 (to m0) -> m3 is third
    assert _rerank(0.0).tolist() == [[0, 2, 3]]


def test_lambda_half_worked_example():
    # second pick: m1 = 0.5 * 2/3 - 0.5 * 1 = -0.17, m2 = 0.5 * 1/3 - 0 = 0.17, m3 = 0 - 0.5 * 0.5 = -0.25
    # third pick : m1 = -0.17, m3 = -0.25
    assert _rerank(0.5).tolist() == [[0, 2, 1]]


def test_seen_movies_are_never_recommended():
    # the user already saw m0, so the list starts with m1; m2 (Comedy) is the least similar to it
    seen_movies = sp.csr_matrix(np.array([[1, 0, 0, 0]], dtype=np.float32))
    lists = mmr_rerank(BASE_SCORES, seen_movies, USER, SIMILARITY, 0.0, pool_size=3, list_size=3)
    assert lists.tolist() == [[1, 2, 3]]


def test_lambda_one_equals_recommend_top_movies():
    # random ratings give item-kNN many tied scores, so this also checks the tie-breaking
    rng = np.random.default_rng(0)
    n_users, n_movies = 30, 60
    user_index, movie_index = np.nonzero(rng.random((n_users, n_movies)) < 0.3)
    ratings = pd.DataFrame({"user_index": user_index, "movie_index": movie_index, "rating": 5})
    model = ItemKNN(n_neighbors=3, similarity_measure="cosine").fit(ratings, n_users, n_movies)
    seen_movies = build_user_movie_matrix(ratings, n_users, n_movies, values="binary")
    users = np.arange(5, n_users)
    similarity = genre_jaccard_similarity((rng.random((n_movies, 4)) < 0.5).astype(np.float32))

    lists = mmr_rerank(
        model.score(users), seen_movies, users, similarity, 1.0, pool_size=20, list_size=10
    )
    assert np.array_equal(lists, recommend_top_movies(model, seen_movies, users, 10))
