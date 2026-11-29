"""
Checks the Part 3 metrics on a toy catalogue of 3 movies and 3 genres (Action, Drama, Comedy):
  m0 {Action}, m1 {Action, Drama}, m2 {Comedy}
  Jaccard similarity: (m0, m1) = 1/2, (m0, m2) = 0, (m1, m2) = 0
run with: python -m pytest tests -q
"""

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from src.evaluation.beyond_accuracy import (
    calibration_error,
    genre_jaccard_similarity,
    gini,
    intra_list_diversity,
    long_tail_share,
)

GENRES = np.array([[1, 0, 0], [1, 1, 0], [0, 0, 1]], dtype=np.float32)


def test_genre_jaccard_worked_example():
    similarity = genre_jaccard_similarity(GENRES)
    # m0 and m1 share Action, together they have Action and Drama -> 1 / 2
    assert similarity[0, 1] == pytest.approx(0.5)
    assert similarity[0, 2] == 0.0
    assert similarity[1, 2] == 0.0
    # a movie has distance 0 to itself
    assert np.diag(similarity) == pytest.approx([1.0, 1.0, 1.0])


def test_intra_list_diversity_worked_example():
    similarity = genre_jaccard_similarity(GENRES)
    # list [m0, m1, m2]: distances 0.5, 1 and 1 -> 2.5 / 3
    assert intra_list_diversity(np.array([[0, 1, 2]]), similarity) == pytest.approx(2.5 / 3)
    # user 1 gets [m0, m1] (0.5), user 2 gets [m0, m2] (1.0) -> mean over users 0.75
    assert intra_list_diversity(np.array([[0, 1], [0, 2]]), similarity) == pytest.approx(0.75)


def test_gini_edge_cases():
    # every movie recommended once -> perfectly equal
    assert gini(np.array([[0, 1, 2]]), 3) == pytest.approx(0.0)
    # one movie gets every slot -> (n - 1) / n
    assert gini(np.array([[0], [0], [0]]), 3) == pytest.approx(2 / 3)
    assert gini(np.array([[0], [0], [0]]), 10) == pytest.approx(9 / 10)
    # counts [0, 1, 3]: (-2 * 0 + 0 * 1 + 2 * 3) / (3 * 4) = 0.5
    assert gini(np.array([[1, 2], [2, 2]]), 3) == pytest.approx(0.5)


def test_calibration_error_worked_example():
    # the user rated m0 (Action) and m2 (Comedy) -> p = Action 0.5, Comedy 0.5
    seen_movies = sp.csr_matrix(np.array([[1, 0, 1]], dtype=np.float32))
    users = np.array([0])
    # the list has the same genre shares as the user -> 0
    assert calibration_error(np.array([[0, 2]]), users, seen_movies, GENRES) == pytest.approx(0.0)
    # only Comedy: q~ = 0.99 * [0, 0, 1] + 0.01 * p -> Action 0.005, Comedy 0.995
    expected = 0.5 * np.log(0.5 / 0.005) + 0.5 * np.log(0.5 / 0.995)
    assert calibration_error(np.array([[2]]), users, seen_movies, GENRES) == pytest.approx(expected)


def test_calibration_error_splits_a_movie_over_its_genres():
    # the user rated only m1 (Action + Drama) -> p = Action 0.5, Drama 0.5
    seen_movies = sp.csr_matrix(np.array([[0, 1, 0]], dtype=np.float32))
    users = np.array([0])
    # m0 is only Action: q~ = Action 0.995, Drama 0.005
    expected = 0.5 * np.log(0.5 / 0.995) + 0.5 * np.log(0.5 / 0.005)
    assert calibration_error(np.array([[0]]), users, seen_movies, GENRES) == pytest.approx(expected)


def test_long_tail_share_worked_example():
    # m0 has 3 training ratings, m1 has 1, m2 has 0 -> with a head of 1/3, only m0 is popular
    training_ratings = pd.DataFrame({"movie_index": [0, 0, 0, 1]})
    lists = np.array([[0, 1], [0, 2]])
    # 2 of the 4 slots go to m1 and m2
    assert long_tail_share(lists, training_ratings, 3, 1 / 3) == pytest.approx(0.5)
