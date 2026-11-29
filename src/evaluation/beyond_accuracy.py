"""
Part 3 metrics that look at more than accuracy: intra-list diversity, Gini, calibration error
and long-tail share. Item distance everywhere = Jaccard distance on genre sets, 1 - |A∩B| / |A∪B|.
example: Toy Story {Animation, Children's, Comedy} vs Aladdin {Animation, Children's, Comedy, Musical}
         share 3 of 4 genres -> similarity 0.75, distance 0.25
"""

import numpy as np


def genre_jaccard_similarity(genre_matrix) -> np.ndarray:
    """Dense movie x movie Jaccard similarity of the genre sets, 1 on the diagonal."""
    # rows are 0/1, so the dot product counts the genres two movies share
    shared_counts = genre_matrix @ genre_matrix.T
    genre_counts = genre_matrix.sum(axis=1)
    # |A or B| = |A| + |B| - |A and B|; (n, 1) + (1, n) broadcasts to n x n
    either_counts = genre_counts[:, None] + genre_counts[None, :] - shared_counts
    return shared_counts / np.maximum(either_counts, 1e-12)


# how different the movies inside one list are: the mean genre distance over all pairs of the list
# 0 = all movies have the same genres, 1 = no two movies share a genre
# computed per user, then averaged over the users
def intra_list_diversity(lists, genre_similarity) -> float:
    # every pair once: positions (i, j) with i < j, 45 pairs for a top-10
    first, second = np.triu_indices(lists.shape[1], k=1)
    # users x pairs
    distances = 1.0 - genre_similarity[lists[:, first], lists[:, second]]
    return float(distances.mean(axis=1).mean())


# how unequally the list slots are shared between the movies
# 0 = every movie is recommended equally often, (n - 1) / n = one movie gets every slot
def gini(lists, n_movies: int) -> float:
    # how often each movie is recommended; movies that are never recommended stay in with 0
    counts = np.sort(np.bincount(np.asarray(lists).ravel(), minlength=n_movies))
    position = np.arange(1, n_movies + 1)
    # G = sum((2i - n - 1) * x_i) / (n * sum(x)), with x sorted ascending and i = 1..n
    return float(((2 * position - n_movies - 1) * counts).sum() / (n_movies * counts.sum()))


# how far the genre mix of a list is from the genre mix the user rated in training (Steck 2018)
# KL(p || q~) per user, then averaged; 0 = the list has exactly the user's genre proportions
def calibration_error(lists, users, seen_movies, genre_matrix, alpha: float = 0.01) -> float:
    # every movie spreads a weight of 1 equally over its genres, so each row sums to 1
    genre_weights = genre_matrix.astype(np.float64)
    genre_weights = genre_weights / np.maximum(genre_weights.sum(axis=1, keepdims=True), 1)
    # p: users x 18, the genre shares of the movies the user rated in training
    rated_weights = seen_movies[users] @ genre_weights
    p = rated_weights / rated_weights.sum(axis=1, keepdims=True)
    # q: the same for the recommended movies; genre_weights[lists] is users x 10 x 18
    q = genre_weights[lists].mean(axis=1)
    # a genre the user rated but the list misses would divide by 0, so mix a little of p into q
    q_smoothed = (1 - alpha) * q + alpha * p
    # KL = sum of p * ln(p / q~); genres with p = 0 add nothing, their ratio is set to 1 (ln 1 = 0)
    ratio = np.divide(p, q_smoothed, out=np.ones_like(p), where=p > 0)
    return float((p * np.log(ratio)).sum(axis=1).mean())


# the share of list slots that go to movies outside the head_share most rated movies
def long_tail_share(lists, training_ratings, n_movies: int, head_share: float) -> float:
    # popular = the head_share of movies with the most training ratings, the same cut as disaggregate
    counts = np.bincount(training_ratings["movie_index"], minlength=n_movies)
    popular = np.argsort(-counts, kind="stable")[: round(head_share * n_movies)]
    is_popular = np.zeros(n_movies, dtype=bool)
    is_popular[popular] = True
    return float((~is_popular[lists]).mean())
