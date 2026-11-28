"""
Runs Part 3, Track A (diversity) from start to finish.
  1. base   : item-kNN, the best Part 2 model, is fitted once on train + validation
  2. sweep  : MMR re-ranks every test user's top 100 for each lambda, all metrics per lambda
  3. compare: each lambda vs lambda = 1 (the plain item-kNN ranking), user by user, with a 95% CI
  4. groups : lambda = 1 and lambda = 0.5 per user group, movie group and test period (who pays?)
"""

import json
import logging

import numpy as np
import pandas as pd

import config
from src.data.load_data import (
    add_matrix_indices,
    build_id_mappings,
    build_movie_features,
    load_movies,
    load_ratings,
)
from src.evaluation.beyond_accuracy import (
    calibration_error,
    genre_jaccard_similarity,
    gini,
    intra_list_diversity,
    long_tail_share,
)
from src.evaluation.confidence_interval import mean_with_confidence_interval
from src.evaluation.disaggregate import disaggregate
from src.evaluation.evaluate_model import evaluate_lists
from src.experiments.run_part2 import FAMILY_INFO, _evaluation_data
from src.models.item_knn import ItemKNN
from src.models.mmr import mmr_rerank
from src.plot_part3 import plot_frontier
from src.save_results import build_result_row, save_results_csv
from src.split_data import split_ratings_by_time

log = logging.getLogger(__name__)
NDCG = "ndcg@10"
RERANKING_METHOD = f"MMR (greedy, top-{config.PART3_CANDIDATE_POOL} candidates per user)"
ITEM_DISTANCE = "Jaccard distance on genre sets (18 MovieLens genres)"


def run_part3(data_dir, out_dir):
    np.random.seed(config.SEED)

    # ------------------------------------------------------------ data (same as Part 2)
    ratings, movies = load_ratings(data_dir), load_movies(data_dir)
    id_mappings = build_id_mappings(ratings, movies)
    ratings = add_matrix_indices(ratings, id_mappings)
    genre_matrix, _, _, _ = build_movie_features(movies, id_mappings)
    train_ratings, validation_ratings, test_ratings, _ = split_ratings_by_time(
        ratings, config.SPLIT_FRACTIONS
    )
    train_and_validation_ratings = pd.concat([train_ratings, validation_ratings])
    test_users, test_relevant_movies, seen_movies = _evaluation_data(
        train_and_validation_ratings, test_ratings, id_mappings
    )
    n_users, n_movies = id_mappings.n_users, id_mappings.n_movies

    # ------------------------------------------------------------ 1. base model
    # fitted and scored once; every lambda re-ranks the same scores
    settings = config.PART3_BASE_MODEL
    base_model = ItemKNN(settings["k"], settings["similarity"])
    base_model.fit(train_and_validation_ratings, n_users, n_movies)
    base_scores = base_model.score(test_users)
    settings_text = ", ".join(f"{key}={value}" for key, value in settings.items())
    base_model_text = f"{FAMILY_INFO['item_knn'][0]} ({settings_text})"
    # the same movie x movie similarity is used inside MMR and for the intra-list diversity
    genre_similarity = genre_jaccard_similarity(genre_matrix)

    # ------------------------------------------------------------ 2. lambda sweep
    # runs[lambda] = (lists, summary, per_user)
    runs = {}
    for lam in config.MMR_LAMBDAS:
        lists = mmr_rerank(
            base_scores,
            seen_movies,
            test_users,
            genre_similarity,
            lam,
            config.PART3_CANDIDATE_POOL,
            config.RECOMMENDATION_LIST_SIZE,
        )
        summary, per_user = evaluate_lists(lists, test_users, test_relevant_movies, n_movies)
        summary["ild"] = intra_list_diversity(lists, genre_similarity)
        summary["gini"] = gini(lists, n_movies)
        summary["calibration"] = calibration_error(
            lists, test_users, seen_movies, genre_matrix, config.CALIBRATION_ALPHA
        )
        summary["long_tail"] = long_tail_share(
            lists, train_and_validation_ratings, n_movies, config.HEAD_ITEM_SHARE
        )
        runs[lam] = (lists, summary, per_user)
        log.info("[test] lambda=%.1f NDCG@10=%.4f ILD=%.4f", lam, summary[NDCG], summary["ild"])

    # ------------------------------------------------------------ 3. compare with lambda = 1
    # every lambda has the same users in the same order, so we can subtract user by user
    base_ndcg = runs[1.0][2][NDCG].to_numpy()
    result_rows, tradeoff_rows = [], []
    for lam, (_, summary, per_user) in runs.items():
        _, interval = mean_with_confidence_interval(per_user[NDCG])
        if lam == 1.0:
            notes = "unmodified base recommender (plain item-kNN ranking, no re-ranking)"
        else:
            difference, difference_interval = mean_with_confidence_interval(
                per_user[NDCG].to_numpy() - base_ndcg
            )
            # a real difference only if the interval does not contain 0
            verdict = "significant" if abs(difference) > difference_interval else "not significant"
            notes = (
                f"NDCG@10 vs lambda=1: {difference:+.4f} ± {difference_interval:.4f} ({verdict})"
            )
        notes += f"; NDCG@10 95% CI ± {interval:.4f} over {int(summary['n_users'])} test users"
        notes += f"; long-tail share of list slots {summary['long_tail']:.4f}"
        log.info("lambda=%.1f: %s", lam, notes)

        tradeoff_rows.append(
            {
                "Base model": base_model_text,
                "Re-ranking method": RERANKING_METHOD,
                "Trade-off parameter": f"lambda={lam}",
                "Item distance": ITEM_DISTANCE,
                "Precision@10": summary["precision@10"],
                "Recall@10": summary["recall@10"],
                "NDCG@10": summary[NDCG],
                "Intra-list diversity": summary["ild"],
                "Catalogue coverage": summary["coverage@10"],
                "Gini": summary["gini"],
                "Calibration error": summary["calibration"],
                "Notes": notes,
                # only for the log and the figure
                "lambda": lam,
                "ndcg_ci": interval,
                "long_tail_share": summary["long_tail"],
            }
        )
        # results.csv: the base model's row, with the re-ranker added to the name and the settings
        row = build_result_row(3, base_model, "test", config.SEED, summary, interval)
        row["Model"] = f"{base_model.name}_mmr_lambda{lam}"
        mmr_settings = {"lambda": lam, "pool": config.PART3_CANDIDATE_POOL}
        row["Variant / settings"] = json.dumps(base_model.params() | mmr_settings, sort_keys=True)
        result_rows.append(row)
    tradeoff_table = pd.DataFrame(tradeoff_rows)
    figure_columns = ["lambda", "ndcg_ci", "long_tail_share"]
    tradeoff_table.drop(columns=figure_columns).to_csv(
        out_dir / "part3_tradeoff.csv", index=False, float_format="%.5f"
    )

    # ------------------------------------------------------------ 4. results per group
    group_rows = []
    base_group_ndcg = {}
    for lam in config.MMR_DISAGGREGATED_LAMBDAS:
        rows = disaggregate(
            runs[lam][0],
            test_users,
            test_relevant_movies,
            train_and_validation_ratings,
            test_ratings,
            n_movies,
            config.RELEVANT_RATING_THRESHOLD,
            config.HEAD_ITEM_SHARE,
        )
        for row in rows:
            notes = f"{int(row['n_users'])} users"
            if lam == 1.0:
                base_group_ndcg[row["dimension"], row["group"]] = row[NDCG]
            else:
                # who pays: how much NDCG this group loses compared with the base ranking
                change = row[NDCG] - base_group_ndcg[row["dimension"], row["group"]]
                notes += f"; NDCG@10 vs lambda=1: {change:+.4f}"
            group_rows.append(
                {
                    "Base model": base_model_text,
                    "Re-ranking method": RERANKING_METHOD,
                    "Trade-off parameter": f"lambda={lam}",
                    "Breakdown dimension": row["dimension"],
                    "Group": row["group"],
                    "Definition / threshold": row["definition"],
                    "Precision@10": row["precision@10"],
                    "Recall@10": row["recall@10"],
                    "NDCG@10": row[NDCG],
                    "Catalogue coverage": row["coverage@10"],
                    "Notes": notes,
                }
            )
    group_table = pd.DataFrame(group_rows)
    group_table.to_csv(out_dir / "part3_disaggregated.csv", index=False, float_format="%.5f")
    log.info(
        "who pays, test NDCG@10 per group:\n%s",
        group_table.pivot(
            index=["Breakdown dimension", "Group"], columns="Trade-off parameter", values="NDCG@10"
        )
        .round(4)
        .to_string(),
    )

    # ------------------------------------------------------------ outputs
    log.info(
        "MMR on item-kNN, test:\n%s",
        tradeoff_table[
            [
                "lambda",
                "Precision@10",
                "NDCG@10",
                "Intra-list diversity",
                "Catalogue coverage",
                "Gini",
                "Calibration error",
                "long_tail_share",
            ]
        ]
        .round(4)
        .to_string(index=False),
    )
    save_results_csv(result_rows, out_dir / "results.csv", part=3)
    plot_frontier(tradeoff_table, out_dir / "figures" / "part3_frontier.png")
