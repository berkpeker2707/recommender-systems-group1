# Part 1: the data, the rules and the baselines

## Which question does Part 1 answer?

Part 1 prepares the ground for everything that follows. It answers three questions: what does our data look like, how do we test a recommender fairly, and how well do simple models do? The simple models are called **baselines**. A new model is only interesting if it can be compared with them. Parts 2 and 3 use the same data, the same split and the same main measures, so their results can be compared with Part 1.

## What is in the data?

We use MovieLens 1M. It has 1,000,209 ratings from 6,040 users, and each rating is 1 to 5 stars. The catalogue has 3,883 movies. 3,706 of them were rated at least once and 177 were never rated. If we put users in rows and movies in columns, only 4.47% of the cells are filled (4.26% if we count the never-rated movies). This is called **density**. Every user has at least 20 ratings. The median user has 96 and the mean is 166, because a few very active users pull the mean up.

Users are generous: 4 stars is the most common rating (34.9%), and 57.5% of all ratings are 4 or 5.

## What is the long tail?

A few movies get most of the attention. The top 20% of the movies collect 66.7% of all ratings, and the top 10% collect 45.7%. The most rated movie has 3,428 ratings, while 623 movies have fewer than 10. The many little-known movies are called the **long tail**. This matters because the test data has the same habit: if most people watch popular movies, simply recommending popular movies will often be right.

## The problem with time

The ratings run from April 2000 to February 2003, but 90.5% of them were entered in 2000. 58.7% of the users entered all their ratings on a single day. So the time of a rating says when it was entered, not when the movie was watched. This is a limitation of the data, and it makes our validation and test periods very different from each other.

## How did we split the data?

We sort the ratings by time. The oldest 80% is **training**, the data the model learns from. The next 10% is **validation**, which we use only to choose settings. The newest 10% is **test**, which we use to measure the final result. The first cut is on 2 December 2000 and the second on 29 December 2000. Ratings from the same second always go to the same part.

We split by time because a real system only knows the past and has to guess the future. With a random split, the model could learn from ratings that came after the ones it is tested on. This is called **leakage**, and it can make the results look better than they are.

After the settings are chosen, the final model is trained again on training + validation and is measured on test. Validation covers only 27 days, but test covers about 26 months, because the cuts are made by the number of ratings and most ratings are from 2000.

## Which users do we measure?

A user must meet two conditions. They need at least 5 ratings in the training data, because otherwise the model knows almost nothing about them. They also need at least one movie rated 4 or 5 in the period we measure, because otherwise there is no correct answer to find. Users who do not meet these conditions are not deleted. Their ratings stay in the training data; we only do not measure them.

Validation has 1,134 users. 611 of them have no training ratings, 3 have too few, and 30 have no movie rated 4 or 5, so 490 are left. Test has 1,209 users. Here 29, 5 and 21 users drop out for the same reasons, so 1,154 are left. No movie is deleted either: the model can recommend all 3,883 movies. Removing rare movies would make the task easier and the results would look too good.

## What counts as input, and what counts as a correct answer?

For the score, we only look at whether a user rated a movie or not, so the past becomes 0 or 1. This is called **implicit feedback**. The stars are used in only two places when models learn: adjusted cosine in item-kNN, and the Most Popular version that counts only ratings of 4 or 5. A **correct answer** is an unseen movie that the user rates 4 or 5 in the test period. A 3 is neutral and is not counted.

## How do we measure a list?

The model ranks all movies the user has not rated yet, and we take the top 10. We rank the full catalogue and not a small random sample of it, because a sample can give a different winner.

**Precision@10** asks how many of the 10 recommended movies are correct. **Recall@10** asks how many of the user's correct answers are in the 10. **NDCG@10** also looks at the position, so a correct movie near the top is worth more. It is our main measure. **Catalogue coverage** is the share of all 3,883 movies that appear in at least one user's list. The first three are calculated for each user and then averaged. Coverage looks at all lists together.

## A small example of the measures

To keep it short we look at a list of five movies: [7, 3, 9, 1, 5]. The correct answers are movies 3, 5 and 8. Movies 3 and 5 are in the list, so precision is 2/5 = 0.40 and recall is 2/3 ≈ 0.67.

For NDCG, position *p* is worth 1 / log₂(p + 1): the first place is worth 1.000, the second 0.631, the third 0.500, the fourth 0.431 and the fifth 0.387. Our hits are in places 2 and 5, so we get 0.631 + 0.387 = 1.018. The perfect list would have the three correct movies in the first three places, which gives 1.000 + 0.631 + 0.500 = 2.131. NDCG is 1.018 / 2.131 ≈ 0.48. It is always between 0 and 1.

## What does ± mean?

We write NDCG as, for example, 0.219 ± 0.014. The part after ± gives the 95% confidence interval, here from 0.205 to 0.233. Users are different from each other, and with another group of users the average would be a little different. The interval shows how uncertain our average is. It becomes smaller when we measure more users.

## Most Popular: the first baseline

Most Popular counts ratings and recommends the movies with the highest counts that the user has not rated yet. Apart from the movies that are removed because they were already rated, everybody gets the same list. We tried three versions: all ratings, only ratings of 4 or 5, and only the last 90 days. The last version asks whether recent popularity is a better guess. Because most ratings are from late 2000, those 90 days still hold 49.1% of the ratings used for the test run.

## Item-kNN: the second baseline

Item-kNN asks: which movies are similar to the ones this user rated? It calculates a similarity for every pair of movies from the users' ratings. It does not use genres. Each movie keeps its k most similar movies, called its **neighbours**, and negative similarities are dropped. A movie's score is the sum of its similarities to the movies the user rated, counting only those that are its neighbours.

For example, a candidate movie has three neighbours: Toy Story (0.6), Aladdin (0.3) and The Matrix (0.2). The numbers are made up. A user who rated Toy Story and Aladdin, but not The Matrix, gives the candidate a score of 0.6 + 0.3 = 0.9. How many stars the user gave does not change this sum.

## Three ways to measure similarity

**Cosine** uses 0 and 1: the number of users who rated both movies, divided by the square root of the product of the two movies' rating counts. **Jaccard** also uses 0 and 1: the number of users who rated both, divided by the number who rated at least one. **Adjusted cosine** uses the stars, but first subtracts each user's average, so that strict and generous users can be compared. If two users both give a movie 4 stars, but their averages are 3 and 4.5, the first liked it more than usual (+1) and the second less than usual (−0.5).

A small example: 100 users rated movie A, 25 rated movie B, and 20 rated both. Cosine is 20 / √(100 × 25) = 20 / 50 = 0.40. Jaccard is 20 / (100 + 25 − 20) = 20 / 105 ≈ 0.19.

## How did we choose the settings of item-kNN?

We tried 3 similarities × 5 values of k (10, 20, 50, 100 and 200), so 15 settings, on validation. Adjusted cosine with k = 50 had the highest NDCG, 0.127. The best cosine run had 0.101 and the best Jaccard run had 0.106, both with k = 200. Adjusted cosine is ahead at every k. The choice of k is less clear: with adjusted cosine, k = 50, 100 and 200 give 0.127, 0.125 and 0.126, and the interval is about ±0.018. So any of the three could be defended.

## Where is this in the code?

`src/data/load_data.py` reads the MovieLens files and numbers the users and movies from 0. `src/summarize_data.py` describes the data and draws the figures. `src/split_data.py` makes the time split, chooses the users we measure and finds the correct answers. The two baselines are in `src/models/most_popular.py` and `src/models/item_knn.py`. Both have `fit`, which learns from the ratings, and `score`, which gives every movie a score.

`src/evaluation/metrics.py` has the four measures, `src/evaluation/evaluate_model.py` makes the top-10 lists and calculates them, and `src/evaluation/confidence_interval.py` calculates the ± part. `src/experiments/run_part1.py` runs everything in order, and `src/save_results.py` saves the results. `tests/test_metrics.py` checks the measures on small examples that can be worked out by hand.

`python run_all.py --parts 1` runs only Part 1. Be careful: it writes `results/logs/run.log` from the start, so the lines of the other parts are lost.

## The settings in config.py

`SEED = 42` fixes the random numbers, although the Part 1 models do not use any. `RELEVANT_RATING_THRESHOLD = 4` says that 4 and 5 count as liked. `SPLIT_FRACTIONS` is the 80/10/10 split. `MIN_USER_RATINGS_IN_TRAINING = 5` is the smallest number of training ratings a measured user can have, and `SENSITIVITY_MIN_USER_RATINGS` holds the other values we tried, 1 and 20. `RECOMMENDATION_LIST_SIZE = 10` is the length of the list. `MOST_POPULAR_VARIANTS` holds the three versions of Most Popular, and `ITEM_KNN_NEIGHBOR_COUNTS` and `ITEM_KNN_SIMILARITY_MEASURES` hold the settings item-kNN tries.

## Which result files belong to Part 1?

`results/eda_stats.json` has the numbers about the data. `results/part1_item_knn_grid.csv` has the 15 item-kNN settings on validation, and `results/part1_sensitivity.csv` shows what happens with other user filters. All validation and test runs are also in `results/results.csv`. The figures in `results/figures` are `long_tail_items.png`, `long_tail_users.png`, `rating_dist.png` and `activity_over_time.png`. In the report this is Section 1.

## What did we find?

On test, item-kNN has the highest NDCG, 0.219 ± 0.014. Most Popular has 0.212 with only ratings of 4 or 5, 0.202 with the last 90 days and 0.200 with all ratings. The gap between item-kNN and the best Most Popular is only about 0.007. Part 2 compares the two user by user, and the difference is not significant. So we say "item-kNN has the highest score", but not "item-kNN is more accurate". A popularity list is strong here because of the long tail.

The clear difference is in **coverage**. Item-kNN recommends 14.3% of the catalogue to at least one user, and the best Most Popular only 3.6%. So item-kNN reaches about four times more movies.

## Does the user filter change the result?

We repeated the test with at least 1 and at least 20 training ratings instead of 5. The measured users become 1,159 and 1,060. Item-kNN stays first each time. Its lead over the best Most Popular is 0.0062 with 1, 0.0066 with 5 and 0.0111 with 20. So the order does not change, but the size of the gap depends on which users we measure.

## Why is the test score higher than the validation score?

The best validation score is about 0.127 and the best test score is 0.219. This does not mean that the model became better. The two sets have different users, and test users have more ratings to find: 83 on average, against 48 on validation. If there are more correct answers, it is easier to put one in the top 10. So we use validation scores only to compare settings with each other.

## How does Part 1 lead to Parts 2 and 3?

Part 2 adds three new models and compares them with these two baselines under the same rules. Part 3 takes item-kNN and re-orders its lists to make them more varied. The long tail we see here comes back in both parts: accurate models recommend mostly popular movies.

## If the teacher says "explain Part 1"

> We used MovieLens 1M and split it by time, so that the model learns from the past and is tested on the future. We ranked all unseen movies and measured the top 10 with precision, recall, NDCG and coverage. Our baselines are Most Popular and item-kNN, and we tuned item-kNN on validation only. Item-kNN has the highest NDCG, but its lead over Most Popular is small and not significant. Its clear advantage is that it recommends about four times more of the catalogue.
