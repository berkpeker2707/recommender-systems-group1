# Part 2: which models we added and how we compared them

## First the names: what is a baseline and what is new?

Part 2 compares five models. Two of them, **Most Popular** and **item-kNN**, come from Part 1. They are the baselines, the simple models that a new model should beat. The three new ones are **user-kNN**, **BPR** and **content-based**. We wrote them ourselves, without a recommender library. All five give every movie a score for a user, and the 10 unseen movies with the highest scores become the recommendation list. Only the way they calculate the score is different.

## Which question does Part 2 answer?

Part 2 asks which model is best, and whether that answer can be trusted. A single number is not enough, because a small difference can be chance, a good average can hide a group that is served badly, and the best model on a lot of data may be bad on little data. So we compare the models on the same users, measure how uncertain the results are, look at groups, and take training data away to see what breaks.

## The two baselines in short

Most Popular counts the ratings of 4 or 5 that each movie received and recommends the movies with the highest counts. Everybody gets the same list, except that movies a user has already rated are removed.

Item-kNN looks for similar movies. Two movies are similar if the same users rated them in a similar way. A movie's score is the sum of its similarities to the movies the user has rated, and only the 50 most similar neighbours of each movie are kept. Our item-kNN uses adjusted cosine: each user's average rating is subtracted first, so that strict and generous users can be compared.

## User-kNN: find people like you

User-kNN is item-kNN turned around. Instead of similar movies it looks for similar users, and it recommends what those users rated. For each user we keep the k most similar users, called neighbours, and ignore negative similarities. A movie's score is the sum of the similarities of the neighbours who rated it. For example, if neighbour A (similarity 0.5) and neighbour B (0.3) rated a movie and neighbour C did not, the movie gets 0.5 + 0.3 = 0.8.

We tried three ways to measure similarity. Cosine and Jaccard only look at which movies two users rated. Pearson also looks at the stars, after subtracting each user's average. Pearson with k = 200 was the best on validation. The neighbours' stars do not count when the scores are added up: rating a movie is enough.

## Cosine, Jaccard and Pearson: what they mean and why we need them

User-kNN has to find the users who are most similar to you. A computer cannot feel "these two people are similar", so it needs a number. Cosine, Jaccard and Pearson are three ways to calculate this number. Cosine and Jaccard ask **"did you rate the same movies?"**. Pearson asks **"did you also like and dislike the same ones?"**.

We use one example for all three. A dash means "did not rate".

| | Toy Story | Aladdin | The Matrix | Titanic |
|---|---|---|---|---|
| Ann | 5 | 4 | 1 | 2 |
| Ben | 5 | 3 | 1 | – |
| Cem | 1 | 3 | 5 | – |

Ann and Ben have the same taste. Ann and Cem have opposite tastes: what Ann loves, Cem hates. Let us see which measure notices this.

### Why not just count the shared movies?

Ann and Ben share 3 movies. Is 3 a lot? If both rated only 4 movies, yes. If both rated 1,000, no. Somebody who rated almost everything shares many movies with everybody, so they would look similar to everybody. Cosine and Jaccard therefore divide the shared count by something that depends on how many movies the two users rated.

### Jaccard: the shared part of everything

Put the movies of both users in one box. What share of the box did both rate?

> Jaccard = movies both rated / movies at least one of them rated

Ann and Ben both rated 3 movies (Toy Story, Aladdin, The Matrix). At least one of them rated 4 (these and Titanic). So Jaccard is 3 / 4 = **0.75**. For Ann and Cem it is also 3 / 4 = **0.75**, because Cem rated the same movies as Ben. Jaccard does not see the stars.

### Cosine: the shared part, balanced by both sizes

> Cosine = movies both rated / √(movies the first rated × movies the second rated)

Ann rated 4, Ben rated 3 and they share 3: 3 / √(4 × 3) = 3 / 3.46 = **0.87**. Ann and Cem also get **0.87**. This is the version we use, with 1 for rated and 0 for not rated, so it does not see the stars either.

The name comes from geometry: each user is an arrow, and cosine looks at the angle between two arrows. The same direction gives 1. With our 0/1 rows, no shared movie gives 0.

### How are Jaccard and cosine different?

They differ when one user rated many more movies than the other. Say Ann rated 100 movies, Dan rated 25, and all 25 of Dan's are among Ann's. Jaccard is 25 / 100 = 0.25. Cosine is 25 / √(100 × 25) = 25 / 50 = 0.50. So Jaccard lowers the similarity more when the sizes are different. Otherwise they say almost the same thing.

### Pearson: did they also like the same ones?

Pearson looks at the stars. It works in three steps.

**Step 1: subtract each user's average.** All three averages are 3: Ann (5 + 4 + 1 + 2) / 4, Ben (5 + 3 + 1) / 3, Cem (1 + 3 + 5) / 3. After subtracting, plus means "liked it more than usual" and minus means "liked it less than usual". A movie that was not rated counts as 0.

| | Toy Story | Aladdin | The Matrix | Titanic |
|---|---|---|---|---|
| Ann | +2 | +1 | −2 | −1 |
| Ben | +2 | 0 | −2 | 0 |
| Cem | −2 | 0 | +2 | 0 |

**Step 2: multiply movie by movie and add up.** For Ann and Ben: (2 × 2) + (1 × 0) + (−2 × −2) + (−1 × 0) = 4 + 0 + 4 + 0 = **8**. If both liked a movie, plus × plus is plus. If both disliked it, minus × minus is also plus. If they disagree, plus × minus is minus. For Ann and Cem: (2 × −2) + (1 × 0) + (−2 × 2) + (−1 × 0) = **−8**.

**Step 3: divide by the lengths of the two rows**, so that the result is between −1 and 1. A length is the square root of the sum of the squares. Ann's is √(4 + 1 + 4 + 1) = √10. Ben's and Cem's are √(4 + 4) = √8. Ann and Ben: 8 / √(10 × 8) = 8 / 8.94 = **0.89**. Ann and Cem: −8 / 8.94 = **−0.89**.

### Why subtract the average?

Some users are generous and some are strict. For somebody whose average is 4.5, a 4 is a bad grade. For somebody whose average is 2.5, a 4 is a very good one. The same 4 stars mean different things. After subtracting they become −0.5 and +1.5, and now we can compare them.

### The three together

| | Looks at | Ann and Ben | Ann and Cem | Range |
|---|---|---|---|---|
| Jaccard | who rated which movies | 0.75 | 0.75 | 0 to 1 |
| Cosine (our 0/1 version) | who rated which movies | 0.87 | 0.87 | 0 to 1 |
| Pearson | also the stars | 0.89 | −0.89 | −1 to 1 |

For Jaccard and cosine, Ben and Cem are equally similar to Ann. Only Pearson sees that Cem has the opposite taste. A negative similarity is dropped, so Cem does not count when we recommend movies to Ann.

### Is there anything special about our Pearson?

The textbook formula often uses only the movies both users rated. We use each user's average over everything they rated, a missing rating counts as 0, and the length includes all rated movies. So if two users share only a few of their many movies, the similarity stays small.

### If the teacher asks

> We need a number for how similar two users are. Jaccard is the movies both rated divided by the movies at least one rated. Cosine divides the shared movies by the square root of the product of the two counts. Both ignore the stars. Pearson first subtracts each user's average and then takes the cosine, so it also sees whether they liked the same movies.

## What do we do with them in Part 2?

**In user-kNN** we use them in four steps. We calculate the similarity of the user to every other user with one of the three measures. We keep the k most similar users and drop negative similarities. We give each movie the sum of the similarities of the neighbours who rated it. Finally, we recommend the 10 unseen movies with the highest sums. The similarity therefore does two jobs: it chooses the neighbours, and it decides how much each neighbour counts.

We tried the three measures with five values of k, so 15 settings, on validation. With k = 200, Pearson got an NDCG of 0.127, Jaccard 0.125 and cosine 0.122. These gaps are much smaller than the interval of about ±0.018. So we use Pearson because it had the highest score, but we cannot say that it is really better. At k = 10 it was even the lowest of the three.

**In item-kNN** the three measures are cosine, Jaccard and **adjusted cosine**, and they compare movies instead of users. Adjusted cosine is close to Pearson: it also subtracts each user's average, but then compares two movies (columns) instead of two users (rows). It was the best one for item-kNN.

**In content-based** we use cosine again, but not between users' ratings. Here it compares a user's profile with a movie, both described by genres and decade. **BPR and Most Popular** use none of these measures: BPR uses the dot product of the learned vectors, and Most Popular only counts. Jaccard comes back in **Part 3**, but there it compares the genres of two movies and not who rated them.

## BPR: learn to put the right movie higher

BPR means Bayesian Personalized Ranking. It is a kind of matrix factorization. Every user and every movie gets a vector of 64 numbers, called latent factors. Nobody tells the model what these numbers mean; it learns them from the ratings. Every movie also gets a bias, one number that can make it score higher or lower for everybody. The score is **user vector · movie vector + movie bias**.

Training does not try to guess the stars. It takes a user, a movie *i* the user rated, and a random movie *j* the user did not rate, and it changes the numbers so that *i* scores higher than *j*. If *i* is already far above *j*, the numbers hardly change. If it is below, they change a lot. This fits our task, because we only care about which 10 movies come out on top.

A small example with two made-up factors: the user is (1.0, 0.5), movie *i* is (0.4, 0.2) with bias 0.1, and movie *j* is (0.6, 0.4) with bias 0.2. The score of *i* is 0.4 + 0.1 + 0.1 = 0.6, and the score of *j* is 0.6 + 0.2 + 0.2 = 1.0. The order is wrong, so the step is large: its weight is sigmoid(0.4) ≈ 0.60. The user vector moves towards *i* and away from *j*, the bias of *i* goes up and the bias of *j* goes down.

Two settings matter here. An **epoch** is one pass over all training ratings. **Regularization** pulls the numbers towards zero, so that the model does not memorise the training data.

## Content-based: look only at the movie itself

Content-based does not use other users at all. Each movie is described by its genres (18 columns) and its release decade (7 columns, with the 1940s and everything older together). The user's profile is the weighted sum of the movies they rated, and the score is the cosine similarity between the profile and the movie. We tried three weights: *liked* counts only ratings of 4 or 5, *all* counts every rated movie equally, and *centered* uses the rating minus the user's average.

An example with *centered* and genres only: the user gives Toy Story (Animation, Children's, Comedy) 5 and The Matrix (Action, Sci-Fi, Thriller) 1. Their average is 3, so Toy Story counts +2 and The Matrix counts −2. The profile has +2 in the first three genres and −2 in the other three. Aladdin (Animation, Children's, Comedy, Musical) gets a cosine of 6 / (√24 × √4) ≈ 0.61, so it fits the profile well.

## How did we choose the settings?

We split the ratings by time: the oldest 80% is training, the next 10% is validation and the newest 10% is test. Item-kNN, user-kNN, BPR and content-based each tried 15 settings on validation, so no model got more chances than another. Most Popular has only its three variants. The setting with the highest validation NDCG was kept. Then the model was trained again on training + validation, and only this final version was tested. The test data was not used to choose the settings.

The chosen settings are adjusted cosine and k = 50 for item-kNN, Pearson and k = 200 for user-kNN, 10 epochs and regularization 0.03 for BPR, and the centered profile with decade weight 0.25 for content-based. Most Popular uses all-time ratings of 4 or 5. Note that k = 200 is the largest value we tried for user-kNN, so a larger k might be better. BPR's 64 factors and learning rate 0.05 were fixed and not tuned.

## How do we know whether a difference is real?

All models are tested on the same 1,154 users. For each user we subtract item-kNN's NDCG from the other model's NDCG. Then we take the mean of these differences and its 95% confidence interval. This is called a **paired** comparison. If the interval contains zero, we do not claim that the models differ. For BPR against item-kNN the difference is −0.0132 ± 0.0093. The interval goes from −0.0225 to −0.0039 and does not contain zero, so we call it significant. "Not significant" does not mean "equal"; it means our data cannot show a difference.

BPR starts from random numbers and picks random movies, so its result changes a little on every run. We ran it with five seeds (42 to 46) and report the mean. The other models are not random, so one run is enough on the full data.

## What was added to the code for Part 2?

The new models are in `src/models/user_knn.py`, `src/models/bpr.py` and `src/models/content_based.py`. Like the baselines, each has `fit`, which learns from the training ratings, and `score`, which gives every movie a score. Because all models have the same functions, the evaluation code treats them in the same way.

`src/evaluation/disaggregate.py` gives the group results. `src/experiments/run_part2.py` runs the whole experiment in five steps: tuning, test, comparison with item-kNN, groups and sparsity. `src/plot_part2.py` draws the two figures. `tests/test_models.py` checks user-kNN and content-based on small worked examples, and checks that BPR can learn two groups of users with different tastes. `python run_all.py --parts 2` runs only Part 2, but it writes `results/logs/run.log` from the start, so the lines of the other parts are lost.

## The settings in config.py

A **setting** (or hyperparameter) is a value that we give to a model before training. The model does not learn it. Some settings are **tuned**: we write a list of values, try all combinations on validation and keep the best one. Others are **fixed**: we choose one value and do not try others. In `config.py`, a list that belongs to a model is tuned, and a single number is fixed.

### User-kNN

`USER_KNN_NEIGHBOR_COUNTS = [10, 20, 50, 100, 200]` is k, the number of similar users we listen to. With a small k only the closest users count, so the list is personal, but it depends on a few people. With a large k many users count, so the result is more stable, but movies that many people rated get high scores. Our results show this: with Pearson, going from k = 10 to k = 200 raises validation NDCG from 0.092 to 0.127, while coverage falls from 17.7% to 6.5%.

`USER_KNN_SIMILARITY_MEASURES = ["cosine", "jaccard", "pearson"]` is the way we measure how similar two users are. 5 values of k × 3 measures = 15 combinations. **Chosen: Pearson, k = 200.**

### Item-kNN

`ITEM_KNN_NEIGHBOR_COUNTS` and `ITEM_KNN_SIMILARITY_MEASURES` do the same for item-kNN, but k is now the number of similar movies that each movie keeps. They come from Part 1. **Chosen: adjusted cosine, k = 50.**

### BPR

`BPR_FACTORS = 64` is the length of every user and movie vector. With more numbers the model can describe finer differences in taste, but it needs more time and can memorise more easily. This is fixed.

`BPR_LEARNING_RATE = 0.05` is the size of each step when the numbers change. If it is too large, the numbers jump around. If it is too small, learning takes very long. This is fixed too.

`BPR_EPOCHS = [5, 10, 20]` is how many times training goes over all ratings. With too few the model has not learned enough. With too many it may start to memorise the training ratings, and then it does worse on new ones. This is called **overfitting**.

`BPR_REGULARIZATIONS = [0.001, 0.003, 0.01, 0.03, 0.1]` is how strongly the numbers are pulled towards zero. A weak pull (0.001) leaves the model free, so it can overfit. With a strong pull (0.1) the numbers stay small, the differences between users fade, and the lists become more alike.

These two work together. With the weak pull of 0.001, more epochs make the model worse: 0.118 with 5, 0.106 with 10 and 0.100 with 20. With 0.03 it goes 0.115, 0.120 and 0.116, so 10 epochs is the best. With 0.1 the score hardly moves (0.112 each time), and coverage is only 3–4%, close to Most Popular. 3 × 5 = 15 combinations. **Chosen: 10 epochs, regularization 0.03.**

### Content-based

`CONTENT_YEAR_WEIGHTS = [0.0, 0.25, 0.5, 1.0, 2.0]` says how much the release decade counts next to the genres. With 0 the decade is ignored and only genres count. With 1 a decade counts as much as one genre. With 2 the 2 is squared when a cosine is calculated, so the decade counts four times as much as a genre. With 0.25 it counts only 1/16.

A small example: two movies have the same single genre but different decades. With weight 0 they are exactly the same for the model, and their cosine is 1. With weight 0.25 it is 1 / (1 + 0.0625) ≈ 0.94. With weight 1 it is 1 / (1 + 1) = 0.50, and with weight 2 it is 1 / (1 + 4) = 0.20. The higher the weight, the more the decade separates them.

`CONTENT_PROFILE_WEIGHTINGS = ["centered", "liked", "all"]` says how much each rated movie counts in the user's profile. Say a user's average is 3.5 and they gave a movie 2 stars. With *centered* it counts 2 − 3.5 = −1.5, so its genres are pushed down. With *liked* it counts 0, because it is below 4. With *all* it counts 1, as much as a movie they loved. Only *centered* can learn what the user dislikes.

5 × 3 = 15 combinations. **Chosen: centered, weight 0.25.** On validation, *centered* gets 0.018 to 0.021, and the other two get 0.008 to 0.014. The gaps between the five weights of *centered* are very small (0.0179 to 0.0209), so do not say that 0.25 is clearly better than the others.

### Most Popular

`MOST_POPULAR_VARIANTS` holds its three versions: all ratings, only ratings of 4 or 5, and only the last 90 days. **Chosen: only ratings of 4 or 5, all time.**

### Settings that do not belong to a model

These decide how the experiment is done, so they are not tuned. `SEED = 42` is the seed used in tuning. `SEEDS = [42, 43, 44, 45, 46]` holds the five seeds for BPR's test runs and for all models at 50% and 20% of the data. A **seed** is the starting point of the random numbers: the same seed gives the same random numbers, so the result can be repeated.

`HEAD_ITEM_SHARE = 0.2` says that the 20% of movies with the most training ratings are "popular", and the rest are the long tail. It is only used in the group results and does not change any list. `SPARSITY_FRACTIONS = [1.0, 0.5, 0.2]` says how much of the training data we keep: 100%, 50% or 20%.

### Why 15 each, and how does the code use them?

Item-kNN, user-kNN, BPR and content-based get 15 combinations each, so none of them wins only because it had more chances. In `run_part2.py`, `GRIDS` builds these combinations from `config.py`. The code trains a model for each one, measures it on validation and keeps the one with the highest NDCG. If you change a value in `config.py`, the next run uses it, and the results can change.

## Which result files belong to Part 2?

`results/part2_models.csv` has the main comparison, `results/part2_disaggregated.csv` has the group results and `results/part2_sparsity.csv` has the results with less data. The figures are `part2_disaggregated.png` and `part2_sparsity.png` in `results/figures`. All validation and test runs are also in `results/results.csv`. In the report this is Section 2.

## What did we find? The overall result

Item-kNN has the highest NDCG, 0.219. User-kNN has 0.213, Most Popular 0.212, BPR 0.205 and content-based 0.030. Against item-kNN, the differences of user-kNN (−0.0057 ± 0.0095) and Most Popular (−0.0066 ± 0.0093) are not significant. BPR (−0.0132 ± 0.0093) and content-based (−0.1884 ± 0.0138) are significantly lower. So we say "item-kNN has the highest score", but not "item-kNN is better than Most Popular". This also shows how strong a simple popularity list is on this data.

Coverage, the share of all movies that appear in at least one list, is a different story. Most Popular covers 3.6%, user-kNN 8.1%, item-kNN 14.3%, BPR 15.2% and content-based 43.3%. Content-based recommends the widest range of movies but has the lowest accuracy. It cannot tell many movies apart: the 3,883 movies have only 667 different combinations of genres and decade, and 549 of them are simply "Drama, 1990s". It also recommends much less known movies, while most correct answers are popular movies.

## What did we find? The groups

We looked at the same lists in three ways. The clearest result is for **item popularity**. 1,044 of the 1,154 test users liked at least one long-tail movie, but four of the models almost never recommend the right ones: their long-tail NDCG is 0.001 at most. Only content-based is clearly above zero, with 0.011, and that is still low.

For **user activity**, we compared users with at most 150 training ratings (the median) and users with more. Most Popular goes from 0.219 to 0.204 and BPR from 0.214 to 0.197 for the more active users, while the other three barely change. For **test period**, every model scores slightly higher in the second half, and their order stays the same. Each of these groups has an uncertainty of about ±0.02, so we only call these small gaps tendencies.

## What did we find? Less training data

We randomly kept 50% and 20% of the ratings the models train on, five times with different seeds. Every model kept the setting it already had, and the test users stayed the same. The order turns upside down. Item-kNN goes from 0.219 (1st) to 0.183 (4th) and then to 0.017 (last). Most Popular stays at 0.212 and becomes 1st. BPR goes to 0.200 and 0.188, user-kNN to 0.198 and 0.171, and content-based stays around 0.03.

Item-kNN collapses because of the way it measures similarity. With little data, a rare movie may share only one to three users with another movie. If those users happen to agree, the movies look almost perfectly similar, and such movies fill the list. At 20%, its typical recommended movie has only 4 training ratings, compared with 1,631 on the full data. Asking for a minimum number of shared users would probably help, but we did not try it.

The lesson is that the best model depends on how much data you have. At 50% the first three are close together, so their exact order is not reliable, but the collapse of item-kNN is clear.

## How does Part 2 lead to Part 3?

Part 2 gives Part 3 its starting point: item-kNN has the highest NDCG, so MMR is built on top of it. Part 2 also shows the problem: the models with good accuracy recommend mostly popular movies. Part 3 tries to make the lists more varied. MMR does that, but it does not solve the popularity problem, because it looks for different genres and not for less popular movies.

## If the teacher says "explain Part 2"

> We added three models to our two baselines: user-kNN, which finds similar users, BPR, which learns to rank the movies a user rated above the ones they did not, and content-based, which only looks at genres and release decade. We tuned every model on validation and compared them on the same test users. Item-kNN has the highest NDCG, but it is not significantly better than user-kNN or Most Popular. With only 20% of the training data item-kNN collapses, so the best model depends on how much data we have.
