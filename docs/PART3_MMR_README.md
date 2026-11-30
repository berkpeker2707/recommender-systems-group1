# Part 3: what MMR is and what we added

## First the name: MMR or MRR?

Our method is called **MMR**, Maximal Marginal Relevance. It re-orders a list to make it more varied. **MRR** is Mean Reciprocal Rank, a measure that looks at the position of the first correct recommendation in the list. The names look alike, but they have nothing to do with each other, and we do not use MRR. Be careful not to mix them up in the talk.

## Which problem does MMR solve?

Item-kNN gives every movie a score and recommends the 10 movies with the highest scores. It looks at movies one by one, so it does not care whether the movies in the list are similar. Somebody who watched Toy Story may get 10 animated movies. All of them may be good guesses, but the list repeats itself. MMR reduces this repetition. When it picks a movie it does not only ask "will the user like it?", but also "is there already a movie like this in the list?".

## How does it work, step by step?

For each user, MMR takes the 100 movies with the highest item-kNN scores that the user has not rated yet. The new list can only be built from these 100. The movie with the highest score goes first, because there is nothing to be similar to while the list is empty. Then every remaining movie gets a score, and the movie with the highest score joins the list. This repeats until the list has 10 movies.

The score is **λ × relevance − (1 − λ) × similarity**. Relevance is the item-kNN score of the movie. Similarity is how similar the movie is to the one in the list that is most like it. So a movie is penalised even if it is very similar to just one movie in the list.

## Why do we scale relevance to 0–1?

An item-kNN score is a sum of similarities. Somebody who rated many movies gets large scores, and somebody who rated few gets small ones. Similarity is always between 0 and 1. If we used the scores as they are, relevance would be much bigger than similarity for a very active user, and the same λ would mean something different for every user. So we scale the scores of each user's 100 movies to 0–1: the lowest score becomes 0 and the highest becomes 1. This is called min-max scaling.

## How do we find the similarity of two movies?

Each movie is described by the 18 genres. We divide the number of genres two movies share by the number of different genres they have together. This is called Jaccard similarity. Toy Story (Animation, Children's, Comedy) and Aladdin (Animation, Children's, Comedy, Musical) share three genres, and together they have four, so the similarity is 3/4 = 0.75. Distance is 1 minus similarity, here 0.25. We use the same measure inside MMR and to measure variety.

## A small example

Toy Story is in the list and λ = 0.5. The relevance values are made up. Aladdin has relevance 0.9 and its similarity to Toy Story is 0.75. Its score is 0.5 × 0.9 − 0.5 × 0.75 = 0.075. The Matrix has relevance 0.7 and similarity 0. Its score is 0.5 × 0.7 − 0.5 × 0 = 0.35. The Matrix wins. Aladdin is more relevant, but it falls behind because it adds nothing new to the list.

## What happens when λ goes up or down?

Think of λ as a control knob. With λ = 1 there is no similarity penalty, and the list is exactly the normal item-kNN list. With a lower λ the penalty grows. The list becomes more varied, but movies that the user is less likely to like also come in. With λ = 0, relevance does not count at all after the first movie, only difference. We tried 11 values, from 1.0 to 0.0 in steps of 0.1. This gives us a curve and not a single point, which is what the assignment asks for.

## What was added to the code for Part 3?

Emil wrote the code. MMR itself is in `src/models/mmr.py`. Its function `mmr_rerank` takes the item-kNN scores, the movies each user has already rated, the users, the movie similarities, λ, the number of candidates (100) and the list length (10). It returns a new 10-movie list for each user.

The new measures are in `src/evaluation/beyond_accuracy.py`. `genre_jaccard_similarity` calculates the similarity of every pair of movies. `intra_list_diversity` finds the mean distance between the movies in a list: 10 movies make 45 pairs, and it takes the mean of their distances. `gini` measures whether the recommendations go to only a few movies. `calibration_error` measures how far the list is from the user's past mix of genres. `long_tail_share` measures the share of list places that go to less known movies.

`src/experiments/run_part3.py` runs the whole experiment. It trains item-kNN once, builds the lists again for each of the 11 λ values, calculates the measures, compares every list with λ = 1 user by user, and gives the group results for λ = 1 and 0.5. `src/plot_part3.py` draws the figure. `tests/test_mmr.py` and `tests/test_beyond_accuracy.py` check the code on small examples that were calculated by hand.

`run_all.py` now also runs Part 3, and `--parts 3` runs only Part 3. Be careful: with `--parts 3`, `results/logs/run.log` is written from the start, and the Part 1–2 lines are lost. The log is also now written in UTF-8 on every computer, because the ± sign was broken on Windows.

## The settings added to config.py

`PART3_BASE_MODEL` says which model we build on: item-kNN with adjusted cosine and k = 50, the model with the highest NDCG in Part 2. `PART3_CANDIDATE_POOL = 100` is the number of movies MMR can choose from. With a larger number MMR has more different movies to choose from, but the movies lower down are less relevant. With a smaller number the list stays closer to item-kNN, and there is less room for variety. With 10, MMR could only change the order of the same 10 movies.

`MMR_LAMBDAS` holds the 11 λ values we try. `MMR_DISAGGREGATED_LAMBDAS` holds the two values for which we give group results, 1.0 and 0.5. `CALIBRATION_ALPHA = 0.01` is a small correction that prevents a division by zero in the calibration error. If a genre is missing from the list, the value would become infinite, so we mix 1% of the user's own genre mix into the list's mix.

## Which result files were added?

`results/part3_tradeoff.csv` has all results for the 11 λ values, `results/part3_disaggregated.csv` has the group results, and `results/figures/part3_frontier.png` is the figure. The Part 3 rows were also added to `results/results.csv`. Besides these, the Excel sheet "Part 3A" was filled in, Section 3 was written in the report, a Part 3 section was added to the README, and the presentation was made.

## What did we find?

From λ = 1.0 to 0.6 the lists become more varied (0.78 to 0.88), with no accuracy loss that we can measure. The first clear loss comes at λ = 0.5 (−0.0075 ± 0.0045). Below 0.4 accuracy falls fast while variety hardly grows. We chose λ = 0.8: it has the highest NDCG (0.220), and the lists are 6% more varied. The difference is +0.0012 ± 0.0025 and zero is inside this interval, so we do not say "more accurate", we say "we see no loss". We chose λ by looking at the test results, which is a limitation.

Popularity bias is not solved. At λ = 0.8 the share of less known movies goes from 4.0% to 3.9%, so it does not really change. MMR looks for different genres, not for less popular movies. The result we cannot explain is this: at λ = 0.5, users with more than 150 training ratings lose 0.012 NDCG, and the others lose 0.003. We expected the opposite. Our results have no confidence interval for this difference, so it may be chance.

## How do we know that MMR works correctly?

With λ = 1 we get exactly the item-kNN result of Part 2 (NDCG 0.21851). This is what should happen, because λ = 1 must not change the list. The tests also check that MMR picks the expected movies in small examples calculated by hand.

## If the teacher says "explain MMR"

> MMR builds the list one movie at a time from item-kNN's top 100. Each time it picks the movie with the best balance between relevance and being different from the movies already in the list. Lambda sets this balance: with lambda 1 we get the normal item-kNN list, and with a lower lambda variety counts more.
