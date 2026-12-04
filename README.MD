# Predicting Movie Ratings with Low-Rank Matrices

![Test error of every model we built](figures/hero.png)

**Our best model predicts hidden ratings to within 0.925 stars (RMSE), 3.1% better than the user + movie effects baseline, and without being told any genres it discovered a "gritty/cult dramas vs. mainstream blockbusters" taste factor.**

## The question
Can you predict what someone will like from what everyone else likes? Movie platforms face a massive sparse grid where most users have only seen a tiny fraction of available films, so we tested how well simple averages and low-rank matrix approximations can fill in the gaps.

## The idea
Put the ratings in a matrix: one row per user, one column per movie. 93.7% of it is empty. If tastes depend on a few hidden factors, the full matrix should be close to low rank. We predict the baseline (average + user effect + movie effect), then let the SVD fill in the personal part with its best rank-k approximation. We hid 10% of the ratings as a test set and never used them to build any model.

## Results
1. **Low rank beats averages, but only with the baseline subtracted.** Filling missing entries with movie averages gave a validation RMSE of 0.993 (worse than the baseline's 0.973), whereas applying SVD to baseline deviations dropped test RMSE from 0.955 to 0.925 (low rank, k=15) and 0.929 (iterative SVD, k=2).

![Test error against k](figures/rmse_vs_k.png)

2. **What it learned.** Without any genre labels, the first SVD factor separated gritty/cult films (*A Clockwork Orange*, *Trainspotting*, *Pulp Fiction*, *Fargo*) from mainstream blockbusters (*Independence Day*, *Return of the Jedi*, *Raiders of the Lost Ark*, *Back to the Future*). When tested on 10 personal ratings favoring horror and sci-fi, the model boosted *Scream* (+0.18) and *Starship Troopers* (+0.11) while pushing down romantic dramas and family musicals like *Sleepless in Seattle* (-0.12) and *The Sound of Music* (-0.09).

## Limitations
With only 10 ratings, a new user still gets mostly crowd favorites (all 10 of our top 10 recommendations matched the baseline), and a brand-new user with zero ratings gets no personalization at all. Movies with very few ratings also produce noisy, extreme predictions.

## How to run it
Open any notebook in `notebooks/`, click "Open in Colab", then `Runtime -> Run all`. Each notebook downloads the data itself. Our functions are in `src/evaluate.py` and `src/models.py`.

## Data and references
MovieLens 100K, GroupLens Research (https://grouplens.org/datasets/movielens/100k/). Not included here, as required by its license.

F. M. Harper and J. A. Konstan (2015), The MovieLens Datasets: History and Context, ACM TiiS 5(4).

C. Eckart and G. Young (1936), The approximation of one matrix by another of lower rank, Psychometrika 1, 211-218.

## Use of AI tools
Claude for fixing SSL download issues in notebook 01-04; Gemini for helper code and Milestone 5 repository review.

## About
Jerry Qiu, Tre Smith, Thomas Sitnik, Chris Wright, MATH 344L, University of South Carolina, Fall 2026.
