# Predicting Aluminum Alloy Strength with Machine Learning

ENGR 1050 final project, Fall 2026. Manas Sankar.

For my final project I wanted to see if a machine learning model can learn how an alloy's processing and testing conditions change its strength. I'm studying materials science, so I picked something from that field. I made a dataset of 2,000 simulated tensile tests on an aluminum alloy and trained three models to predict **yield strength** from four inputs: grain size, magnesium content, cold work and test temperature.

The full write-up with all the figures is in `docs/index.html`. GitHub Pages turns that file into the project website.

## Results

These are the scores on 400 test samples that the models never saw while training (seed 42).

| Model | Cross-val. R² | Test R² | Test RMSE (MPa) | Test MAE (MPa) |
|---|---|---|---|---|
| Linear regression | 0.924 ± 0.010 | 0.928 | 10.3 | 8.1 |
| Random forest | 0.946 ± 0.008 | 0.952 | 8.4 | 6.8 |
| **Neural network (PyTorch)** | **0.957 ± 0.006** | **0.967** | **6.9** | **5.5** |

The neural network did the best, with a typical error (RMSE) of about 6.9 MPa. Since I added the random noise to the data myself, I know that no model can get below about 6.8 MPa. So the neural network is already almost as good as it can possibly get on this data.

I also checked whether the models picked up the Hall–Petch effect, which says that smaller grains make the metal stronger. The neural network and the random forest both followed the trend. Linear regression did not, because it assumes strength changes in a straight line with grain size instead of with grain size to the power of -1/2. The website has the figure for this.

## The data is made up

I generated the dataset myself with `src/generate_data.py`. It picks the four inputs at random, calculates the yield strength from textbook strengthening equations, and then adds random noise to act like measurement error:

```
yield strength = (σ0 + ky·d^(-1/2) + ks·c^(2/3) + kw·√(cold work)) × (1 − β·(T − 20)) + noise
```

## What I did

1. Split the data randomly into 1,600 training samples and 400 test samples.
2. Standardized the inputs (subtract the mean, divide by the standard deviation).
3. Trained three models: linear regression, a random forest with 300 trees, and a neural network. I wrote the neural network in PyTorch, the same way we did in lec24 and lec25. It has one hidden layer of 64 tanh neurons and is trained with minibatch gradient descent using autograd.
4. Compared the models with 5-fold cross-validation on the training data only, and picked the best one from that.
5. Used the test set once at the end for the final scores.
6. Shuffled each input one at a time to see which ones the models depend on most (permutation importance). Magnesium and cold work matter the most.

## What's in this repo

```
data/alloy_strength.csv      the dataset (2,000 rows)
src/generate_data.py         makes the dataset
src/torch_mlp.py             the neural network, written in PyTorch
src/train.py                 trains and tests the models, makes the figures
src/build_site.py            builds the website from the results
results/                     metrics.json and the four figures
docs/                        the website (index.html and assets)
requirements.txt             Python packages
```
