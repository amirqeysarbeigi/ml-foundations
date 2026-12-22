# Statistical estimation and model selection

Four small experiments explore how priors, feature construction, regularization and random seeds affect model comparisons.

Based on a coursework exercise.

**My contribution.** I implemented likelihood and posterior grid searches, logistic regression gradients, word-frequency features, dense-network regularization experiments and tree-ensemble comparisons. The portfolio revision adapts these methods to new evaluation code and ports the original dense-network comparison from Keras to PyTorch.

## Run locally

Tested with Python 3.11. Create a fresh environment from this directory.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q
python compare.py
```

## Tree ensembles

Use the bundled scikit-learn copy of [Iris](https://doi.org/10.24432/C56C76), distributed under CC BY 4.0. Compare 50-model ensembles to one tree. Vary 30 stratified 80/20 splits with the estimator seed fixed. Then vary 30 estimator seeds on a single fixed split.

| Model | Mean accuracy across splits | SD across splits | SD across seeds on fixed split |
|---|---:|---:|---:|
| Tree | 93.89% | 3.66 pp | 1.61 pp |
| Bagging | 94.89% | 3.73 pp | 0.60 pp |
| Random forest | 94.22% | 3.64 pp | 2.06 pp |

These estimates share observations and each test split has 30 flowers. Small gaps do not demonstrate superiority. The script also computes held-out permutation importance and runs a separate binary logistic task for the third class versus the rest.

## Likelihood and sentiment

`python compare.py --measurements` accepts a list of numeric measurements. Estimate a normal location by maximizing log likelihood over a grid of means and scales. For MAP, add independent normal and inverse-gamma log priors. The chosen grid and priors are specific to the original weight estimation problem and should be reviewed for other quantities.

`python compare.py --sentiment data/labeled.csv` takes user-provided UTF-8 columns `text` and `label` with binary labels and enough records from each class for stratification. Remove duplicate normalized texts and reject conflicting labels. Reserve 20% for testing. Use disjoint halves of the remaining data for labeled token counts and classifier fitting. Unseen tokens produce zero counts. No tweet content is bundled. The former 99.4% accuracy used information from test labels and is withdrawn. No replacement corpus score is claimed.

## Digit classification

Download the [MNIST archive](https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz) to `data/mnist.npz` under the [dataset terms](https://keras.io/api/datasets/mnist/). Run `python digits.py data/mnist.npz --epochs 1`.

With 48,000 training and 12,000 validation images, validation accuracy was 95.10% for the baseline, 94.36% for dropout, 94.93% for L2 and 96.73% for batch normalization. The validation winner achieved **96.74%** on the separate 10,000-image test set. All models used two hidden layers of 512 and 256 units. Seed 14 and a single epoch give a limited comparison. The prior 97.78% score used test examples for model selection and is excluded.
