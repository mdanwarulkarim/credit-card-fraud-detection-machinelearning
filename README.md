# Credit card fraud detection

How many payments would a fraud team need to review to find 86 fraudulent transactions? On the same random test set, a random forest flagged **115 payments** and logistic regression flagged **140**. Both missed 12 frauds. Three of those missed by the forest accounted for 92% of the value it missed.
<img width="1536" height="1024" alt="Credit card fraud detection dashboard" src="https://github.com/user-attachments/assets/ce4b1132-c2c8-41ee-910b-c952eb76473b" />

[View the report](Credit_Card_Fraud_Research_Paper.pdf) · [Open the executed notebook](Fraud_Detection.ipynb) · [Download the Word report](Credit_Card_Fraud_Research_Paper.docx)

## Comparing five classifiers

The test set contains 56,962 transactions, including 98 frauds. Each model raises an alert for a score above 0.50. Precision measures how often an alert was correct. Average precision (AP) summarizes the ranking across thresholds.

| Model | False alerts | Missed frauds | Precision | Recall | F1 | AP |
|---|---:|---:|---:|---:|---:|---:|
| Random forest | 29 | 12 | 0.7478 | 0.8776 | 0.8075 | 0.8452 |
| K nearest neighbors | 39 | 16 | 0.6777 | 0.8367 | 0.7489 | 0.5673 |
| Logistic regression | 54 | 12 | 0.6143 | 0.8776 | 0.7227 | 0.7191 |
| Decision tree | 54 | 13 | 0.6115 | 0.8673 | 0.7173 | 0.7111 |
| Gaussian naive Bayes | 1,035 | 12 | 0.0767 | 0.8776 | 0.1411 | 0.1407 |

## What changes when the test set changes?

The original random split placed 344 test rows with identical copies in training. The notebook checks matches across all 30 predictors, including elapsed time. The class label is excluded from the match.

| Random forest evaluation | Test rows | Matches in training | Fraud found | False alerts | F1 | AP |
|---|---:|---:|---:|---:|---:|---:|
| Original random split | 56,962 | 344 | 86 of 98 | 29 | 0.8075 | 0.8452 |
| Remove matching test rows | 56,618 | 0 | 78 of 90 | 29 | 0.7919 | 0.8273 |
| Split by distinct predictor groups | 56,948 | 0 | 73 of 96 | 13 | 0.8022 | 0.7918 |
| Train on the first 24 hours, test later | 140,021 | 0 | 167 of 211 | 62 | 0.7591 | 0.7905 |

Filtering keeps the original model and removes eight correctly detected frauds along with 336 legitimate payments. The last two rows use newly fitted models. Each repeats feature selection, scaling and SMOTE on training data with fixed forest settings. See section 4.2 of the report.

These are retrospective checks. The original analysis already used transactions from both days to choose the model. The later test covers less than a day, and the dataset has no cardholder IDs for testing performance on new customers. The amounts describe transaction value. Actual losses and recoveries are unknown.

## Run the notebook

1. Download [Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) from the ULB Machine Learning Group and Worldline. Extract `creditcard.csv` beside the notebook or in `data/`. The local CSV is the tested input. If absent, the notebook tries the [TensorFlow mirror](https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv).
2. Create an environment with Python 3.12. Run these commands from the project directory.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m jupyter lab Fraud_Detection.ipynb
```

On Windows PowerShell, replace the activation command with `.\.venv\Scripts\Activate.ps1`.

3. Choose the environment's Python kernel, restart it and run all cells. The notebook checks for 284,807 rows, 31 columns and 492 frauds. It uses seed 42. The grid searches use up to three parallel jobs. Hierarchical clustering uses a 10,000-row sample and can require substantial memory.
4. Check the model counts against Table 4, the scores against Figure 6 and the final validation results against Table 5. The timing discussion in Section 5 refers to the original course run. Runtime varies by machine.

The notebook also compares resampling methods, explores alert thresholds and examines clusters. Apriori cannot find rules ending in fraud at 1% support because fraud accounts for only 0.173% of transactions. Thresholds explored on the test set need separate validation before use.

## Recreate the paper figures

Run `python charts.py` from the repository root with `figure_data.json` and `creditcard.csv` in that directory. This optional script uses the original transaction data, chart inputs preserved from the earlier full report in `figure_data.json` and recorded experiment summaries. It exports PNG and SVG versions to `plots/`. It recreates the published plots and does not retrain the classifiers. Run the notebook to repeat the experiments. The rendered fonts can vary by system.

## Data and attribution

The data file is excluded from this repository. See the dataset page for access and usage terms. The paper lists the studies and software methods used in the analysis.
