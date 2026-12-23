# IncomeIQ v2 · Model validation

**Result.** On 20,000 fresh synthetic transactions, XGBoost classified 19,566 correctly. Accuracy was 97.83% and macro F1 was 97.45%. Both measures exceeded 95% in all ten batches of 2,000. A separate stress test fell below that target. These are transaction classification scores. They do not measure real applicant verification accuracy.

## What broke in v1

Replaying v1 with the exact original embedding batches reproduced 100% training accuracy and 85.90% test accuracy. V1 used 384 embedding dimensions and six numeric inputs with only four base phrases per class. Each generated account repeated a description ten times. The nominal 8,000 training rows were only 800 histories. The training gap is consistent with overfitting to narrow wording and patterns.

- Of 282 errors, 182 came from 270 generic BANK CREDIT rows. A generic credit could represent any of eight categories. The only timing signals were the most recent interval and a broad recurrence flag. Direction indicated only the current transaction.
- Personal transfers had 62.5% recall. Of 201 predicted loans only 90 were loans, with 46 salary records among the false positives. These errors reduced macro F1 because each category has equal weight.
- Informative descriptions accounted for the other 100 errors. PERSONAL GIFT alone accounted for 45 of those. The 2,000 previously examined rows are now a regression set.

## Changes and selection

V2 removes a leading source name, encodes financial vocabulary cues, and compares MiniLM embeddings against example phrases from each class. It uses rolling history through each transaction, including amount variability, debit share and spacing. An identifier partitions a history but is never passed to the classifier. These assumptions work best with one recurring stream per source. Generic text triggers history-based inference. Prediction confidence is uncalibrated.

Training used 8,000 original rows, 20,000 expanded rows, 80,000 deliberately opaque rows and 15,000 rows with extra date and amount noise. The last group was added when an intermediate model treated a reduced paycheck as a possible loan. This scenario is a regression test. The added noise applied across all eight classes. The labels, test rows and scenario amounts were unchanged. XGBoost uses 85 trees per class, depth 5, minimum child weight 12, row subsampling 0.85 and L2 regularization 6. Depths 4 and 5 were compared on the development split before the last augmentation. See results/pilot_selection.json and results/selection.json.

| Evaluation set | Rows | V1 accuracy | V1 macro F1 | V2 accuracy | V2 macro F1 |
|---|---:|---:|---:|---:|---:|
| Original regression set | 2,000 | 85.90% | 83.32% | 97.85% | 97.19% |
| Development | 10,000 | — | — | 97.64% | 97.14% |
| Fresh synthetic holdout | 20,000 | 76.39% | 72.67% | 97.83% | 97.45% |
| Wording and timing stress test | 20,000 | 46.85% | 38.16% | 90.59% | 90.65% |

All predictions count, including uncertain records routed for review. Fresh seeds 800–809 use disjoint sources, account histories and new phrase combinations. Stress seeds 900–909 use alternative phrases, date shifts of up to two days and amount changes of up to 8%. The same generator family and a hand-built vocabulary were used throughout. The fresh phrases frequently contain familiar class keywords. This makes the fresh test easier than independently sourced data.

## Overfitting and limits

- On the 28,000 standard training rows, accuracy was 97.95% and macro F1 was 97.60%. On all training rows, including deliberate ambiguity and extra noise, they were 85.82% and 82.90%. These sets have different difficulty. The small standard-training to fresh gap supports generalization within this generator.
- Fresh account-level bootstrap 95% intervals were 97.29–98.34% accuracy and 96.75–98.08% macro F1, resampling 2,000 histories 1,500 times. These intervals measure sampling variation within the generator, not uncertainty about new banks.
- Resetting history for each fresh transaction dropped accuracy to 94.76% and macro F1 to 94.86%. This is an inference-time sensitivity check on a frozen model.
- Of 434 fresh errors, 433 were generic credits. Accuracy was 78.46% for those 2,010 credits. Of 1,882 stress errors, 1,122 were RECEIVED MONEY and 630 were TASK PAYOUT. Unknown language remains a risk. Separate evaluation on labeled, consented transactions from new institutions and later dates would be required before making real-world performance claims.

## Reproduce

Run python evaluate.py with the bundled models, then python -m pytest -q. Refit first with python benchmark.py if desired. The original module shares the same MiniLM encoder. The results folder contains classification reports and confusion matrices per cohort, prediction CSVs compressed with gzip, the per-seed scores, and the model hash in validation.json. Integer labels 0 to 7 correspond to salary, gig, freelance, internal, refund, personal, loan and other. The dashboards use these same files.
