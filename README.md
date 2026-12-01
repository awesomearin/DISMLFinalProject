# Predicting Online Shopping Intentions

This is our final project for the Machine Learning course at DIS Stockholm (Fall 2026), by Arin, Rania and Katherine.

Our question: **can you tell whether an online shopping session will end in a purchase, just from how the person browses the site?**

## The data

We used the [Online Shoppers Purchasing Intention dataset](https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset) from the UCI Machine Learning Repository (Sakar et al., 2019). It has 12,330 sessions from an online store, collected over one year. Each row is one visit, with 17 features like how many product pages someone looked at, how long they spent on them, bounce and exit rates, the month, and whether they were a new or returning visitor. The target is `Revenue`, which is True if the session ended with a purchase.

The data is very imbalanced. Only about 15% of sessions end in a purchase, which shaped most of our decisions.

## What we did

- **Checked the data.** No missing values. There are 125 rows that are exact copies of others. We kept them, since two different visitors can behave identically, but we made sure copies always end up on the same side of the train/test split so the model is never tested on a session it already saw in training.
- **Kept 20% aside as a test set** and only used it once, at the very end.
- **Preprocessed inside pipelines.** One-hot encoding for categories, scaling for numbers, all fitted on training data only.
- **Started with simple baselines.** A dummy model that always predicts "no purchase" gets 84.5% accuracy while finding zero buyers, which is why we don't rely on accuracy. We then tried logistic regression with and without oversampling.
- **Removed `PageValues`.** It's computed from pages that led to purchases, so it partly reveals the outcome. Dropping it makes the task harder but more realistic.
- **Compared four models.** Logistic regression, logistic regression with oversampling, random forest and gradient boosting, all with 5-fold cross-validation on the training data.
- **Tuned the decision threshold.** Instead of the default 0.5, we picked the threshold that gave the best F1 on the training data.

## Results

Random forest came out on top with a threshold of 0.335. Gradient boosting was essentially tied (cross-validated F1 of 0.435 vs 0.434), and on some computers it wins slightly, so the difference between the two is not meaningful.

On the test set, random forest got:
- **F1:** 0.417
- **Recall:** 60%, meaning it found 230 of the 382 buyers
- **Precision:** 32%, meaning many sessions it flagged didn't actually buy

Browsing behaviour does carry real signal, about 2.4× better than random at ranking buyers, but not enough to say confidently who will buy. We think it works best as a way to shortlist likely buyers, for example to decide who sees a discount pop-up, rather than as a definitive yes/no predictor.

## Limitations

- **Only one year of data.** We never tested on a later time period, so we can't say how well it would hold up next year.
- **Probabilities run high.** The model's predicted probabilities are higher than the real purchase rates, so they shouldn't be read as actual chances of buying.
- **Results can differ slightly between computers and library versions.** That's why we pinned the versions below.

## How to run it

You'll need Python 3.11 or newer.

```bash
git clone https://github.com/awesomearin/DISMLFinalProject.git
cd DISMLFinalProject
python3 -m venv .venv
source .venv/bin/activate        # on Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook Notebooks/validatedata.ipynb
```

Then run all cells.

## What's in the repo

```
data/                  the dataset (CSV)
Notebooks/             validatedata.ipynb, the full analysis
literature review/     the main paper we compared against
requirements.txt       library versions we used
```

## References

Sakar, C. O., Polat, S. O., Katircioglu, M., & Kastro, Y. (2019). Real-time prediction of online shoppers' purchasing intention using multilayer perceptron and LSTM recurrent neural networks. *Neural Computing and Applications*, 31, 6893–6908. https://doi.org/10.1007/s00521-018-3523-0
