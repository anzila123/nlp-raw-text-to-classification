# From Raw Text to Classification — End-to-End NLP Pipeline

Preprocessing, N-gram language modelling and Bag-of-Words text classification on two real-world datasets from different domains. Hands-on NLP assessment, AI/ML Bootcamp (Cohort 19).

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/anzila123/nlp-raw-text-to-classification/blob/main/NLP_Raw_Text_to_Classification.ipynb)

| Domain | Task | Dataset | Samples |
|---|---|---|---|
| Customer feedback | Sentiment (positive / negative) | [IMDb Reviews](https://huggingface.co/datasets/stanfordnlp/imdb) | 10,000 (stratified, 50/50) |
| Communication | Spam vs. ham | [SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection) | 5,160 (de-duplicated, 12.4% spam) |

## What's inside

1. **Data**: loading, de-duplication, class distributions and dataset statistics.
2. **Preprocessing and EDA**: cleaning, NLTK tokenization, stop-word removal, Porter stemming and WordNet lemmatization, compared by vocabulary size and top-10 tokens; text-length distributions; how negation is lost.
3. **N-gram language models (IMDb)**: unigram, bigram and trigram models; top-10 n-grams; bigram sentence probability with and without add-one (Laplace) smoothing; held-out perplexity; text generation.
4. **Classification**: Multinomial Naive Bayes, Logistic Regression and Linear SVM on BoW unigram and uni+bigram features. Reports accuracy, macro precision/recall/F1 and confusion matrices, plus a preprocessing ablation and analysis of misclassified examples.
5. **Analysis and reflection**: answers backed by the experimental results.
6. **Report**: the last cell auto-generates a one-page findings report.

The notebook uses a fixed seed (42) and stratified 80/20 splits. Vectorizers are fitted on training data only, inside sklearn `Pipeline`s, so no test data leaks into training.

## Key results (test set)

| Dataset | Features | Multinomial NB | Logistic Regression | Linear SVM |
|---|---|---|---|---|
| IMDb | BoW unigram | 0.826 | 0.861 | 0.853 |
| IMDb | BoW uni+bigram | 0.869 | **0.881** | 0.875 |
| SMS Spam | BoW unigram | 0.961 | 0.950 | **0.966** |
| SMS Spam | BoW uni+bigram | 0.963 | 0.955 | 0.960 |

*Scores are macro-F1.*

- **Bigrams help sentiment, not spam.** On IMDb they add +0.020 to +0.043 macro-F1 for every model; on SMS the change is between −0.006 and +0.005.
- **Accuracy hides class imbalance.** On SMS the best model reaches 0.985 accuracy but 0.966 macro-F1, because it misses 12 of 128 spam messages.
- **Add-one smoothing over-smooths higher-order n-grams.** Laplace perplexity on held-out text goes 700 (unigram) → 1,575 (bigram) → 7,747 (trigram). Without smoothing, 88% (bigram) and 97% (trigram) of held-out sentences get probability 0.

![Summary figure](figures/summary.png)

Full write-up: [`report/Findings_Report_NLP.pdf`](report/Findings_Report_NLP.pdf)

## Run it

Open the notebook in Colab with the badge above, then choose **Runtime → Run all** (about 5–10 minutes on CPU). Datasets download automatically from Hugging Face; if that fails, the SMS data falls back to the UCI site.

To run locally:

```bash
pip install -r requirements.txt
jupyter notebook NLP_Raw_Text_to_Classification.ipynb
```

---

*Developed with AI assistance (Claude).*

**Author:** Anzila Mansoor
