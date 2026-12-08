# IMDB Sentiment Analysis with Self-Supervised Word Vectors

Movie review sentiment classification (positive / negative) using **self-supervised learning without neural networks**: word vectors are learned from 49,507 *unlabeled* reviews by predicting hidden words, then a classifier is trained on only **1,000 labeled reviews**.

**Live demo:** https://imdb-sentiment-selfsupervised-cldsnvn8gvrfoctyjwrkue.streamlit.app/

---

## 1. Idea

Labeling data is expensive, but unlabeled text is cheap. The project asks: *can unlabeled reviews help when only a few labels are available?*

The pipeline has two stages:

```
STAGE 1  (self-supervised, no labels)
  unlabeled reviews -> hide a word -> predict it from its neighbors
                    -> the learned weights become word vectors

STAGE 2  (supervised, 1,000 labels)
  review -> average of its word vectors -> classifier -> positive / negative
```

The "label" in stage 1 comes from the text itself (the hidden word), which is why it is self-supervised. Stage 2 is ordinary supervised learning on features built by stage 1.

## 2. Dataset

[IMDB Large Movie Review Dataset](https://ai.stanford.edu/~amaas/data/sentiment/) (Maas et al., 2011).

| Split           | Original | After removing duplicates | Use                             |
| --------------- | -------- | ------------------------- | ------------------------------- |
| Train (labeled) | 25,000   | 24,904                    | Stage 2 training and validation |
| Test (labeled)  | 25,000   | 24,801                    | Final evaluation (used once)    |
| Unlabeled       | 50,000   | 49,507                    | Stage 1                         |

The data is not included in this repository. The notebooks download it automatically.

## 3. What we do in each step

### Preprocessing (`src/preprocessing.ipynb`)

Decisions were taken after inspecting the data:

- Remove duplicate reviews.
- Remove HTML tags (`<br />` appeared in more than half of the reviews).
- Lowercase, expand contractions (`isn't` -> `is not`) so negations are kept as the word `not`.
- Keep letters only (remove punctuation, digits, symbols).

The same `clean` function is used for training data and for new reviews in the app.

### Stage 1: word vectors by hidden word prediction (`notebooks/stage1_word_vectors.ipynb`)

1. **Vocabularies:** 5,000 *context words* (most frequent words, with stop words removed except negations such as `not`, `no`, `never`) and 1,000 *target words* (most frequent non-stop words).
2. **Examples:** for each occurrence of a target word, hide it and use the words within a window around it as input (1 if the word is a neighbor, else 0). At most 200 examples per target word, giving 200,000 examples.
3. **Model:** logistic regression trained with SGD (`SGDClassifier`, `loss="log_loss"`, 10 epochs).
4. **Word vectors:** the learned weights, transposed so that each context word gets a 1,000-dimensional vector, then L2-normalized.

Four variants were trained and compared: window size **2 or 4** and regularization `alpha` **1e-5 or 1e-4**.

Example of nearest neighbors (window 2, alpha 1e-5):

| Word   | Nearest words                                                                    |
| ------ | -------------------------------------------------------------------------------- |
| great  | good, excellent, wonderful, terrific, superb, solid, decent, brilliant           |
| boring | dull, stupid, pointless, uninspired, predictable, repetitive, confusing, tedious |
| actor  | actors, actress, musicians, performance, roles, director, cast, actresses        |

### Stage 2: classification (`notebooks/stage2_classification.ipynb`)

1. A review becomes the **average of the vectors of its known words** (1,000 features).
2. The training set is split into a **pool (80%)** and a **validation set (20%)**, stratified by class.
3. A balanced **small labeled set of 1,000 reviews** (500 per class) is drawn from the pool to simulate a low-label setting.
4. Three algorithms are trained on every one of the 4 dictionaries, with a hyperparameter grid, and compared on the validation set.
5. The best model is trained once more and evaluated **once** on the test set.

### Application (`app.py`)

A Streamlit web app: the user types a review and gets the prediction, an approximate confidence, and a chart showing how much each word (and the model bias) contributed to the decision. The contributions are exact because the model is linear and the review vector is an average.

## 4. Experiments and results

Every run is saved in `data/results_runs.csv` (72 runs).

### Algorithms and hyperparameter grids

| Algorithm                  | Hyperparameters tried                                                           |
| -------------------------- | ------------------------------------------------------------------------------- |
| Linear SVM (`LinearSVC`) | C in {0.1, 1, 10, 100, 1000}                                                    |
| Logistic Regression        | C in {0.1, 1, 10, 100, 1000}                                                    |
| Random Forest              | n_estimators in {100, 300}, max_depth in {None, 20}, min_samples_leaf in {1, 3} |

Each algorithm was trained on each of the 4 dictionaries (stage 1 variants): 20 + 20 + 32 = 72 runs, all with the same 1,000 labeled reviews and the same validation set (4,981 reviews).

### Best validation accuracy per algorithm and dictionary

| Dictionary           | SVM              | LogReg           | Random Forest    |
| -------------------- | ---------------- | ---------------- | ---------------- |
| window 2, alpha 1e-5 | 0.8091           | 0.8099           | 0.7627           |
| window 2, alpha 1e-4 | 0.8093           | 0.8121           | 0.7717           |
| window 4, alpha 1e-5 | 0.8189           | **0.8199** | 0.7627           |
| window 4, alpha 1e-4 | **0.8205** | 0.8179           | **0.7733** |

### Best configuration per algorithm

| Algorithm            | Dictionary           | Hyperparameters                             | Validation accuracy |
| -------------------- | -------------------- | ------------------------------------------- | ------------------- |
| **Linear SVM** | window 4, alpha 1e-4 | C = 10                                      | **0.8205**    |
| Logistic Regression  | window 4, alpha 1e-5 | C = 100                                     | 0.8199              |
| Random Forest        | window 4, alpha 1e-4 | 300 trees, max_depth 20, min_samples_leaf 1 | 0.7733              |

## 5. How the best model was chosen

**Criterion:** highest accuracy on the **validation set**, which is never used for training. The test set was not used for any decision.

1. For each algorithm, the best dictionary and hyperparameters were chosen on validation accuracy.
2. The best configuration of each algorithm were then compared with each other.
3. **Linear SVM** won with 0.8205, but Logistic Regression (0.8199) is a statistical tie: with about 5,000 validation reviews, differences below roughly 1 point are within noise. The SVM was kept because it has the top score, trains faster and is simpler.
4. **Window 4 beat window 2** for all three algorithms (about +1 point). `alpha` (1e-5 vs. 1e-4) made no meaningful difference.
5. Random Forest is clearly worse (about 5 points lower): trees split on single features, whereas the information here is spread over 1,000 dimensions.

**Final model:** word vectors with window 4 and alpha 1e-4 + `LinearSVC(C=10)`, trained on 1,000 labeled reviews.

### Final test results (24,801 reviews, evaluated once)

| Metric                          | Value            |
| ------------------------------- | ---------------- |
| Accuracy                        | **0.8278** |
| Precision (negative / positive) | 0.84 / 0.82      |
| Recall (negative / positive)    | 0.81 / 0.85      |
| F1-score (negative / positive)  | 0.82 / 0.83      |

Confusion matrix (rows = true class, columns = predicted):

|                         | Predicted negative | Predicted positive |
| ----------------------- | ------------------ | ------------------ |
| **True negative** | 10,001             | 2,360              |
| **True positive** | 1,911              | 10,529             |

Validation (0.8205) and test (0.8278) accuracy are close, so there is no sign of overfitting to the validation set.

## 6. Limitations

- **Averaging ignores word order and negation.** In a manual test of 9 reviews, all clear positive and negative reviews were correct, but "this movie is not bad at all" and "it was not boring, not predictable, and not a waste of time" were wrongly predicted as negative, because `not` was learned as a negative word and `bad`/`boring` also push toward negative.
- **Opposite words get similar vectors** (`good` is a neighbor of `bad`), because the method learns similarity of usage, not meaning.
- **Short reviews are dominated by the model bias**, since each word contribution is divided by the number of words.
- Only 1,000 labels are used on purpose. With more labels, accuracy keeps growing (0.853 with 10,000).
- Contextual models such as BERT address these limits, but they require neural networks and much more compute.

## 7. Project structure

```
.
├── app.py                      # Streamlit application
├── preprocessing.py          
├── requirements.txt
├── data/
│    ├── results_runs.csv            # all 72 training runs
├── models/
│   ├── svm_final.joblib            # final classifier
│   └── word_vectors_final.joblib   # final word vectors (window 4, alpha 1e-4)
└── src/
    ├── preprocessing.ipynb
    ├── stage1_word_vectors.ipynb
    └── stage2_classification.ipynb
```

The `data/` folder (downloaded datasets) and the other experiment dictionaries are not tracked by git.

## 8. Run it locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

To reproduce the experiments, run the notebooks in this order: `preprocessing`, `stage1_word_vectors`, `stage2_classification`.

## 9. Tech stack

Python, scikit-learn, NumPy, pandas, SciPy, joblib, Streamlit.
