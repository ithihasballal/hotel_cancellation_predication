# Notes: how each model works

Target: `is_canceled` (1 = cancelled, 0 = guest arrived).
Every model gives a **probability** of cancellation. A booking is predicted as "cancelled"
when the probability is above a **threshold**.

---

## Evaluation metrics

Confusion matrix:

|                   | Predicted: not cancelled | Predicted: cancelled |
|---|---|---|
| **Actual: not cancelled** | TN (correct) | FP (false alarm) |
| **Actual: cancelled** | FN (missed cancellation) | TP (caught cancellation) |

| Metric | Formula | Question it answers |
|---|---|---|
| Accuracy | (TP + TN) / all | How many predictions are correct? |
| Precision | TP / (TP + FP) | Of the bookings we flagged, how many really cancelled? |
| Recall | TP / (TP + FN) | Of the real cancellations, how many did we catch? |
| F1 | 2 · P · R / (P + R) | Balance between precision and recall |
| ROC-AUC | area under the ROC curve | Chance that a random cancelled booking gets a higher score than a random non-cancelled one (0.5 = guessing, 1 = perfect) |

- **Accuracy is misleading here:** a model that always says "not cancelled" gets ~75% accuracy on the training period.
- **ROC-AUC** does not depend on the threshold, so it is used to **compare and tune** models.
- **F1** depends on the threshold, so it is used to **choose the threshold**.

### Threshold
- Default: cancelled if probability ≥ 0.5.
- Lower threshold → more bookings flagged → higher recall, lower precision.
- The threshold is chosen on a **validation part of the training data** (newest 20% of train), never on the test data.

### Business view
- **FN (missed cancellation):** the room stays empty → lost revenue.
- **FP (false alarm):** if the hotel overbooks because of it and the guest arrives → no room for the guest (compensation, bad reviews).
- The right threshold depends on which mistake costs more for the hotel.

---

## Cross validation with time (TimeSeriesSplit)

Training data is sorted by arrival date and split into 6 blocks:

```
fold 1: train [1]           validate [2]
fold 2: train [1 2]         validate [3]
fold 3: train [1 2 3]       validate [4]
fold 4: train [1 2 3 4]     validate [5]
fold 5: train [1 2 3 4 5]   validate [6]
```

The model is never trained on bookings newer than the ones it is validated on, same as in real life.

---

## 1. Logistic Regression (`src/linear_models.py`)

### Equation
```
z = w1·x1 + w2·x2 + ... + wn·xn + b          (same as linear regression)
probability = sigmoid(z) = 1 / (1 + e^-z)    (squeezes z into 0..1)
```
- z = 0 → probability 0.5
- z large positive → probability close to 1
- z large negative → probability close to 0

### Log-odds and odds ratio
```
odds = p / (1 - p)
log(odds) = z = w·x + b
```
So a weight `w` is the change in **log-odds** when the feature goes up by 1.
**Odds ratio = e^w**: how many times the odds of cancelling are multiplied.
- e^w > 1 → more likely to cancel
- e^w < 1 → less likely to cancel

### How w and b are learned
There is no direct formula. The model minimises **log-loss** (binary cross-entropy):
```
loss = -(1/n) · Σ [ y·log(p) + (1 - y)·log(1 - p) ]
```
It is solved step by step (gradient descent type methods). The gradient is:
```
∂loss/∂w = (1/n) · Σ (p - y) · x
```

### Regularization (same idea as Ridge/Lasso)
- `C` = 1 / penalty strength (small C = strong penalty = smaller weights)
- `l1_ratio = 0` → L2 penalty (shrinks weights)
- `l1_ratio = 1` → L1 penalty (can make weights exactly 0 → feature selection)
- `class_weight = "balanced"` → mistakes on the rare class (cancelled) count more

### Simple Logistic Regression (lead_time only)
```
z = 0.00448 · lead_time − 1.4257
```
- 1 more day → odds × e^0.00448 = 1.0045
- 100 more days → odds × e^0.448 = 1.57
- 0 days → 19.4% chance of cancel, 365 days → 55.2%

---

## 2. Simple non-linear models (`src/simple_models.py`)

### K-Nearest Neighbours (KNN)
- No real training: it stores all training bookings.
- For a new booking it finds the **k closest** bookings (Euclidean distance on scaled features):
  `distance = sqrt( Σ (x_i − y_i)² )`
- Probability of cancel = cancelled neighbours / k (or weighted by 1/distance with `weights="distance"`).
- **Scaling is required**, otherwise a feature with big numbers (lead_time in days) dominates the distance.
- Train ROC-AUC = 1.0 is **not real**: with `weights="distance"` each training booking is its own nearest
  neighbour (distance 0), so it always "predicts" itself. Only CV and test scores are meaningful.
- Slow at prediction time: every new booking is compared with all 65,000 training bookings.

### Naive Bayes (Gaussian)
- Bayes' theorem: `P(cancel | x) ∝ P(cancel) · P(x | cancel)`
- **Naive** assumption: features are independent given the class,
  so `P(x | cancel) = P(x1 | cancel) · P(x2 | cancel) · ... · P(xn | cancel)`
- **Gaussian**: each `P(xi | class)` is a normal curve with the class mean and variance.
- Training = calculate the prior `P(cancel)` and the mean/variance of every feature in each class. Very fast.
- Weak here (ROC-AUC 0.73): features are **not** independent (agent, market segment, distribution
  channel and country are strongly related), and 0/1 one-hot columns are not normal curves.

### Support Vector Machine (SVM)
- Finds the boundary with the **largest margin** between the two classes.
- Only the bookings closest to the boundary (**support vectors**) decide where it goes.
- **Hinge loss** + penalty: `minimise ½‖w‖² + C · Σ max(0, 1 − y_i · f(x_i))`
  - small C → wide margin, more mistakes allowed; large C → narrow margin, fewer mistakes
- **Kernel trick** (RBF): `K(x, y) = e^(−γ · ‖x − y‖²)` lets the boundary be curved without
  creating new features. γ (gamma) = how far the influence of one booking reaches.
- SVM gives a distance from the boundary, not a probability. `probability=True` adds Platt scaling
  (a small logistic regression on the distances) to get probabilities.
- Training time grows with rows² → trained on the newest 10,000 bookings only.

---

## 3. Tree models (`src/tree_models.py`)

### Decision Tree
- Asks yes/no questions, e.g. `deposit_type_Non Refund <= 0.5`.
- At each node it tries every feature and split point and picks the one with the lowest weighted **Gini impurity**:
  - `Gini = 1 − p0² − p1²` (0 = all bookings in the node have the same class, 0.5 = 50/50 mix)
  - `Gini after split = (n_left · Gini_left + n_right · Gini_right) / n`
- Probability of cancel = share of cancelled training bookings in the leaf.
- Without limits it grows until every leaf is pure → memorises the training data (overfitting).
- Controlled with `max_depth` (how many questions) and `min_samples_leaf` (minimum bookings per leaf).

### Random Forest
- Many trees, each trained on a **bootstrap sample** (random rows with replacement).
- At every split only a random subset of features is allowed (`max_features`, e.g. sqrt(143) ≈ 12).
- Probability = **average** of the probabilities of all trees.
- Single trees are unstable (high variance); averaging many different trees cancels a lot of their mistakes.

### Extra Trees (Extremely Randomized Trees)
- Like Random Forest, but for each feature the split threshold is chosen **randomly**, and the best of
  these random splits is used. No bootstrap by default.
- More randomness → more different trees → more errors cancel out; also faster.

### Feature importance vs permutation importance
| | Built-in importance | Permutation importance |
|---|---|---|
| How | total Gini reduction from splits on the feature | drop in test ROC-AUC when the column is shuffled |
| Data | training | test |
| Direction (+/−) | no | no |
| Bias | favours features with many split points (lead_time, adr) | more reliable |

---

## 4. Ensemble models (`src/ensemble_models.py`)

### Bagging (Bootstrap AGGregatING)
- Many decision trees, each trained on a random sample of rows (bootstrap).
- Probability = average of all trees.
- Difference from Random Forest: features are not randomly limited at every split,
  so the trees look more alike and averaging removes fewer errors.

### AdaBoost (Adaptive Boosting, SAMME)
- Small trees trained **one after another**, each focusing on the bookings the previous ones got wrong.
- For each tree m:
  - weighted error: `err_m = Σ w_i · [wrong_i] / Σ w_i`
  - tree "say": `α_m = learning_rate · log((1 − err_m) / err_m)`
  - wrong bookings get more weight: `w_i = w_i · e^(α_m)` (then normalised)
- Final score = `Σ α_m · tree_m(x)` (weighted vote of all trees).
- Weakness: noisy bookings that can never be predicted keep getting more weight.

---

## 5. Boosting models (`src/boosting_models.py`)

### Gradient Boosting (classification)
- Works on the **log-odds** scale:
  - `F0 = log(p / (1 − p))` where p = cancel rate in training data
  - for each tree m: `residual = y − sigmoid(F(m−1))` (actual 0/1 minus predicted probability)
  - train a small regression tree on the residuals
  - `F(m) = F(m−1) + learning_rate · tree_m(x)`
- Probability = `sigmoid(F_M(x))`.
- The residual is the negative gradient of log-loss → each tree is one step of gradient descent.

### XGBoost
- Gradient boosting + **second derivative** (hessian) of the loss for better split decisions and leaf values.
- Regularized objective:
  `objective = log-loss + γ · (number of leaves) + ½ · λ · Σ(leaf values²)`
- Leaf value: `w = −Σ gradients / (Σ hessians + λ)`
- `gamma`: minimum gain needed to make a split; `lambda`: shrinks leaf values;
  `subsample` / `colsample_bytree`: random rows / columns per tree.

### LightGBM
- Histogram-based: feature values are put into bins → much faster split search.
- **Leaf-wise growth**: always splits the leaf with the biggest gain (XGBoost grows level by level).
- Main setting `num_leaves`; too many leaves → overfitting.

### SHAP values
- `log-odds = base value + Σ shap_i`, `probability = sigmoid(log-odds)` (adds up exactly).
- shap > 0 pushes towards "cancel", shap < 0 towards "not cancel".
- Logistic regression: **one fixed weight per feature** for every booking.
  SHAP: a **different contribution for every booking** (captures combinations like
  "Portuguese guest **and** booked through agent 9").
