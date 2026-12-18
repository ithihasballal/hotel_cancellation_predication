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
