# Breast Cancer: **End-to-End Machine Learning Project**

<p align="center">
  <img src="./img.jpg" width="1000"/>
</p>

In this repository the work is divided into three stages:

* [**part 1** — Exploration of the dataset](./Breast%20Cancer%20-%20pt.%201.ipynb)
* [**part 2** — Dimensionality reduction (PCA, t-SNE)](./Breast%20Cancer%20-%20pt.%202.ipynb)
* [**part 3** — Classification](./Breast%20Cancer%20-%20pt.%203.ipynb)

Each notebook is self-contained and re-reads `breast.csv` from scratch, so they can be run in any order.

## 📊 **Dataset**

The breast cancer dataset is a classic binary classification dataset. It records physical measurements of
breast cell nuclei and whether the cells are benign or malignant.

The dataset is available on the [UCI machine learning repository](https://archive.ics.uci.edu/ml/datasets/Breast+Cancer+Wisconsin+%28Diagnostic%29),
or on [Kaggle](https://www.kaggle.com/datasets/uciml/breast-cancer-wisconsin-data). A copy is committed here as `breast.csv`.

* **569 samples** — 357 benign (62.7%), 212 malignant (37.3%)
* **30 numeric features**, in three groups of ten (`_mean`, `_se`, `_worst`), plus `id` and the `diagnosis` target
* **All three notebooks use only the 10 `_mean` features.** The `_se` and `_worst` columns are dropped by
  `data = data[data.columns[1:12]]` and never revisited, so the reported scores are *not* full-dataset scores.

## 🔧 **Environment**

The notebooks were executed on Python 3.9.10. They require `pandas`, `numpy`, `matplotlib`,
`seaborn`, `scikit-learn` and `xgboost`.

```bash
pip install pandas numpy matplotlib seaborn scikit-learn xgboost jupyter
```

> ⚠️ Version-sensitive. See "Won't run on current libraries" below — the notebooks were written against
> **seaborn < 0.12** and **pandas < 2.0** and will raise on newer releases.

## 🐞 **Known issues**

A read-through of the three notebooks turned up the following. They are documented rather than silently
patched, since the committed outputs were produced with the code as it stands.

### Correctness

1. **ROC curves are labelled with the wrong model names** — *part 3, §3.4*.
   `roc_info` is sorted by AUC, but the legend pulls names from the **unsorted** insertion-order list:
   ```python
   roc_info = roc_info.sort_values(by=['roc_auc'], ascending=True)
   ...
   plt.plot(roc_info.iloc[i,0], roc_info.iloc[i,1], label='AUC = %.4f, %s' % (roc_info.iloc[i,3], model[i]))
   ```
   Row `i` of the sorted frame is paired with `model[i]` of the unsorted list, so the AUC value and the
   model name in each legend entry belong to different models. Fix: use `roc_info.index[i]`.

2. **The PCA decision boundary uses a coefficient as the intercept** — *part 2, §5.2*.
   The logistic model is fit on all **10** principal components, so `np.append(model.coef_[0], model.intercept_[0])`
   puts the intercept at index **10**. The plot reads index 2:
   ```python
   b = coefficients['pca'][1][2]   # this is w3, not the intercept
   ```
   The drawn line is therefore not the model's decision boundary. (The t-SNE version of the same block is
   correct only by accident — it has 2 features, so index 2 *is* the intercept.) Beyond the indexing, a
   boundary from a 10-D model cannot be drawn in the PC1/PC2 plane at all; the model should be refit on
   the two components being plotted.

3. **AUC is computed but never reported** — *part 3, §3.3*. The loop builds an `auc` list and the header
   comment promises it, but `results` is assembled without it, so the summary table and the highlighted
   "best model" view show no AUC column.

4. **Cross-validation scores are computed on the full dataset** — *part 3, §3.2*.
   `cross_val_score(current_model, x, y, cv=crossvalidation)` runs over `x`/`y`, which include the held-out
   third used for `Accuracy_test`. `Accuracy_CV_mean` is optimistic and is not comparable to the test-set
   metrics printed beside it.

5. **The "reproducible results" claim does not hold.**
   * *part 3* sets `random_state = 42` but `StratifiedKFold(n_splits=10, shuffle=True)` is left without one,
     so every re-run gives different CV means and standard deviations.
   * *part 2* calls `TSNE(n_components=2)` with no `random_state`, so the t-SNE embedding — and the logistic
     regression fit on it — changes on every run.

6. **No feature scaling before distance- and penalty-based models** — *part 3, §3.1*.
   Parts 1 and 2 standardise the features, part 3 does not. `area_mean` (≈ 150–2500) dwarfs
   `smoothness_mean` (≈ 0.05–0.16), so the kNN distances are effectively computed on `area_mean` alone
   and the L1/L2 penalties are applied to coefficients on incomparable scales. The tree/boosting models are
   unaffected; the kNN and logistic rows are the ones to distrust. Wrap them in a
   `Pipeline(StandardScaler(), …)` so the scaler is refit inside each CV fold.

7. **t-SNE is used as if it were a supervised feature transform** — *part 2, §5.2*.
   The embedding is fit on all 569 samples and *then* split into train/test, so test-point coordinates were
   built using test-point information. t-SNE also has no `transform` for unseen data, so the fitted model
   cannot be applied to anything new. The PCA-vs-t-SNE accuracy comparison should be read as illustration
   only.

8. **`inplace=True` on a chained selection may silently no-op** — all three notebooks, *§2*:
   ```python
   data['diagnosis'].replace(to_replace=['B','M'], value=[0,1], inplace=True)
   ```
   `data` is itself a slice (`data = data[data.columns[1:12]]`), so this is chained assignment. Under
   pandas 2.x Copy-on-Write and in pandas 3.x the target is a temporary and the write is discarded —
   `diagnosis` stays `'B'`/`'M'`, and part 3 then fails in `precision_score` (which defaults to `pos_label=1`).
   Fix: `data = data.assign(diagnosis=data['diagnosis'].map({'B': 0, 'M': 1}))`.

9. **Loop variable shadows the feature matrix** — *part 3, §3.3*:
   ```python
   colors = ['grey' if (x < max(results.iloc[:,3+i])) else 'red' for x in results.iloc[:,3+i]]
   ```
   `x` is the feature DataFrame defined in §3.1. After this cell it is a float, so re-running the fitting
   cell without restarting the kernel raises. Same pattern in the sorted-plot cell below it.

10. **`XGBClassifier(eval_metric='mlogloss')`** — *part 3, §3.1*. This is a binary problem; the multiclass
    metric is the wrong choice for it (`logloss` is the intended one). Affects reported eval metrics only,
    not the fitted model.

### Data

11. **`breast.csv` has a trailing comma on the header line**, so `pd.read_csv` creates a 33rd all-`NaN`
    column, `Unnamed: 32` (visible in the `data.columns` output of part 1). It happens to be dropped by the
    `[1:12]` slice — but the null check in §2 runs *after* that slice, so the notebooks report "no missing
    values" without ever having looked at the column that is entirely missing. Use
    `pd.read_csv('./breast.csv').dropna(axis=1, how='all')`.

### Won't run on current libraries

12. **Positional `x`/`y` in `sns.barplot`** was removed in **seaborn 0.12**; these five calls now raise
    `TypeError`:
    * part 2 §3.3 — three `sns.barplot(indeces, explained_var, …)` calls
    * part 3 §3.3 — `sns.barplot(results['Model'], results.iloc[:,3+i], …)` and its sorted twin

    Fix by naming the arguments: `sns.barplot(x=indeces, y=explained_var, …)`. The same cells also pass
    `palette=` without `hue=`, which is deprecated in seaborn 0.14.

13. **`warnings.filterwarnings("ignore")` at the top of every notebook** hides exactly the
    `SettingWithCopyWarning`, `FutureWarning` and sklearn convergence warnings that would have surfaced
    issues 8 and 12. Worth removing while working on the above.

### Notebook hygiene

14. **Execution counts are non-monotonic and non-contiguous** (part 2 runs 147 → 2 → 5 → … → 186), so the
    committed outputs do not correspond to a clean top-to-bottom run. In particular, part 2 §5.2 mutates
    `pca_data` in place:
    ```python
    pca_data['diagnosis'] = data['diagnosis']
    ```
    Re-running the model-fitting cell after that one trains the classifier with the target included as an
    11th feature — perfect leakage and 100% accuracy. Restart and Run All before trusting any output.

## ▶️ **Reproducing**

```bash
git clone https://github.com/yamiamit/Breast-Cancer-Prediction.git
cd Breast-Cancer-Prediction
jupyter notebook
```

Use *Kernel → Restart & Run All* on each notebook; see issue 14 for why running cells out of order matters here.

## 📈 **Results** (part 3, test set = 1/3 of the data, 10 `_mean` features)

| Model | Accuracy (test) | Precision | Recall | F1 |
|---|---|---|---|---|
| Ridge Unregularized | 0.953 | 0.940 | 0.926 | 0.933 |
| Ridge | 0.953 | 0.928 | 0.941 | 0.934 |
| Lasso | 0.942 | 0.913 | 0.926 | 0.920 |
| kNN (k=5) | 0.905 | 0.879 | 0.853 | 0.866 |
| kNN (k=100) | 0.889 | 1.000 | 0.691 | 0.817 |
| Decision Tree | 0.921 | 0.884 | 0.897 | 0.891 |
| Random Forest | 0.932 | 0.910 | 0.897 | 0.904 |
| Ada Boost | 0.963 | 0.955 | 0.941 | 0.948 |
| XGB | **0.968** | 0.931 | **0.985** | **0.957** |

Boosting leads, and the two kNN rows are the ones most likely to move once issue 6 is addressed.
Recall is the metric that matters most here — a false negative is a missed malignancy — which makes
`kNN_100`'s perfect precision at 0.691 recall the worst result in the table despite its respectable accuracy.
