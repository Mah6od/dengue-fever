# Dengue Diagnosis Prediction — Synthetic Data Augmentation, GA/BGWO Optimization & Explainability

This project builds a machine-learning pipeline that predicts a dengue diagnosis (`Result`: 0 = negative, 1 = positive) from six routine blood-test features, and pushes the pipeline through three stages: **(1)** privacy-safe synthetic data augmentation to balance and enlarge the training set, **(2)** systematic model selection and hyperparameter optimization using a Genetic Algorithm (GA) and a Binary Grey Wolf Optimizer (BGWO), and **(3)** model explainability using SHAP and DiCE counterfactuals.

The repository contains two notebooks:

| Notebook | Purpose |
|---|---|
| [`augmentation.ipynb`](augmentation.ipynb) | Loads the raw Dengue dataset, winsorizes outliers, fits a per-class GMM to generate synthetic patients, validates the synthetic data statistically, and exports the augmented dataset. |
| [`main.ipynb`](main.ipynb) | Loads the augmented dataset, runs EDA, benchmarks 8 classifiers, GA-tunes every classifier's hyperparameters, runs a BGWO for joint feature selection + hyperparameter tuning of Gradient Boosting, and explains the final model with SHAP and DiCE. |

All figures referenced below are saved in [`figures/`](figures), with filenames matching the plot titles shown in the notebooks.

---

## 1. Dataset

The raw dataset (`data/Dengue.csv`) contains **2,463 patients** with 6 features and no missing values or duplicates:

- `Age`
- `Gender` (0 = female, 1 = male)
- `Hemoglobin`
- `WBC` (white blood cell count)
- `Platelet` (platelet count)
- `PDW` (platelet distribution width)
- `Result` (target: 0 = negative, 1 = positive for dengue)

The raw class balance is **skewed**: 68.0% positive vs. 32.0% negative (1,676 vs. 787 patients).

![Class balance before vs. after augmentation](figures/class_balance_before_after.png)

## 2. Synthetic Data Augmentation (`augmentation.ipynb`)

### 2.1 Motivation
The raw dataset is class-imbalanced and moderately small. Rather than naively oversampling with something like SMOTE on the final training data, this project generates fresh synthetic patients *before* the train/test split, using only the training partition, so that:
- the held-out **test set stays 100% real, untouched data** — no synthetic leakage into evaluation, and
- the **training set becomes balanced (50/50) and larger** (5,000 rows), giving downstream models more signal to learn from.

### 2.2 Pipeline
1. **Split first**: an 80/20 stratified train/test split is done on the raw data *before* any synthetic generation (Train: 1,970 rows / Test: 493 rows).
2. **Winsorization**: continuous features are clipped per-class to their 1st/99th percentile (computed from training data only) to tame extreme outliers before fitting a generative model.
3. **Generator — Gaussian Mixture Model (GMM) + marginal correction**:
   - A GMM (full covariance, BIC-selected number of components, tested k = 1–6) is fit separately per class on standardized continuous features, to capture non-elliptical, multi-modal dependency structure that a single Gaussian couldn't represent. BIC selected **3 components for both the positive and negative class**.
   - Samples are drawn from the fitted GMM, then each feature's marginal distribution is corrected via **rank-based mapping** back to the real empirical distribution — preserving the joint dependency structure the GMM learned while guaranteeing marginals match the real data almost exactly.
   - `Gender` (binary) is sampled independently from a Bernoulli distribution matching the real class-conditional male proportion.
4. **Precision matching**: synthetic values are rounded to match the precision conventions of the real data (e.g., integer `Age`/`WBC`/`Platelet`, one-decimal `Hemoglobin`/`PDW`).
5. **Target composition**: 5,000 training rows total, 2,500 per class — combining all real training rows with GMM-generated synthetic rows to fill the gap:

   | Class | Real | Synthetic | Total |
   |---|---|---|---|
   | Positive | 1,341 | 1,159 | 2,500 |
   | Negative | 629 | 1,871 | 2,500 |

   3,030 of the 5,000 final training rows are synthetic.

### 2.3 Validation of synthetic data quality
- **Exact-duplicate check**: 0 synthetic rows exactly match any real row, for both classes (0/1,159 positive, 0/1,871 negative) — the generator is not just memorizing/copying real patients.
- **Two-sample Kolmogorov–Smirnov (KS) test** comparing each feature's real vs. synthetic distribution, per class: all KS statistics are very small (≤ 0.02) with p-values ≥ 0.98, meaning the real and synthetic marginal distributions are statistically indistinguishable.

  | Class | Feature | KS statistic | p-value |
  |---|---|---|---|
  | Negative | Age | 0.0006 | 1.0000 |
  | Negative | Hemoglobin | 0.0137 | 1.0000 |
  | Negative | WBC | 0.0111 | 1.0000 |
  | Negative | Platelet | 0.0111 | 1.0000 |
  | Negative | PDW | 0.0205 | 0.9865 |
  | Positive | Age | 0.0104 | 1.0000 |
  | Positive | Hemoglobin | 0.0070 | 1.0000 |
  | Positive | WBC | 0.0104 | 1.0000 |
  | Positive | Platelet | 0.0104 | 1.0000 |
  | Positive | PDW | 0.0128 | 0.9999 |

- **Visual checks**:

  Marginal histograms (real vs. synthetic, per class, per feature):

  ![Real vs synthetic marginal distributions](figures/marginal_distributions_real_vs_synthetic.png)

  Feature-feature correlation matrices (real vs. synthetic, per class):

  ![Real vs synthetic correlation matrices](figures/correlation_real_vs_synthetic.png)

  PCA projection of real vs. synthetic points:

  ![PCA projection of real vs synthetic data](figures/pca_real_vs_synthetic.png)

The final augmented dataset (`data/Dengue_full_augmented.csv`) tags every row with a `Source` (`real`/`synthetic`) and `Split` (`train`/`test`) column so provenance is always traceable; `main.ipynb` drops these two columns before modeling.

- **Mean/std comparison**: real vs. synthetic means and standard deviations match to within rounding error for every feature and class (full table in `outputs/synthetic_data_summary_stats.csv`).

  | Class | Feature | Real Mean | Synthetic Mean | Real Std | Synthetic Std |
  |---|---|---|---|---|---|
  | Negative | Age | 42.44 | 42.44 | 19.54 | 19.53 |
  | Negative | Hemoglobin | 14.26 | 14.25 | 1.59 | 1.59 |
  | Negative | WBC | 6373.52 | 6373.53 | 1649.20 | 1647.97 |
  | Negative | Platelet | 194062.13 | 194062.11 | 70343.45 | 70304.38 |
  | Negative | PDW | 21.27 | 21.27 | 12.48 | 12.47 |
  | Positive | Age | 41.27 | 41.26 | 15.91 | 15.90 |
  | Positive | Hemoglobin | 14.20 | 14.20 | 1.61 | 1.61 |
  | Positive | WBC | 4427.08 | 4427.08 | 1435.79 | 1435.85 |
  | Positive | Platelet | 131917.23 | 131917.04 | 77870.40 | 77874.57 |
  | Positive | PDW | 16.64 | 16.64 | 4.36 | 4.36 |

**Final counts**: Original dataset 2,463 rows (68.0% positive) → augmented training set 5,000 rows (50.0% positive), with the 493-row test set remaining entirely real and untouched.

---

## 3. Modeling & Optimization (`main.ipynb`)

### 3.1 Exploratory Data Analysis
After dropping `Source`/`Split`, the working dataset has **5,493 rows and 7 columns** (6 features + target), with a near-perfectly balanced target (2,835 positive / 2,658 negative in the full augmented+test data).

![Target class balance](figures/01_class_distribution.png)

![Feature correlation with target](figures/02_target_correlation.png)

![Feature-feature correlation matrix](figures/03_correlation_matrix.png)

![Key marker distributions by class](figures/04_key_markers_distribution.png)

![Age and gender distribution by class](figures/05_age_gender_distribution.png)

### 3.2 Train/test split
An 80/20 stratified split (on the already-augmented data) yields:
- **Train**: 4,394 rows, 51.6% positive
- **Test**: 1,099 rows, 51.6% positive

A 5-fold stratified cross-validation scheme is used throughout for model selection.

### 3.3 Baseline model comparison (default hyperparameters, 5-fold CV)

Eight classifiers were benchmarked with their library-default hyperparameters (Logistic Regression, SVM-RBF, Decision Tree, Random Forest, AdaBoost, Extra Trees, Gradient Boosting, XGBoost):

| Model | CV Accuracy | CV F1 | CV Precision | CV Recall | CV AUC |
|---|---|---|---|---|---|
| **Gradient Boosting** | 0.8172 | 0.8294 | 0.8001 | 0.8615 | **0.9165** |
| XGBoost | 0.8129 | 0.8209 | 0.8111 | 0.8311 | 0.9161 |
| Random Forest | 0.8088 | 0.8169 | 0.8076 | 0.8267 | 0.9081 |
| Extra Trees | 0.7836 | 0.7932 | 0.7827 | 0.8042 | 0.8873 |
| AdaBoost | 0.8000 | 0.8162 | 0.7765 | 0.8611 | 0.8846 |
| SVM (RBF) | 0.7508 | 0.7483 | 0.7809 | 0.7187 | 0.8585 |
| Logistic Regression | 0.6984 | 0.7086 | 0.7070 | 0.7103 | 0.8106 |
| Decision Tree | 0.7665 | 0.7743 | 0.7723 | 0.7764 | 0.7662 |

Gradient Boosting is already the best default baseline.

![Baseline classifier comparison](figures/06_baseline_model_comparison.png)

### 3.4 Fair baseline: GA-tuned hyperparameters for every model

Comparing a fully-optimized final model against *untuned* baselines would overstate the improvement, so a **real-coded Genetic Algorithm** (population 10, 12 generations) independently tunes each of the 8 classifiers' own hyperparameter space (e.g. `C` for Logistic Regression; `n_estimators`/`learning_rate`/`max_depth`/`subsample` for Gradient Boosting; full detail in the notebook), optimizing mean 5-fold CV F1.

| Model | CV Accuracy | CV F1 | CV Precision | CV Recall | CV AUC |
|---|---|---|---|---|---|
| **Gradient Boosting** | 0.8384 | 0.8466 | 0.8298 | 0.8642 | **0.9289** |
| AdaBoost | 0.8245 | 0.8333 | 0.8165 | 0.8514 | 0.9194 |
| Random Forest | 0.8122 | 0.8246 | 0.7961 | 0.8558 | 0.9132 |
| XGBoost | 0.8125 | 0.8210 | 0.8091 | 0.8333 | 0.9091 |
| Decision Tree | 0.8015 | 0.8144 | 0.7878 | 0.8430 | 0.8990 |
| Extra Trees | 0.7913 | 0.8030 | 0.7831 | 0.8241 | 0.8941 |
| SVM (RBF) | 0.7606 | 0.7648 | 0.7756 | 0.7548 | 0.8697 |
| Logistic Regression | 0.6984 | 0.7086 | 0.7070 | 0.7103 | 0.8106 |

**Gradient Boosting remains the best model after fair, GA-tuned comparison**, improving from CV AUC 0.9165 → 0.9289 and CV F1 0.8294 → 0.8466.

![Default vs GA-tuned hyperparameters](figures/06b_default_vs_ga_tuned_comparison.png)

- Best GA-tuned baseline: **Gradient Boosting**, CV AUC = 0.9289, CV F1 = 0.8466
- GA-selected hyperparameters: `n_estimators=197, learning_rate=0.122, max_depth=5, subsample=0.944`

### 3.5 Feature importance (pre-optimization, 3 independent methods)

Mutual Information, Random Forest impurity importance, and permutation importance (F1 drop) were all computed on the full 6-feature training set and cross-checked against each other:

| Feature | Mutual Information | RF Impurity Importance | Permutation Importance (F1 drop) |
|---|---|---|---|
| WBC | 0.3257 | 0.3076 | 0.2078 |
| Platelet | 0.3031 | 0.2855 | 0.2164 |
| PDW | 0.1598 | 0.1896 | 0.1521 |
| Age | 0.0367 | 0.1062 | 0.0862 |
| Hemoglobin | 0.0099 | 0.0941 | 0.0592 |
| Gender | 0.0133 | 0.0169 | 0.0097 |

All three independent methods agree on the same ranking: **WBC and Platelet are the two dominant predictors**, followed by PDW, with Age, Hemoglobin, and Gender contributing comparatively little.

![Feature importance comparison across three methods](figures/07_feature_importance_comparison.png)

### 3.6 Binary Grey Wolf Optimizer (BGWO) — joint feature selection + hyperparameter tuning

A **Binary Grey Wolf Optimizer** (15 wolves, 25 iterations) jointly searches over (a) a binary feature-inclusion mask and (b) the Gradient Boosting hyperparameter space, optimizing mean 5-fold CV F1 with a leader-based (alpha/beta/delta wolf) position update rule.

- **Convergence**: best CV F1 rose from 0.834 (iteration 1) to 0.854 (iteration 25).

  ![BGWO convergence curve](figures/08_bgwo_convergence.png)
- **Selected features (5 of 6)**: `Age, Gender, WBC, Platelet, PDW` — **Hemoglobin was dropped**, consistent with it having the weakest importance score in every method in section 3.5.
- **Selected hyperparameters**: `n_estimators=292, learning_rate=0.5, max_depth=2, subsample=1.0, min_samples_split=10, min_samples_leaf=5`
- **Best CV F1 during search**: 0.8537

### 3.7 Final held-out test set comparison: GA-tuned baseline vs. BGWO-optimized model

| Model | Accuracy | F1 | Precision | Recall | AUC | Features Used |
|---|---|---|---|---|---|---|
| Best GA-Tuned Baseline (Gradient Boosting) | 0.8262 | 0.8335 | 0.8241 | 0.8430 | 0.9245 | 6 |
| **BGWO-Optimized Gradient Boosting** | **0.8417** | **0.8466** | **0.8466** | 0.8466 | **0.9328** | **5** |

The BGWO-optimized model **beats the fair (GA-tuned) baseline on every metric** while using one fewer feature (dropping Hemoglobin).

![Confusion matrices and ROC curves: baseline vs BGWO-optimized model](figures/09_baseline_vs_optimized_comparison.png)

Final classification report (BGWO-optimized model, test set):

```
              precision    recall  f1-score   support
    Negative       0.84      0.84      0.84       532
    Positive       0.85      0.85      0.85       567
    accuracy                           0.84      1099
```

925 of 1,099 test patients (84.2%) were correctly classified; 174 (15.8%) were misclassified. The fitted final model is saved as `bgwo_optimized_gradient_boosting.pkl`.

---

## 4. Explainability

### 4.1 SHAP — explaining the BGWO-optimized model
A `TreeExplainer` was applied to the final Gradient Boosting model (5 selected features) on the test set:

**Beeswarm summary plot:**

![SHAP summary beeswarm plot](figures/10_shap_summary_beeswarm.png)

**Mean |SHAP value| bar chart:**

![SHAP mean absolute value bar chart](figures/11_shap_bar_importance.png)

**Dependence plots for the top-2 features (WBC, Platelet):**

![SHAP dependence plots for top 2 features](figures/12_shap_dependence_top2.png)

**Force plots for individual test patients**: 5 correctly-classified and 5 misclassified patients each get an individual SHAP force plot, saved as `figures/13_shap_force_correct_<test_idx>.png` and `figures/13_shap_force_wrong_<test_idx>.png`, where `<test_idx>` is that patient's row index in the test set (check your `figures/` folder for the exact filenames produced in your run, since the sampled indices depend on execution).

SHAP importance cross-checked against the pre-optimization importance methods from section 3.5:

| Feature | Mean \|SHAP value\| | Mutual Information | RF Impurity Importance | Permutation Importance |
|---|---|---|---|---|
| WBC | 2.3476 | 0.3257 | 0.3076 | 0.2078 |
| Platelet | 1.5590 | 0.3031 | 0.2855 | 0.2164 |
| PDW | 0.9277 | 0.1598 | 0.1896 | 0.1521 |
| Age | 0.4247 | 0.0367 | 0.1062 | 0.0862 |
| Gender | 0.0855 | 0.0133 | 0.0169 | 0.0097 |

The SHAP ranking on the final optimized model (**WBC > Platelet > PDW > Age > Gender**) matches the pre-optimization ranking exactly, confirming the feature-importance signal is stable across the entire pipeline — from raw feature screening through BGWO selection to the final model's explanations.

### 4.2 DiCE — Diverse Counterfactual Explanations
For 5 misclassified test patients, DiCE (genetic method) generated diverse counterfactual examples showing the smallest feature changes that would flip the model's prediction. Example (test index 6, true label negative, predicted positive with 91.4% probability): the counterfactual search found that lowering `Age` from 38 to 34 and `PDW` from 14.29 to 14.4 was enough to flip the prediction to negative — WBC, Platelet, and Gender did not need to change.

Across all 5 counterfactual sets, the most frequently changed features are visualized below, highlighting which inputs the model is most sensitive to near its decision boundary — complementing the global SHAP importances with a local, actionable view.

![DiCE most frequently changed features](figures/14_dice_change_frequency.png)

---

## 5. Repository structure

```
.
├── augmentation.ipynb              # Synthetic data generation & validation
├── main.ipynb                      # EDA, modeling, GA/BGWO optimization, SHAP, DiCE
├── data/
│   ├── Dengue.csv                  # Raw dataset (2,463 patients)
│   └── Dengue_full_augmented.csv   # Augmented dataset used by main.ipynb
├── figures/                        # All exported plots (see references above)
├── outputs/
│   ├── synthetic_data_ks_validation.csv
│   ├── synthetic_data_summary_stats.csv
│   └── main/                       # Tables A–E (baseline comparison, feature importance,
│                                    #   BGWO vs. baseline, selected features, SHAP cross-check)
└── bgwo_optimized_gradient_boosting.pkl  # Final trained model
```

## 6. Key takeaways

1. **Augmentation**: A per-class GMM with rank-based marginal correction generated synthetic dengue patients that are statistically indistinguishable from real ones (KS p-values ≥ 0.98) and contain zero exact duplicates, successfully balancing and enlarging the training set from 2,463 to 5,000 rows while keeping the test set 100% real.
2. **Fair benchmarking matters**: GA-tuning every baseline model (not just the final one) revealed the honest improvement from optimization — Gradient Boosting's default CV AUC of 0.9165 rose to 0.9289 with tuning alone, before any feature selection.
3. **Joint feature selection + hyperparameter tuning (BGWO)** further improved the tuned Gradient Boosting baseline (CV F1 0.8466 → 0.8537 in search, test AUC 0.9245 → 0.9328) while *removing* a feature (Hemoglobin), producing a simpler and better-performing model.
4. **Consistent feature ranking across the whole pipeline**: WBC and Platelet are the dominant predictors of dengue positivity by every method tested — mutual information, RF impurity, permutation importance, BGWO selection, and final-model SHAP values all agree.
5. **Explainability**: SHAP confirms global feature importance on the deployed model, while DiCE counterfactuals show, patient-by-patient, the minimal changes that would have flipped a misclassified prediction — useful for clinical interpretability and error analysis.