# Lung Cancer Detection Using Gene Expression

**Feature Extraction, Selection and Smart Combinations**

**Authors:** Bouchouit Besmala Khouloud, Zaeibat Wahiba, (Third Student)  
**Date:** April 30, 2026

---

## 📌 Global Idea of the Project

This project addresses the challenge of **binary classification of lung cancer subtypes** (Mesothelioma vs. ADCA) using high‑dimensional gene expression data. The dataset contains only **181 patient samples** (31 Mesothelioma, 150 ADCA) and **13,912 genes** – a classic "large p, small n" problem with severe class imbalance.

The key contributions are:

- Systematic comparison of **10 feature selection methods** (filter, wrapper, embedded) and **2 feature extraction methods** (PCA, autoencoder).
- Introduction of **smart combinations** (unions and intersections) of features selected by different families to obtain compact, interpretable gene signatures.
- Identification of a **7‑gene signature** (from Wrappers ∩ Embedded) that achieves high performance (test macro F1 = 0.8076) with minimal biological complexity.

---

## 🧬 Dataset Characteristics

- **Samples:** 181 patients (70% train / 30% test, stratified)
- **Genes:** 13,912 probe IDs
- **Target:** 1 = Mesothelioma (31 samples), 0 = ADCA (150 samples)
- **Noise level:** Analysis shows only 20.0% of genes have a linear relationship with the target, 17.9% have a non‑linear relationship, and **73.1% are pure noise** (no relationship at all).

> 💡 **What does “pure noise” mean?**  
> For 73% of the genes, the expression values are randomly distributed across the two cancer types. These features provide no predictive power and can cause overfitting if not removed. Feature selection is essential.

---

## 🔬 How to Test Linearity – Which Tools to Use

To decide which feature selection methods are appropriate, you should first assess whether relationships are linear, non‑linear, or mixed.

### Recommended Tools & Tests

| Tool / Test | What it detects | Implementation |
|-------------|----------------|----------------|
| **Ramsey RESET test** | Overall non‑linearity in a regression model | `statsmodels.stats.diagnostic.linear_reset` |
| **ANOVA F-test (`f_classif`)** | Linear dependencies only | `sklearn.feature_selection.f_classif` |
| **Mutual Information** | Any dependency (linear + non‑linear) | `sklearn.feature_selection.mutual_info_classif` |
| **Predictive Power Score (PPS)** | Asymmetric, model‑agnostic detection of linear/non‑linear | `ppscore` library |
| **Difference (MI – F‑test)** | High MI + low F‑test → non‑linear relationship | Custom comparison |

### How to Interpret

- **High F‑test, high MI** → linear relationship.
- **Low F‑test, high MI** → non‑linear relationship.
- **Low F‑test, low MI** → pure noise (discard).

### Choosing Methods Based on Linearity

| Data characteristic | Recommended feature selection | Recommended extraction |
|---------------------|-------------------------------|------------------------|
| Mostly linear | ANOVA, Pearson, Chi², RFE with LR/SVM, LASSO | PCA |
| Contains non‑linearities | Mutual Information, RFE with RF, RF/XGBoost importance | Autoencoder |
| Mixed / unknown | **Smart combinations** (union/intersection of linear + non‑linear methods) | Both PCA + autoencoder |

---

## 🧪 Outlier Detection: Should You Remove Them?

We performed outlier detection using **Isolation Forest** and **PCA + Mahalanobis distance** on the transposed dataset (181 patients, 13,912 genes).

### Decision

**We do NOT remove outliers** for the following reasons:

- The minority class (Mesothelioma) has only 31 samples – removing even 1–2 could destroy generalisation.
- With 73% pure noise, outlier scores are contaminated by random variation.
- Our models already use regularisation (C=0.1, max_depth=5) and SMOTE, which tolerate moderate outliers.

### What We Do Instead

- Flag potential outliers (list saved to `flagged_outliers.csv`) for manual inspection.
- Retain all samples during training and evaluation.
- Report that no samples were excluded, ensuring reproducibility.

---

## 🧠 Methodology

### Overall Pipeline

1. **Data preparation** – transpose so rows = patients, columns = genes. Extract target from patient IDs.
2. **Train/test split** – 70/30, stratified.
3. **Feature selection** (10 methods) – each selects top 20 features.
4. **Feature extraction** (2 methods) – PCA and Autoencoder, each producing 20 components.
5. **SMOTE** – balance training set (minority oversampled to 110).
6. **Classification** – LogisticRegression, LinearSVM, RandomForest, XGBoost. 5‑fold CV + test evaluation.
7. **Smart combinations** – unions and intersections of feature sets from different families.
8. **Evaluation metric** – macro F1 (primary), accuracy, precision, recall.

### Feature Selection Methods

| Category | Methods |
|----------|---------|
| **Filter** | MI, ANOVA, Pearson, Chi² |
| **Wrapper** | RFE with LogisticRegression, SVM, RandomForest |
| **Embedded** | LASSO, RandomForest importance, XGBoost importance |

### Feature Extraction Methods

- **PCA** – linear, 20 components.
- **Autoencoder** – non‑linear (placeholder, architecture to be defined).

### Smart Combinations (Unions & Intersections)

Examples:  
- `Filters_Intersection` – common genes across MI, ANOVA, Pearson, Chi².  
- `Wrappers_Embedded_Intersection` – overlap of all wrapper and embedded genes (yielded **7 genes**).  
- `All_Union` – union of all 10 selection methods.

---

## 📊 Results

### Best Individual Method

| Feature set | Model | Test macro F1 | Test accuracy | Test precision | Test recall |
|-------------|-------|---------------|---------------|----------------|--------------|
| **PCA (20 comp)** | RandomForest | **0.8778** | 0.9273 | 0.8523 | 0.9118 |

- PCA + RandomForest outperformed all supervised selection methods.
- Likely because unsupervised projection averages out the 73% noise.

### Best Smart Combination (Small Gene Signature)

| Combination | #Features | Model | Test macro F1 | Test accuracy |
|-------------|-----------|-------|---------------|----------------|
| **Wrappers_Embedded_Intersection** | **7** | LogisticRegression | **0.8076** | 0.8727 |

**The 7‑gene signature:**  
`40318_at, 33422_at, 38743_f_at, 539_at, 41139_at, 37954_at, 37578_at`

This compact set achieves performance close to individual filter methods (MI with 20 genes gave F1 = 0.8076), demonstrating that intersecting complementary methods yields interpretable, high‑performing signatures.

### Performance of Other Notable Combinations

| Combination | #Features | Best model | Test macro F1 |
|-------------|-----------|------------|----------------|
| Filters_Wrappers_Intersection | 12 | RandomForest | 0.8167 |
| Filters_Union | >20 | XGBoost | ~0.82 |

---

## 🛠️ How to Run the Code

### Requirements

```bash
pip install pandas numpy scikit-learn imbalanced-learn xgboost scipy matplotlib
