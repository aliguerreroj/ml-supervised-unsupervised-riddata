# Machine Learning Case Study — Supervised Classification & Unsupervised Clustering

End-to-end machine learning project covering **both core paradigms** of classical ML in a single case study: a **supervised classification** model to detect cardiac arrhythmias from ECG signals, and an **unsupervised clustering** model to segment customers for targeted marketing.

Developed as part of the Master's in Data Science & Business Analytics (IMMUNE Technology Institute).

---

## 📋 Overview

The case study is framed around *RiseData*, a company that (1) validates Automated External Defibrillators (AEDs) before deployment, and (2) wants to segment its customer base. The project is split into two independent notebooks:

| Part | Notebook | Problem type | Technique |
|------|----------|--------------|-----------|
| **1** | `part1_ecg_classification.ipynb` | Supervised — Binary classification | Logistic Regression, Random Forest, XGBoost |
| **2** | `part2_customer_segmentation.ipynb` | Unsupervised — Clustering | K-Means (Elbow + Silhouette) |

---

## 🫀 Part 1 — ECG Arrhythmia Classification (Supervised)

**Goal:** classify 4-second ECG windows as *normal* (0) or *affected/shockable* (1), so an AED can decide whether to advise a shock. Target: >85% accuracy.

**Dataset:** 9,146 records × 30 numerical features extracted from the ECG (temporal, spectral, time-frequency and complexity parameters), based on *Alonso-Atienza et al., "Machine Learning Techniques for the Detection of Shockable Rhythms in AEDs"* (PLOS One, 2016).

### Key decisions
- **Class imbalance (83% / 17%) reframes the metric.** Since a trivial "always normal" classifier already reaches ~83% accuracy, the accuracy target is misleading on its own. Because this is a life-saving device where the **false negative is the critical error**, the project optimizes and reports **recall of the minority class**, F1 and ROC-AUC — not accuracy alone.
- **Strong multicollinearity** (11 feature pairs with correlation > 0.9, all derived from the same signal) motivated **tree-based models** (robust to redundancy) over linear ones, and PCA was deliberately avoided to preserve interpretability.
- Imbalance handled with `class_weight` and **stratified splitting**.

### Results
- **XGBoost** was selected as the final model: it matched the best recall while improving accuracy, F1 and ROC-AUC, reducing false alarms without losing detections.
- On the **external test set** (`data_onu.csv`, never seen during training): **recall ≈ 1.0 (zero false negatives)**, accuracy ≈ 0.99, ROC-AUC ≈ 1.0 — confirming the model generalizes.

---

## 🛍️ Part 2 — Customer Segmentation (Unsupervised)

**Goal:** identify customer profiles from sales history to design differentiated marketing policies.

**Dataset:** 200 customers with `ID`, `Sex`, `Age`, `Income` and `Score` (purchase-behavior score).

### Key decisions
- **Feature selection driven by EDA.** A pairplot showed five clear groups in the **Income–Score** plane, while relationships involving Age were dispersed. Clustering was therefore built on **Income + Score**, reserving Age and Sex for profiling.
- **Optimal number of clusters** confirmed independently by the **Elbow method** and the **Silhouette score**, both pointing to **k = 5**.

### Results — five actionable segments
| Segment | Profile | Marketing strategy |
|---------|---------|--------------------|
| Premium / Star | High income, high score | VIP retention |
| Enthusiasts / Potential | Low income, high score, young | Cultivate loyalty |
| Standard core | Average everything | Cross-selling |
| Untapped opportunity | High income, low score | Activation (highest potential) |
| Low value | Low income, low score | Low-cost service |

Additional finding: **Sex is balanced across all clusters** (not a differentiator), while **Age correlates with score** (higher-spending segments are younger).

---

## 🗂️ Repository structure

```
.
├── README.md
├── part1_ecg_classification.ipynb
├── part2_customer_segmentation.ipynb
├── requirements.txt
└── data/
    ├── data_reto.csv        # Part 1 - training set
    ├── data_onu.csv         # Part 1 - external test set
    └── Clientes.csv         # Part 2 - customers (separator: ';')
```

---

## 🛠️ Tech stack

`Python` · `pandas` · `NumPy` · `scikit-learn` · `XGBoost` · `matplotlib` · `seaborn` · `Jupyter`

---

## 🚀 How to run

```bash
# 1. Clone the repository
git clone https://github.com/aliguerreroj/<repo-name>.git
cd <repo-name>

# 2. Install dependencies
pip install -r requirements.txt

# 3. Launch Jupyter and run the notebooks top to bottom
jupyter notebook
```

---

## 👤 Author

**Ali Alejandro Guerrero Jaimes** — Data Engineer & AI/ML Engineer
GitHub: [@aliguerreroj](https://github.com/aliguerreroj)

*Master's in Data Science & Business Analytics — IMMUNE Technology Institute*
