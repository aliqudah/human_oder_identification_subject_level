# Human Odor Identifier Using Machine Learning with Subject-Level Cross-Validation

[DOI](https://www.google.com/search?q=https%3A%2F%2Fdoi.org%2F10.1371%2Fjournal.pone.0364743)   

This repository contains the complete, reproducible Python code, raw chromatographic dataset, and analysis pipeline for the published *PLOS ONE* article:

> **Al-Issa YM, Alqudah AM, Rossner A, Schuckers S (2026).** *Towards Building a Human Odor Identifier Using Machine Learning with Subject-Level Cross-Validation.* **PLOS ONE.** DOI: [10.1371/journal.pone.0364743](https://www.google.com/search?q=https%3A%2F%2Fdoi.org%2F10.1371%2Fjournal.pone.0364743)

The codebase processes raw Gas Chromatography–Mass Spectrometry (GC/MS) peak-table text files, applies domain-specific physics-informed signal-level data augmentation, extracts compact chromatographic features, and evaluates machine learning and deep learning models for both sampling-method classification and 22-subject human odor identification using Volatile Organic Compounds (VOCs).

---

## 📑 Table of Contents

 1. [Scientific Overview](#-scientific-overview)
 2. [Key Features of the Codebase](#-key-features-of-the-codebase)
 3. [PLOS ONE Reviewer Revisions](#-plos-one-reviewer-revisions)
 4. [Repository Structure](#-repository-structure)
 5. [Prerequisites & Installation](#-prerequisites--installation)
 6. [Data Preparation](#-data-preparation)
 7. [Usage & Execution](#-usage--execution)
 8. [Outputs & Visualizations](#-outputs--visualizations)
 9. [Methodology Summary](#-methodology-summary)
10. [Citation](#-citation)
11. [Funding & License](#-funding--license)

---

## 🔬 Scientific Overview

Human body odor, composed of Volatile Organic Compounds (VOCs), exhibits individual-specific chemical signatures with potential as a biometric modality. This repository implements an automated electronic nose (e-nose) analysis pipeline evaluated on a cohort of **22 adult human subjects** comprising **132 skin emanation samples** (5,113 chromatographic peaks) collected via HP 5890 GC / HP 5971 MS using 50/30 µm DVB/CAR/PDMS SPME fibers.

Samples were collected across two sessions per subject using three distinct sampling modalities:

1. **Arm/Funnel Apparatus (A / FA)** — 44 samples
2. **Gauze Swab (G)** — 44 samples
3. **Suit Fabric (S)** — 44 samples

### Key Published Findings

* **Task 1 — Sampling-Method Classification (3 Classes, Unaugmented):** A feed-forward neural network (`128 → 64 → 3`) evaluated under **subject-level 5-fold `GroupKFold`** cross-validation on 132 unaugmented samples achieved **76.7 ± 7.5% accuracy** (Macro-F1: **74.9 ± 9.0%**, Specificity: **88.3 ± 3.7%**, Macro-AUC: **88.3 ± 5.5%**), with **96.0% recall** on Gauze swab samples.
* **Task 2 — Subject Identification (22 Subjects, 11 Classifiers):** Evaluated using **5-fold stratified cross-validation** with physics-informed signal-level augmentation applied strictly to training data (isolated unaugmented test samples), **Random Forest** achieved the highest performance with **84.36 ± 1.94% accuracy**, **86.32 ± 1.31% macro precision**, **84.36 ± 1.94% macro recall**, **84.18 ± 1.98% macro F1-score**, **98.93 ± 0.26% macro AUC**, and **91.46 ± 1.09% macro AP**.

---

## ✨ Key Features of the Codebase

* **Robust GC/MS Parsing:** Automatically parses raw `.TXT` chromatogram peak tables exported from HP ChemStation (retention time, peak height, raw/corrected area, and percentage values).
* **Physics-Informed Signal Augmentation:** Implements a custom `VOCSignalAugmenter` class that simulates realistic chromatographic artifacts strictly on training splits:
  * Baseline Gaussian white noise ($\sigma = 0.02 \cdot \text{std}$) and low-frequency sinusoidal drift
  * Retention time shifting ($\pm 3\%$) simulating column pressure/temperature fluctuations
  * Intensity scaling ($0.85\text{–}1.15$, $\pm 15\%$) simulating injection volume or detector sensitivity variation
  * 1D Gaussian peak broadening simulating column diffusion
  * Simulated column aging (up to 2% retention time increase with 0.5%–7% intensity loss)
* **Compact Feature Engineering:** Extracts 56 peak/RT descriptors for sampling-method classification and 80 standardized signal descriptors (after 1D Gaussian smoothing and prominence-based peak detection) for 22-subject identification, standardized with `StandardScaler`.
* **Subject-Level & Leak-Free Validation:** Uses `GroupKFold` by subject ID for sampling-method classification and strict train-only augmentation with isolated held-out test samples for 22-subject identification.
* **Comprehensive Model Benchmarking:** Compares **11 classifiers** (Random Forest, Decision Tree, CatBoost, Gradient Boosting, KNN, SVM, Logistic Regression, LDA, Naive Bayes, Deep Learning Neural Network, and AdaBoost).
* **Explainable AI (XAI):** Generates Random Forest and CatBoost Top-10 feature importance rankings and LIME instance-level explanations.

---

## 🔍 PLOS ONE Reviewer Revisions

This codebase was updated to address peer-review comments for *PLOS ONE* (Manuscript ID: `PONE-D-25-67677R2`, DOI: [10.1371/journal.pone.0364743](https://www.google.com/search?q=https%3A%2F%2Fdoi.org%2F10.1371%2Fjournal.pone.0364743)):

1. **Baseline vs. Augmented Comparison (Reviewer #1, Comment 8):**
   * *Addition:* Added `create_raw_dataset()` and `print_augmentation_comparison()` functions.
   * *Result:* Evaluates models on raw, unaugmented data alongside signal-augmented training data to demonstrate the effect of physics-informed augmentation.
2. **Top-K Feature Importance (Reviewer #1, Comment 7):**
   * *Addition:* Updated `plot_feature_importance()` to accept a `top_k` parameter.
   * *Result:* Displays the **Top 10** most discriminative chromatographic features for clarity and interpretability.
3. **Robust AUC Calculation Verification (Reviewer #1, Comment 10):**
   * *Addition:* Enhanced `calculate_metrics_signal_augmented()` with safe One-vs-Rest (OvR) fallback handling.
   * *Result:* Ensures reproducible Macro-AUC computation (**98.93 ± 0.26%**) across folds even when rare class edge cases occur.

---

## 📂 Repository Structure

```text
├── Subject_Code.py             # Main 22-subject identification pipeline (11 classifiers + XAI)
├── Sample_Code.py              # Main 3-class sampling-method classification pipeline (GroupKFold)
├── analyze_voc_data.py         # Exploratory dataset analysis & summary visualizations
├── VOC Raw Data2/              # Raw GC/MS HP ChemStation .TXT peak-table files
│   ├── Subject01/
│   │   ├── A1.TXT              # Arm/Funnel sample
│   │   ├── G1.TXT              # Gauze swab sample
│   │   └── S1.TXT              # Suit fabric sample
│   └── ...                     # 22 analyzed subject folders (132 total samples)
├── subject_results/            # Auto-generated outputs (Excel tables & publication figures)
├── requirements.txt            # Python dependencies
└── README.md
```

---

## ⚙️ Prerequisites & Installation

* **Python:** 3.8 or higher
* **Core Libraries:** `numpy`, `pandas`, `scipy`, `scikit-learn`, `catboost`, `tensorflow` / `keras`, `lime`, `matplotlib`, `seaborn`, `openpyxl`

Clone the repository and install dependencies:

```bash
git clone https://github.com/aliqudah/human_oder_identification_subject_level.git
cd human_oder_identification_subject_level
pip install -r requirements.txt
```

---

## 📊 Data Preparation

The de-identified raw GC/MS peak-table `.TXT` files are organized under `VOC Raw Data2/` by subject folder (`Subject01` through `Subject25`, excluding the 3 pilot-only subjects `Subject02`, `Subject04`, and `Subject07` who did not complete the standardized main-study protocol). Each subject folder contains six `.TXT` files covering two sessions across all three sampling modalities (`A` = Arm/Funnel, `G` = Gauze, `S` = Suit).

---

## 🚀 Usage & Execution

Run each stage of the pipeline from the repository root:

```bash
# 1. Exploratory VOC dataset analysis (Figure 4)
python analyze_voc_data.py

# 2. Three-class sampling-method classification with subject-level 5-fold GroupKFold (Table 2, Figs 5, 12–14)
python Sample_Code.py

# 3. 22-subject identification across 11 classifiers with signal-level augmentation & XAI (Table 3, Figs 6–11, 15–16)
python Subject_Code.py
```

---

## 📈 Outputs & Visualizations

Executing the scripts populates `subject_results/` (and corresponding sample-analysis output folders) with:

* Quantitative cross-validation summary tables (`.xlsx`) reporting Accuracy, Macro Precision, Macro Recall, Macro F1-score, Macro AUC, and Macro AP.
* Confusion matrices, aggregated One-vs-Rest ROC and Precision-Recall (AP) curves, per-subject AUC distributions, training/validation accuracy and loss curves, radar comparisons, and Top-10 feature importance plots.

---

## 🧠 Methodology Summary

1. **Collection & GC/MS:** 132 headspace SPME-GC/MS samples from 22 adult subjects (Clarkson University IRB Approval No. 11-02; FWA00000471).
2. **Preprocessing:** Untargeted retention-time–sorted peak parsing, 1D Gaussian smoothing (for subject identification), and z-score normalization (`StandardScaler`).
3. **Validation:** Strict subject-level 5-fold `GroupKFold` for sampling-method discrimination; 5-fold stratified cross-validation with train-only class balancing and 5× physics-informed signal expansion for 22-subject identification.
4. **Explainability:** Feature importance (Random Forest / CatBoost) and LIME explanations highlighting top peak areas, heights, intensity skewness/kurtosis, and retention-time statistics.

---

## 📖 Citation

If you use this code or dataset in your research, please cite our *PLOS ONE* article:

**APA / PLOS Format:**

> Al-Issa, Y. M., Alqudah, A. M., Rossner, A., & Schuckers, S. (2026). Towards Building a Human Odor Identifier Using Machine Learning with Subject-Level Cross-Validation. *PLOS ONE*. https://doi.org/10.1371/journal.pone.0364743

**BibTeX:**

```bibtex
@article{alissa2026humanodor,
  title   = {Towards Building a Human Odor Identifier Using Machine Learning with Subject-Level Cross-Validation},
  author  = {Al-Issa, Yazan M. and Alqudah, Ali Mohammad and Rossner, Alan and Schuckers, Stephanie},
  journal = {PLOS ONE},
  year    = {2026},
  doi     = {10.1371/journal.pone.0364743},
  url     = {https://doi.org/10.1371/journal.pone.0364743}
}
```

---

## 💰 Funding & License

**Financial Disclosure:** Data collection for this study was supported by a Small Business Innovation Research (SBIR) grant from the United States Department of Homeland Security in cooperation with Li Creative Technologies (Florham Park, New Jersey) and Clarkson University. The funders had no role in study design, data analysis, decision to publish, or preparation of the manuscript. The authors received no funding for the data analysis, modeling, or preparation of this manuscript.

**License:** Released under the [Creative Commons Attribution 4.0 International License (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/).