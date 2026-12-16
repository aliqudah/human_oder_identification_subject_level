# Human Odor Identifier Using Machine Learning with Subject-Level Cross-Validation

[[https://img.shields.io/badge/DOI-10.1371%2Fjournal.pone.0364743-blue.svg]](https://doi.org/10.1371/journal.pone.0364743)
[[https://img.shields.io/badge/python-3.8+-blue.svg]](https://www.python.org/downloads/)
[[https://img.shields.io/badge/License-CC_BY_4.0-lightgrey.svg]](https://creativecommons.org/licenses/by/4.0/)
[[https://img.shields.io/badge/PLOS_ONE-Code_Sharing_Compliant-success]](https://journals.plos.org/plosone/s/materials-and-software-sharing)

This repository contains the complete, reproducible Python code, raw chromatographic dataset, and analysis pipeline for the published *PLOS ONE* article:

> **Al-Issa YM, Alqudah AM, Rossner A, Schuckers S (2026).** *Towards Building a Human Odor Identifier Using Machine Learning with Subject-Level Cross-Validation.* **PLOS ONE.** DOI: [10.1371/journal.pone.0364743](https://doi.org/10.1371/journal.pone.0364743)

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
11. [License](#-license)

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
This codebase was updated to address peer-review comments for *PLOS ONE* (Manuscript ID: `PONE-D-25-67677R2`, DOI: [10.1371/journal.pone.0364743](https://doi.org/10.1371/journal.pone.0364743)):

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
├── Subject_Code.py                              # Main 22-subject identification pipeline (11 classifiers + XAI)
├── Sample_Code.py                               # Main 3-class sampling-method classification pipeline (GroupKFold)
├── analyze_voc_data.py                          # Exploratory dataset analysis & summary visualizations
├── requirements.txt                             # Python dependencies
├── LICENSE                                      # CC BY 4.0 license
├── README.md                                    # Project documentation
├── VOC Raw Data2/                               # Raw GC/MS HP ChemStation .TXT peak-table files (132 files)
│   ├── Subject01/
│   │   ├── A1.TXT, A2.TXT                       # Arm/Funnel samples (Sessions 1 & 2)
│   │   ├── G1.TXT, G2.TXT                       # Gauze swab samples (Sessions 1 & 2)
│   │   └── S1.TXT, S2.TXT                       # Suit fabric samples (Sessions 1 & 2)
│   └── Subject03 ... Subject25/                 # 22 analyzed subjects (pilot-only 02, 04, 07 excluded)
├── Data_Figures/                                # Processed dataset matrices & exploratory figure
│   ├── voc_combined_dataset.csv
│   ├── voc_feature_matrix.csv
│   └── voc_data_analysis.png
├── sample_figures/                              # Sampling-method classification outputs
│   ├── voc_classification_metrics.xlsx
│   ├── feature_importance.csv
│   ├── Figure1_Confusion_Matrix.png
│   ├── Figure2_ROC_Curves.png
│   └── Figure3_Feature_Importance.png
└── subject_results/                             # 22-subject identification outputs & figures
    ├── subject_augmentation_results.xlsx
    ├── Table2_PerClass_Performance.csv
    ├── Figure1_Feature_Engineering_Summary.png
    ├── Figure2_CatBoost_Feature_Importance_Top10.png
    ├── Figure3_Classifier_Comparison.png
    ├── Figure4_Random Forest_Detailed_Metrics.png
    ├── Figure4_Decision Tree_Detailed_Metrics.png
    ├── Figure5_Random Forest_Confusion_Matrix.png
    ├── Figure5_Decision Tree_Confusion_Matrix.png
    ├── Figure6_Confusion_Matrix.png
    ├── Figure6_Random Forest_ROC.png
    ├── Figure6_Decision Tree_ROC.png
    ├── Figure7_Random Forest_PRC.png
    ├── Figure7_Radar_Chart.png
    ├── Figure8_Radar_Chart.png
    ├── Figure11_Feature_Importance.png
    ├── Figure12_Accuracy_Loss_Curves.png
    ├── Figure13_AUC_Performance.png
    └── Figure13_Random Forest_AUC_Metrics.png
