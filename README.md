# Towards Building a Human Odor Identifier Using Machine Learning with Subject-Level Cross-Validation

[[https://img.shields.io/badge/DOI-10.1371%2Fjournal.pone.0364743-blue]](https://doi.org/10.1371/journal.pone.0364743)
[[https://img.shields.io/badge/Journal-PLOS%20ONE-green]](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0364743)
[[https://img.shields.io/badge/License-CC%20BY%204.0-lightgrey.svg]](https://creativecommons.org/licenses/by/4.0/)

This repository accompanies the published *PLOS ONE* article:

> **Al-Issa YM, Alqudah AM, Rossner A, Schuckers S (2026).** Towards building a human odor identifier using machine learning with subject-level cross-validation. *PLoS One* 21(12): e0364743. https://doi.org/10.1371/journal.pone.0364743

**Code and Data Availability:** All Python code, analysis pipelines, and de-identified raw chromatographic datasets used in this study are available upon reasonable request from the corresponding author (**Ali Mohammad Alqudah**, [ali_qudah@hotmail.com](mailto:ali_qudah@hotmail.com)).

## Table of Contents

1. [Publication Details](#publication-details)
2. [Scientific Overview](#scientific-overview)
3. [Key Published Findings](#key-published-findings)
4. [Methodology Summary](#methodology-summary)
5. [Code and Data Availability](#code-and-data-availability)
6. [Authors and Affiliations](#authors-and-affiliations)
7. [Citation](#citation)
8. [License and Disclosures](#license-and-disclosures)

## Publication Details

- **Title:** Towards building a human odor identifier using machine learning with subject-level cross-validation
- **Journal:** *PLOS ONE*, Volume 21, Issue 12, Article e0364743
- **Published:** December 31, 2026 (Received: January 13, 2026; Accepted: December 7, 2026)
- **DOI:** [10.1371/journal.pone.0364743](https://doi.org/10.1371/journal.pone.0364743)
- **Article Link:** [PLOS ONE Full Text](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0364743)

## Scientific Overview

Human body odor consists of Volatile Organic Compounds (VOCs) that produce individual-specific chemical profiles with potential use in biometric identification. This study evaluates a VOC-based electronic nose analysis pipeline on a cohort of **22 adult human subjects**, comprising **132 skin emanation samples** (5,113 chromatographic peaks) analyzed via HP 5890 GC / HP 5971 MS using 50/30 µm DVB/CAR/PDMS SPME fibers.

Samples were collected across two sessions per subject using three sampling modalities:

1. **Funnel Apparatus / Arm (FA / A):** 44 samples
2. **Gauze Swab (G):** 44 samples
3. **Suit Fabric (S):** 44 samples

## Key Published Findings

### Task 1: Sampling-Method Classification (3 Classes, Unaugmented)

A feed-forward neural network (`128 -> 64 -> 3`) trained on the 132 unaugmented samples and evaluated with subject-level 5-fold `GroupKFold` cross-validation (preventing subject data leakage) achieved:

- **Overall Accuracy:** 76.7 ± 7.5%
- **Macro-Averaged Metrics:** Precision 76.7 ± 7.4%, Recall 76.7 ± 7.5%, Specificity 88.3 ± 3.7%, F1-score 74.9 ± 9.0%, and AUC 88.3 ± 5.5%
- **Per-Class Performance:**
  - **Gauze Swab (G):** 96.0 ± 8.0% recall, 83.8 ± 10.9% precision, 89.5 ± 8.4% specificity, 88.8 ± 7.6% F1-score, 96.4 ± 2.6% AUC
  - **Arm / Funnel Apparatus (A):** 83.5 ± 9.4% recall, 74.5 ± 8.6% precision, 84.5 ± 8.3% specificity, 78.0 ± 4.6% F1-score, 91.0 ± 5.8% AUC
  - **Suit (S):** 50.5 ± 19.5% recall, 71.8 ± 8.6% precision, 91.0 ± 2.4% specificity, 57.9 ± 18.9% F1-score, 77.6 ± 9.6% AUC

### Task 2: 22-Subject Identification

Evaluated across 11 classifiers using 5-fold stratified cross-validation with physics-informed signal-level augmentation applied strictly to training splits (with isolated, unaugmented held-out test samples), **Random Forest** achieved the highest performance:

- **Accuracy:** 84.36 ± 1.94%
- **Macro Precision:** 86.32 ± 1.31%
- **Macro Recall:** 84.36 ± 1.94%
- **Macro F1-Score:** 84.18 ± 1.98%
- **Macro AUC:** 98.93 ± 0.26%

## Methodology Summary

1. **Sample Collection and GC/MS Analysis:** 132 headspace SPME-GC/MS skin emanation samples collected from 22 adult subjects under Clarkson University IRB Approval No. 11-02 (FWA00000471).
2. **Preprocessing and Feature Extraction:** Untargeted retention-time-sorted parsing of HP ChemStation `.TXT` chromatogram peak tables, 1D Gaussian smoothing for subject identification, compact chromatographic feature extraction, and z-score standardization (`StandardScaler`).
3. **Physics-Informed Signal Augmentation (Training Splits Only):** Simulation of realistic chromatographic variations during training, including baseline Gaussian white noise ($\sigma = 0.02 \cdot \text{std}$), low-frequency sinusoidal drift, retention-time shifting ($\pm 3\%$), intensity scaling ($0.85\text{–}1.15$), 1D Gaussian peak broadening, and simulated column aging.
4. **Validation Protocol:** Subject-level 5-fold `GroupKFold` cross-validation for sampling-method classification, and 5-fold stratified cross-validation with train-only augmentation and isolated unaugmented test sets for 22-subject identification.
5. **Explainable AI (XAI):** Random Forest feature importance analysis (Top 10 features, identifying aggregate statistics such as total area, maximum height, and retention-time characteristics) paired with LIME for instance-level explanations.

## Code and Data Availability

All source code (Python scripts for GC/MS parsing, signal-level augmentation, feature extraction, model training, evaluation, XAI, and figure generation) and the de-identified raw GC/MS dataset are **available upon request from the corresponding author**.

To request access to the code or dataset for academic or research purposes, please contact:

- **Ali Mohammad Alqudah** (Corresponding Author)
- **Email:** [ali_qudah@hotmail.com](mailto:ali_qudah@hotmail.com)

When requesting access, please include your name, institutional affiliation, and a brief description of your intended research use.

## Authors and Affiliations

- **Yazan M. Al-Issa** — Computer Engineering Department, Yarmouk University, Irbid, Jordan
- **Ali Mohammad Alqudah** *(Corresponding Author)* — Independent Researcher, Winnipeg, Canada
- **Alan Rossner** — Institute for a Sustainable Environment, Clarkson University, Potsdam, New York, United States of America
- **Stephanie Schuckers** — Department of Computer Science, University of North Carolina at Charlotte, Charlotte, North Carolina, United States of America

## Citation

If you reference this work, please cite the published *PLOS ONE* article:

**PLOS / APA Format:**

> Al-Issa YM, Alqudah AM, Rossner A, Schuckers S (2026) Towards building a human odor identifier using machine learning with subject-level cross-validation. *PLoS One* 21(12): e0364743. https://doi.org/10.1371/journal.pone.0364743

**BibTeX:**

```bibtex
@article{alissa2026humanodor,
  title   = {Towards building a human odor identifier using machine learning with subject-level cross-validation},
  author  = {Al-Issa, Yazan M. and Alqudah, Ali Mohammad and Rossner, Alan and Schuckers, Stephanie},
  journal = {PLOS ONE},
  volume  = {21},
  number  = {12},
  pages   = {e0364743},
  year    = {2026},
  month   = {12},
  doi     = {10.1371/journal.pone.0364743},
  url     = {[https://doi.org/10.1371/journal.pone.0364743](https://doi.org/10.1371/journal.pone.0364743)}
}
