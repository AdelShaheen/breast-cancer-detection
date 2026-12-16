# Breast Cancer Detection Using Machine Learning

A comparative machine learning study using the Wisconsin Diagnostic Breast Cancer (WDBC) dataset, with an interactive Streamlit research dashboard powered by an optimized Support Vector Machine (SVM).

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikit-learn&logoColor=white)
![Models](https://img.shields.io/badge/Models-5-087F8C)
![Experiments](https://img.shields.io/badge/Experiments-20-087F8C)

> **Educational use only:** This project is an academic machine learning prototype, not a clinically validated diagnostic tool. Do not use it for medical decisions or enter identifiable patient information.

## Project Overview

The project investigates the classification of breast tumors as benign or malignant using numerical features derived from fine needle aspirate (FNA) images. It compares predictive performance, computational efficiency, model complexity, feature selection and class weighting across five model families.

## Dataset

The Wisconsin Diagnostic Breast Cancer dataset contains 569 observations and 30 numerical features derived from cell nuclei measurements.

| Property | Value |
|---|---:|
| Total observations | 569 |
| Benign | 357 |
| Malignant | 212 |
| Development samples | 455 |
| Held-out test samples | 114 |
| Input features | 30 |
| Cross-validation folds | 5 |

Features describe radius, texture, perimeter, area, smoothness, compactness, concavity, concave points, symmetry and fractal dimension, summarized using mean, standard error and worst measurements.

Source: [UCI Machine Learning Repository — Breast Cancer Wisconsin (Diagnostic)](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic).

## Experimental Methodology

Five model families were evaluated:

- Logistic Regression
- Support Vector Machine (SVM)
- Random Forest
- XGBoost
- Deep Neural Network (DNN)

Each model was evaluated under four experimental configurations, resulting in 20 experiments.

| ID | Configuration | Features |
|---|---|---:|
| E1 | Baseline | 30 |
| E2 | Hyperparameter optimization | 30 |
| E3 | Random Forest feature selection and separate optimization | 12 |
| E4 | Optimized full-feature configuration with class weighting | 30 |

Stratified five-fold cross-validation was performed on the development dataset. Scaling and feature selection were fitted within training folds where applicable. The DNN used an internal validation split for early stopping, followed by refitting on the corresponding training subset. Malignant-class F1-score was the primary performance metric. The held-out test set was reserved for final evaluation after deployment-model selection.

## Results

### Cross-validation and independent test performance

| Model | CV F1 | Test accuracy | Test F1 | Test sensitivity | Test specificity | Test ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression (E1) | 96.40% | 96.49% | 95.12% | 92.86% | 98.61% | 99.60% |
| **SVM (E2)** | **96.74%** | **97.37%** | **96.30%** | **92.86%** | **100.00%** | **99.27%** |
| Random Forest (E2) | 95.57% | 95.61% | 93.67% | 88.10% | 100.00% | 99.42% |
| XGBoost (E2) | 96.72% | 97.37% | 96.30% | 92.86% | 100.00% | 99.27% |
| DNN (E2) | 96.74% | 97.37% | 96.47% | 97.62% | 97.22% | 98.58% |

![Cross-validation and test F1 comparison](figures/cv_vs_test.png)

### Computational benchmarks

Measured in the same CPU environment using five training repetitions and 100 timed predictions of a fixed 114-sample batch, after warm-up. Training time excludes hyperparameter search and includes the DNN's early-stopping and refitting procedure.

| Model | Median training (s) | Batched inference (ms/sample) | Artifact size (KiB) |
|---|---:|---:|---:|
| Logistic Regression | 0.0160 | 0.01218 | 3.02 |
| SVM | 0.0252 | 0.01962 | 24.31 |
| Random Forest | 0.7079 | 0.13326 | 687.60 |
| XGBoost | 0.2988 | 0.02046 | 187.47 |
| DNN | 20.3208 | 0.06118 | 40.33 |

![Computational benchmarks](figures/standardized_benchmarks.png)

### Key findings

- Hyperparameter optimization improved observed CV F1-score in four of the five model families.
- Reducing the feature count from 30 to 12 lowered F1-score for all five models. Retaining the fitted Random Forest selector also increased saved artifact sizes.
- Class weighting had model-dependent effects on sensitivity.
- DNN achieved the highest numerical CV and test F1-scores, while Logistic Regression was the most computationally efficient.
- SVM provided the preferred balance of classification performance, stability and computational cost under the project's documented selection rule.

## Selected Deployment Model

The optimized SVM (E2) uses a radial basis function (RBF) kernel, C=10, gamma="scale", 30 input features, StandardScaler preprocessing and no class weighting.

SVM was selected before held-out evaluation using a practical CV F1 tie margin of 0.1 percentage points, followed by sensitivity, fold variability and computational considerations. The margin was introduced after reviewing CV results and is not a statistical equivalence test. DNN and SVM achieved almost identical mean CV F1-scores (96.7417% and 96.7410%, respectively), but SVM had lower fold variability and computational costs.

On the 114 held-out samples, SVM correctly classified 111 observations, with 72 true negatives, 39 true positives, zero false positives and three false negatives. These results do not establish clinical validity or guarantee future performance.

![Independent test confusion matrices](figures/final_confusion_matrices.png)

## Streamlit Application

The application includes:

- **Home:** Research overview and key evaluation metrics.
- **Tumor Classification:** All 30 numerical inputs, example samples, input validation, range warnings and SVM predictions.
- **Model Performance:** Seven dedicated tabs for test metrics, CV versus test F1, classification errors, computational benchmarks, confusion matrices, ROC curves and all experiments.
- **About:** Dataset, methodology and limitations.
- Custom light and dark themes.

The SVM decision score is an uncalibrated model output, **not a cancer probability**. The application uses the original fitted pipeline without retraining or fitting a new scaler.

## Run Locally

### 1. Clone the repository

~~~bash
git clone https://github.com/AdelShaheen/breast-cancer-detection.git
cd breast-cancer-detection
~~~

### 2. Create a virtual environment

Use a compatible Python version, preferably matching the major/minor version recorded in final_model/environment.json.

~~~bash
python -m venv .venv
~~~

Activate it in Windows PowerShell:

~~~powershell
.\.venv\Scripts\Activate.ps1
~~~

Or on macOS/Linux:

~~~bash
source .venv/bin/activate
~~~

### 3. Install dependencies

~~~bash
python -m pip install -r requirements.txt
~~~

### 4. Start the application

~~~bash
python -m streamlit run app.py
~~~

Open [http://localhost:8501](http://localhost:8501) in your browser. Load the benign and malignant examples to verify the prediction workflow.

## Cloud Deployment

The repository is structured for [Streamlit Community Cloud](https://share.streamlit.io/). Use the main branch, app.py as the entry point, and a supported Python version compatible with the pinned dependencies. No API keys are required.

## Research Notebooks and Reproducibility

The research notebooks are included in the [notebooks/](notebooks/) directory. It contains:

- Nine main notebooks covering exploratory data analysis, shared preprocessing and evaluation, the five model families, and final comparison of the 20 experiments.
- Supporting modules: config.py, preprocessing.py and evaluation.py.
- The train.csv and test.csv dataset splits used in the experiments.
- A [notebooks README](notebooks/README.md) with the notebook order and additional context.

The notebooks were developed in a Google Colab/Jupyter workflow and include saved outputs. Some cells use environment-specific file paths or Colab upload/download helpers, so adjustments may be needed when running them outside that workflow. The final comparison notebook expects the experiment deliverable ZIP files generated by the five model-family notebooks.

A supplementary hybrid investigation is available at [notebooks/supplementary/10_Hybrid_Ensemble_Final.ipynb](notebooks/supplementary/10_Hybrid_Ensemble_Final.ipynb). It is an exploratory extension, not one of the original 20 experiments. Its test-set analysis is post-hoc because the test set had already been examined; it is not independent confirmation. The hybrid model was not selected for deployment. The official selected and deployed model remains SVM E2.

The project report, presentation and demonstration video are provided separately and are not included in this repository.

## Repository Structure

~~~text
breast-cancer-detection/
├── .streamlit/
│   └── config.toml
├── figures/
│   └── Evaluation and comparison figures
├── final_model/
│   ├── final_model.joblib
│   ├── feature_metadata.json
│   ├── example_inputs.json
│   ├── environment.json
│   └── requirements.txt
├── notebooks/
│   ├── 01_EDA.ipynb
│   ├── 02_Shared_Preprocessing.ipynb
│   ├── 03_Shared_Evaluation.ipynb
│   ├── 04_Logistic_Regression.ipynb
│   ├── 05_SVM.ipynb
│   ├── 06_Random_Forest.ipynb
│   ├── 07_XGBoost.ipynb
│   ├── 08_DNN.ipynb
│   ├── 09_Model_Comparison.ipynb
│   ├── config.py
│   ├── preprocessing.py
│   ├── evaluation.py
│   ├── train.csv
│   ├── test.csv
│   ├── README.md
│   └── supplementary/
│       └── 10_Hybrid_Ensemble_Final.ipynb
├── app.py
├── prediction.py
├── final_model_comparison.csv
├── requirements.txt
└── .gitignore
~~~

The complete numerical comparison is available in [final_model_comparison.csv](final_model_comparison.csv). Only load trusted Joblib artifacts.

## Limitations

- The study uses a relatively small dataset and a single held-out split.
- External clinical validation and statistical superiority have not been established.
- The SVM decision score is not calibrated as a probability.
- Feature selection comparisons also reflect separately optimized hyperparameters.
- Observed training-data ranges are not medically validated input limits.
- Performance and execution times may vary across datasets and hardware.
- This project classifies diagnostic measurements as benign or malignant; it does not predict an individual's future breast cancer risk.

## Technologies

Python · NumPy · Pandas · scikit-learn · XGBoost · TensorFlow/Keras · Matplotlib · Seaborn · Joblib · Streamlit · Altair

TensorFlow and XGBoost were used during experimentation but are not required by the deployed SVM application.

## Acknowledgments

This project was developed as an academic machine learning study. The dataset is provided by the UCI Machine Learning Repository. See the [dataset page](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic) for its original attribution and citation information.
