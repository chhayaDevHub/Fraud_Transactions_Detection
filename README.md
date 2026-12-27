# Credit Card Fraud Detection Using Machine Learning

## 1. Introduction

This project focuses on detecting fraudulent credit card transactions using machine learning techniques.

The main purpose of the study is to compare different machine learning algorithms and methods for handling imbalanced datasets. Since fraudulent transactions represent only a very small percentage of all credit card transactions, detecting them accurately is a challenging task.

The experiments examine how different algorithms and imbalance-handling strategies affect fraud detection performance. Special attention is given to the detection of fraudulent transactions rather than relying only on overall classification accuracy.

## 2. Dataset Description

The experiments use the publicly available Credit Card Fraud Detection dataset from the ULB Machine Learning Group.

The original dataset contains:

- Total transactions: 284,807
- Fraudulent transactions: 492
- Legitimate transactions: 284,315
- Input features: 30

The dataset includes transaction time and amount, along with 28 anonymised features obtained through Principal Component Analysis (PCA).

Before the experiments, duplicate records are identified and removed to avoid using repeated observations in the evaluation.

After duplicate removal, the dataset contains:

- Total transactions: 283,726
- Fraudulent transactions: 473
- Legitimate transactions: 283,253
- Duplicate records removed: 1,081

The dataset should be placed in the following location:

`data/creditcard.csv`

The dataset is not included in this project folder. It must be downloaded separately from the original dataset source.

## 3. Machine Learning Algorithms

Five machine learning algorithms are compared in this study:

1. **Logistic Regression** – a linear classification algorithm used as a baseline modelling approach.
2. **Decision Tree** – a tree-based algorithm that makes predictions using a sequence of decision rules.
3. **Random Forest** – an ensemble method that combines multiple decision trees.
4. **Support Vector Machine (SVM)** – a linear SVM classifier used to separate fraudulent and legitimate transactions.
5. **XGBoost** – a gradient boosting algorithm that builds an ensemble of decision trees.

Using different algorithms makes it possible to compare their performance on the same fraud detection problem.

## 4. Methods for Handling Class Imbalance

The dataset is highly imbalanced because legitimate transactions greatly outnumber fraudulent transactions.

To examine how this affects model performance, five different strategies are tested:

1. **No treatment:** The original class distribution is retained. This is used as the baseline for comparison.
2. **Class weighting:** Higher importance is assigned to fraudulent transactions during model training.
3. **SMOTE:** Synthetic Minority Over-sampling Technique creates additional synthetic examples of the minority class.
4. **Undersampling:** The number of legitimate transactions is reduced to make the class distribution more balanced.
5. **SMOTE-Tomek:** This method combines synthetic oversampling with Tomek link cleaning.

Each of the five algorithms is tested with all five strategies. This gives a total of 25 experimental configurations.

## 5. Experimental Methodology

The experiment follows a structured process to make the comparison consistent and reduce the possibility of data leakage.

### Data preparation and splitting

First, duplicate records are identified and removed. The remaining dataset is divided into three separate parts:

- Model-training data
- Threshold-validation data
- Independent test data

The original development and test split uses stratified sampling. The development portion is then divided into model-training and threshold-validation data, also using stratified sampling.

This results in an overall allocation of approximately 64% for model training, 16% for threshold validation and 20% for testing.

### Model training and hyperparameter tuning

Five-fold Stratified Cross-Validation is used during model development.

GridSearchCV is applied to search for suitable hyperparameters. Average Precision, which represents the area under the Precision-Recall curve (PR-AUC), is used as the primary model-selection metric.

Feature scaling and resampling are included within the machine learning pipeline. This ensures that these operations are fitted only on the relevant training data within each cross-validation fold.

The test dataset remains separate from model training and hyperparameter selection.

### Decision threshold selection

The threshold-validation dataset is kept separate from the model-training and test datasets.

It is used to select decision thresholds for the cost analysis. The selected thresholds are then evaluated on the independent test dataset.

The test set is not used to select the threshold intended for deployment. Any threshold optimised directly on test data is treated only as a diagnostic comparison, not as a deployable result.

## 6. Evaluation Metrics

Since accuracy alone can be misleading for a highly imbalanced dataset, several evaluation metrics are used:

- **Precision:** Measures how many transactions predicted as fraudulent are actually fraudulent.
- **Recall:** Measures how many actual fraudulent transactions are correctly detected.
- **F1-score:** Combines precision and recall into a single measure.
- **Matthews Correlation Coefficient (MCC):** Measures the quality of binary classification while considering all four confusion matrix outcomes.
- **ROC-AUC:** Measures the model's ability to distinguish between the two classes across different thresholds.
- **PR-AUC:** Measures the relationship between precision and recall and is particularly useful for imbalanced classification problems.

PR-AUC is the primary metric used to compare and select models during cross-validation.

For the linear SVM, continuous decision scores are used because the classifier does not directly provide probability estimates. Its decision scores are therefore not interpreted as calibrated probabilities.

## 7. Additional Analyses

Along with model evaluation, several additional analyses are included to provide a more detailed understanding of the results.

### Confusion matrices

Confusion matrices are generated to examine correctly and incorrectly classified transactions, including false alarms and missed fraudulent transactions.

### Calibration analysis

Calibration curves are used to examine how closely predicted probabilities correspond to observed outcomes for models that provide probability estimates.

### Statistical comparison

McNemar tests are used to compare paired classification outcomes on the independent test set. Separate comparisons are performed for all transactions and fraudulent transactions, with Holm correction applied for multiple comparisons.

These tests compare classification correctness at the selected decision thresholds, rather than directly comparing PR-AUC values.

### Bootstrap confidence intervals

Stratified bootstrap sampling is used to calculate 95% confidence intervals for the evaluation metrics.

The analysis uses 1,000 bootstrap samples and keeps the existing test predictions and scores fixed. Therefore, these intervals describe uncertainty associated with the test sample, rather than variation caused by retraining the models with different random seeds.

### SHAP explainability

SHAP (SHapley Additive exPlanations) is used to understand how individual features contribute to model predictions.

The analysis includes:

- Global feature importance.
- A comparison of the most influential features.
- Local explanations for a correctly detected fraud case.
- A local explanation for a false alarm.
- A local explanation for a missed fraud case.

A SHAP reconciliation check is also performed to compare the reconstructed model outputs with the model's raw prediction outputs.

### Cost analysis

A scenario-based cost analysis is performed to examine how different decision thresholds affect the estimated costs of missed fraud and false alarms.

The analysis uses transaction amounts and hypothetical cost assumptions. These assumptions are illustrative and are not verified banking operating costs.

Consequently, the calculated results should be understood as simulated cost scenarios, not as actual financial losses or verified financial savings.

## 8. Software and Dependencies

The project was developed using Python 3.13.9.

The required Python packages are listed in `requirements.txt`:

- NumPy
- Pandas
- Matplotlib
- Scikit-learn
- Imbalanced-learn
- SHAP
- Statsmodels
- XGBoost

To install the required packages, open a terminal in the main project directory and run:

```bash
pip install -r requirements.txt
```

## 9. Project Structure

The main project directory is organised as follows:

```text
Fraud_Transactions_Detection/
│
├── data/
│   └── creditcard.csv
│
├── fraud_experiment.py
│
├── requirements.txt
│
├── README.md
│
└── results_final_verified/
    └── Generated experiment results
```

The `fraud_experiment.py` file contains the main experimental workflow, while `requirements.txt` lists the Python dependencies.

The `data` directory contains the dataset, and the results directory is created when the experiment is executed.

## 10. How to Run the Experiment

Before running the experiment, make sure that:

- Python is installed.
- The required packages are installed.
- The dataset is available at `data/creditcard.csv`.
- The terminal is opened in the main project directory.

### Run the complete experiment

To execute all experimental configurations using the full dataset, run:

```bash
python fraud_experiment.py --out results_final
```

The results will be saved in the `results_final` directory.

### Run a quick experiment

A smaller experiment can be executed to check whether the code is working correctly:

```bash
python fraud_experiment.py --quick --out results_quick
```

The quick option is intended for testing and code verification. Its results should not be used as the final research results.

### Specify a different dataset location

The dataset path can also be specified using the `--data` option:

```bash
python fraud_experiment.py --data data/creditcard.csv --out results_final
```

For additional command options, run:

```bash
python fraud_experiment.py --help
```

## 11. Generated Output Files

The experiment saves its results in the output directory specified when running the script.

The main generated files are described below.
Note: The files prediction_level_results.csv, train_test_indices.csv, and shap_reconciliation.csv are generated during the experiment but are excluded from this GitHub repository because of their large file sizes. They remain available locally and can be regenerated by running the experiment.

### Dataset and experiment information
- run_log.txt – records experiment progress, timestamps, settings and logged errors.

- `experiment_metadata.json` – records Python and package versions, random seed, algorithms, strategies and experiment settings.
- `duplicate_audit.csv` – records the original dataset size, duplicate counts and final dataset size.
- `sampling_audit.csv` – shows the class distribution before and after applying the sampling methods.
- `train_test_indices.csv` – records the observations assigned to model training, threshold validation and testing.

### Model performance and comparisons

- `table2_all_configurations.csv` – contains the performance results for all 25 experimental configurations, including bootstrap confidence intervals.
- `table4_mean_by_algorithm.csv` – summarises average performance by algorithm.
- `table5_best_per_algorithm.csv` – identifies the best configuration for each algorithm.
- `table6_prauc_algorithm_x_strategy.csv` – compares PR-AUC across algorithms and imbalance-handling strategies.
- `table7_mean_by_strategy.csv` – summarises average performance by strategy.
- `prediction_level_results.csv` – stores actual classes, predicted classes and prediction scores for individual test transactions.
- `grid_search_*.csv` – contains hyperparameter search results for individual configurations.

### Evaluation and statistical analysis

- `fig1_confusion_matrices.png` – displays the confusion matrices.
- `fig2_calibration.png` – displays calibration curves.
- `table8_mcnemar_all.csv` – contains McNemar test results for all transactions.
- `table9_mcnemar_fraud_only.csv` – contains McNemar test results for fraudulent transactions.

### SHAP explainability

- `shap_reconciliation.csv` – checks the agreement between SHAP contributions and model raw outputs.
- `table10_shap_top15.csv` – lists the 15 most important features according to mean absolute SHAP values.
- `fig3_shap_importance.png` – displays global SHAP feature importance.
- `fig4_waterfall_detected_fraud.png` – explains a correctly detected fraudulent transaction.
- `fig5_waterfall_false_alarm.png` – explains a legitimate transaction incorrectly flagged as fraud.
- `fig6_waterfall_missed_fraud.png` – explains a fraudulent transaction that was missed by the model.

The three individual waterfall plots are generated when suitable examples are available in the test predictions.

### Cost analysis

- `table12_cost_scenarios.csv` – contains the results of the simulated cost scenarios.
- `fig6_threshold_cost.png` – compares estimated costs at different decision thresholds.

Some output files are generated only when the corresponding analysis has suitable data or examples.

## 12. Reproducibility

Reproducibility is an important part of this project.

A fixed random seed is used in the experiments to support consistent results. The experiment also records the software versions and main configuration settings in `experiment_metadata.json`.

Additional files, including data-partition indices, hyperparameter search results, prediction-level outputs and experiment logs, provide information that can be used to inspect and reproduce the experimental procedure.

The same dataset, software environment and experimental settings should be used when attempting to reproduce the results.

## 13. Main Python Script

The complete experimental workflow is implemented in:

`fraud_experiment.py`

This script covers data preparation, model training, hyperparameter tuning, evaluation, statistical comparisons, SHAP explainability and cost analysis.