# FRAUD DETECTION USING MACHINE LEARNING
# Five algorithms and four imbalance-handling strategies are compared on a credit-card dataset.

# STEP 1: IMPORT LIBRARIES
import argparse
import itertools
import json
import logging
import time
import warnings
from pathlib import Path
import platform

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap

from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV, cross_val_predict
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    precision_score, recall_score, f1_score, matthews_corrcoef,
    roc_auc_score, average_precision_score, confusion_matrix
)
from sklearn.calibration import calibration_curve

from imblearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
from imblearn.under_sampling import TomekLinks
from imblearn.combine import SMOTETomek

from xgboost import XGBClassifier
# XGBoost classifier with fold-specific class weighting
class FoldWeightedXGBClassifier(XGBClassifier):

    def fit(self, X, y, **kwargs):

        normal_count = int((np.asarray(y) == 0).sum())
        fraud_count = int((np.asarray(y) == 1).sum())

        self.set_params(
            scale_pos_weight=normal_count / fraud_count
        )

        return super().fit(X, y, **kwargs)

from statsmodels.stats.contingency_tables import mcnemar
from statsmodels.stats.multitest import multipletests

warnings.filterwarnings("ignore")

# STEP 2: GENERAL SETTINGS
SEED = 42

# Record Python and package versions
def save_experiment_metadata(output_folder):
    import sklearn
    import imblearn
    import xgboost
    import shap

    metadata = {
    "Python": platform.python_version(),
    "NumPy": np.__version__,
    "Pandas": pd.__version__,
    "Scikit-learn": sklearn.__version__,
    "Imbalanced-learn": imblearn.__version__,
    "XGBoost": xgboost.__version__,
    "SHAP": shap.__version__,

    "Random_Seed": SEED,
    "Test_Size": 0.20,
    "Cross_Validation_Folds": 5,
    "Primary_Metric": "Average Precision (PR-AUC)",
    "Duplicate_Removal": DROP_DUPLICATES,
    "Algorithms": ALGORITHMS,
    "Strategies": STRATEGIES
}
    with open(output_folder / "experiment_metadata.json", "w") as file:
        json.dump(metadata, file, indent=4)

    print("Experiment metadata saved.")

# Remove duplicate transactions before splitting the dataset.
DROP_DUPLICATES = True

# STEP 3: DEFINE THE ALGORITHMS
ALGORITHMS = ["Logistic Regression", "Decision Tree", "Random Forest", "SVM (linear)", "XGBoost"]

# STEP 4: DEFINE THE IMBALANCE STRATEGIES
STRATEGIES = [
    "No treatment",
    "Class weight",
    "SMOTE",
    "Undersampling",
    "SMOTE-Tomek"
]

# STEP 5: LOAD AND PREPARE DATA
def load_data(file_path, output_folder, quick=False):
    # Read the original dataset
    data = pd.read_csv(file_path)

    # Record dataset statistics before duplicate handling
    original_rows = len(data)
    original_fraud = int(data["Class"].sum())
    duplicate_rows = int(data.duplicated().sum())
    duplicate_fraud = int(data[data["Class"] == 1].duplicated().sum())

    # Remove duplicates only if requested
    if DROP_DUPLICATES:
        data = data.drop_duplicates().reset_index(drop=True)

    # Record dataset statistics after duplicate handling
    final_rows = len(data)
    final_fraud = int(data["Class"].sum())

    # Save the duplicate audit
    duplicate_audit = pd.DataFrame([{
        "Original_Rows": original_rows,
        "Original_Fraud": original_fraud,
        "Total_Duplicates": duplicate_rows,
        "Duplicate_Fraud": duplicate_fraud,
        "Final_Rows": final_rows,
        "Final_Fraud": final_fraud,
        "Duplicates_Removed": DROP_DUPLICATES
    }])

    duplicate_audit.to_csv(
        output_folder / "duplicate_audit.csv",
        index=False
    )

    print("\nDuplicate audit:")
    print(duplicate_audit.to_string(index=False))
    # Quick mode is only for testing the code
    if quick:
        fraud_data = data[data["Class"] == 1]
        normal_data = data[data["Class"] == 0].sample(20000, random_state=SEED)
        data = pd.concat([fraud_data, normal_data])
        data = data.sample(frac=1, random_state=SEED).reset_index(drop=True)

    # Keep original Amount values for the cost analysis
    original_amount = data["Amount"].copy()

    # Reduce the skewness of transaction amounts
    data["Amount"] = np.log1p(data["Amount"])

    # Create an additional hour feature
    data["Hour"] = (data["Time"] // 3600) % 24

    # Separate features and target
    X = data.drop(columns=["Class"])
    y = data["Class"].astype(int)

    return X, y, original_amount

# STEP 6: SPLIT THE DATASET
def split_data(X, y, original_amount,output_folder):

    indexes = np.arange(len(y))

    development_indexes, test_indexes = train_test_split(
        indexes,
        test_size=0.20,
        stratify=y,
        random_state=SEED
    )

    return (
        X.iloc[development_indexes],
        X.iloc[test_indexes],
        y.iloc[development_indexes],
        y.iloc[test_indexes],
        original_amount.iloc[development_indexes].to_numpy(),
        original_amount.iloc[test_indexes].to_numpy()
    )

# STEP 7: CREATE THE MACHINE-LEARNING MODELS
def create_model(algorithm, strategy):

    # Use balanced class weights when this strategy is selected
    class_weight = "balanced" if strategy == "Class weight" else None

    if algorithm == "Logistic Regression":
        return LogisticRegression(
            class_weight=class_weight, max_iter=2000,
            solver="liblinear", random_state=SEED
        )

    if algorithm == "Decision Tree":
        return DecisionTreeClassifier(class_weight=class_weight, random_state=SEED)

    if algorithm == "Random Forest":
        return RandomForestClassifier(class_weight=class_weight, n_jobs=1, random_state=SEED)

    if algorithm == "SVM (linear)":
        return LinearSVC(class_weight=class_weight, dual=False, max_iter=5000, random_state=SEED)

    if algorithm == "XGBoost":

        # Use fold-specific class weighting only for the Class weight strategy
        if strategy == "Class weight":
            return FoldWeightedXGBClassifier(
                eval_metric="aucpr",
                tree_method="hist",
                n_jobs=1,
                random_state=SEED
            )

        return XGBClassifier(
            scale_pos_weight=1.0,
            eval_metric="aucpr",
            tree_method="hist",
            n_jobs=1,
            random_state=SEED
        )
    raise ValueError("Unknown algorithm: " + algorithm)


# STEP 7B: AUDIT THE SAMPLING METHODS
def audit_sampling_methods(X_train, y_train, output_folder):

    sampling_results = []

    # Record original training class counts
    original_normal = int((y_train == 0).sum())
    original_fraud = int((y_train == 1).sum())

    sampling_results.append({
        "Strategy": "Original training data",
        "Normal_Before": original_normal,
        "Fraud_Before": original_fraud,
        "Normal_After": original_normal,
        "Fraud_After": original_fraud,
        "Observations_Removed_By_Tomek": 0
    })
    # Scale training data before sampling, as in the actual pipeline
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_train)

    # Check each sampling strategy
    for strategy in ["SMOTE", "Undersampling", "SMOTE-Tomek"]:

        if strategy == "SMOTE":
            sampler = SMOTE(sampling_strategy=1.0, random_state=SEED)
        elif strategy == "Undersampling":
            sampler = RandomUnderSampler(
                sampling_strategy=1.0, random_state=SEED
            )
        else:
            sampler = SMOTETomek(
                sampling_strategy=1.0, random_state=SEED
            )

        X_resampled, y_resampled = sampler.fit_resample(X_scaled, y_train)

        normal_after = int((y_resampled == 0).sum())
        fraud_after = int((y_resampled == 1).sum())

        # Count observations removed by Tomek cleaning
        tomek_removed = 0

        if strategy == "SMOTE-Tomek":
            smote = SMOTE(sampling_strategy=1.0, random_state=SEED)
            X_smote, y_smote = smote.fit_resample(X_scaled, y_train)

            tomek_removed = len(y_smote) - len(y_resampled)

        sampling_results.append({
            "Strategy": strategy,
            "Normal_Before": original_normal,
            "Fraud_Before": original_fraud,
            "Normal_After": normal_after,
            "Fraud_After": fraud_after,
            "Observations_Removed_By_Tomek": tomek_removed
        })

    sampling_table = pd.DataFrame(sampling_results)

    sampling_table.to_csv(
        output_folder / "sampling_audit.csv",
        index=False
    )

    print("\nSampling audit:")
    print(sampling_table.to_string(index=False))



# STEP 8: CREATE THE SAMPLING METHODS
def create_sampler(strategy):

    if strategy == "SMOTE":
        return SMOTE(sampling_strategy=1.0, random_state=SEED)

    if strategy == "Undersampling":
        return RandomUnderSampler(sampling_strategy=1.0, random_state=SEED)

    if strategy == "SMOTE-Tomek":
        return SMOTETomek(sampling_strategy=1.0, random_state=SEED)

    # No treatment and Class weight do not resample the data
    return None



# STEP 9: DEFINE HYPERPARAMETER SETTINGS
PARAMETER_GRIDS = {
    "Logistic Regression": {"C": [0.01, 0.1, 1, 10, 100], "penalty": ["l1", "l2"]},
    "Decision Tree": {
        "max_depth": [3, 5, 8, 12],
        "min_samples_leaf": [1, 5, 20],
        "criterion": ["gini", "entropy"]
    },
    "Random Forest": {
        "n_estimators": [100, 200, 300],
        "max_depth": [8, 12, None],
        "min_samples_leaf": [1, 5]
    },
    "SVM (linear)": {"C": [0.1, 1, 10]},
    "XGBoost": {
        "n_estimators": [100, 200, 300],
        "learning_rate": [0.05, 0.1, 0.2],
        "max_depth": [3, 5, 7],
        "subsample": [0.8, 1.0]
    }
}


# Smaller settings for a quick test only
QUICK_GRIDS = {
    "Logistic Regression": {"C": [0.1, 1]},
    "Decision Tree": {"max_depth": [3, 8]},
    "Random Forest": {"n_estimators": [50], "max_depth": [8]},
    "SVM (linear)": {"C": [1]},
    "XGBoost": {"n_estimators": [50], "max_depth": [3]}
}


# STEP 10: GET MODEL PREDICTION SCORES
def get_scores(model, X):

    # Models with predict_proba return probabilities
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]

    # Linear SVM returns decision scores instead
    return model.decision_function(X)
# STEP 10B: BOOTSTRAP CONFIDENCE INTERVALS

def bootstrap_metric_confidence_intervals(
    y_true, scores, predictions, n_bootstrap=1000
):

    rng = np.random.default_rng(SEED)

    y_true = np.asarray(y_true)
    scores = np.asarray(scores)
    predictions = np.asarray(predictions)

    # Separate fraud and normal transaction indices
    fraud_indices = np.where(y_true == 1)[0]
    normal_indices = np.where(y_true == 0)[0]

    bootstrap_metrics = {
        "Precision": [],
        "Recall": [],
        "F1": [],
        "MCC": [],
        "ROC-AUC": [],
        "PR-AUC": []
    }

    for _ in range(n_bootstrap):

        # Sample each class separately to preserve class balance
        sampled_fraud = rng.choice(
            fraud_indices, size=len(fraud_indices), replace=True
        )

        sampled_normal = rng.choice(
            normal_indices, size=len(normal_indices), replace=True
        )

        sampled_indices = np.concatenate([
            sampled_fraud, sampled_normal
        ])

        y_sample = y_true[sampled_indices]
        scores_sample = scores[sampled_indices]
        predictions_sample = predictions[sampled_indices]

        bootstrap_metrics["Precision"].append(
            precision_score(y_sample, predictions_sample, zero_division=0)
        )

        bootstrap_metrics["Recall"].append(
            recall_score(y_sample, predictions_sample, zero_division=0)
        )

        bootstrap_metrics["F1"].append(
            f1_score(y_sample, predictions_sample, zero_division=0)
        )

        bootstrap_metrics["MCC"].append(
            matthews_corrcoef(y_sample, predictions_sample)
        )

        bootstrap_metrics["ROC-AUC"].append(
            roc_auc_score(y_sample, scores_sample)
        )

        bootstrap_metrics["PR-AUC"].append(
            average_precision_score(y_sample, scores_sample)
        )

    # Calculate percentile-based 95% confidence intervals
    confidence_intervals = {}

    for metric, values in bootstrap_metrics.items():

        lower = np.percentile(values, 2.5)
        upper = np.percentile(values, 97.5)

        confidence_intervals[f"{metric} 95% CI Lower"] = lower
        confidence_intervals[f"{metric} 95% CI Upper"] = upper

    return confidence_intervals


# STEP 11: TRAIN AND TEST ALL 25 CONFIGURATIONS

def run_experiments(X_train, y_train, X_test, y_test, quick, output_folder):

    # Use stratified 5-fold cross-validation
    cross_validation = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    # Select full or smaller parameter settings
    parameter_grids = QUICK_GRIDS if quick else PARAMETER_GRIDS

    # Store results and trained models
    results = []
    trained_models = {}
    test_scores = {}
    test_predictions = {}

    # Try every algorithm with every strategy
    for algorithm, strategy in itertools.product(ALGORITHMS, STRATEGIES):

        start_time = time.time()

        print("\nTraining:", algorithm, "with", strategy)

        # Start the pipeline with feature scaling
        pipeline_steps = [("scaler", StandardScaler())]

        # Add the selected sampling method
        sampler = create_sampler(strategy)

        if sampler is not None:
            pipeline_steps.append(("sampler", sampler))

        # Add the selected machine-learning model
        model = create_model(algorithm, strategy)
        pipeline_steps.append(("clf", model))

        # Create the complete pipeline
        pipeline = Pipeline(pipeline_steps)

        # Add clf__ before each model parameter
        parameter_grid = {
            "clf__" + name: values
            for name, values in parameter_grids[algorithm].items()
        }

        # Find the best model settings
        search = GridSearchCV(
            estimator=pipeline,
            param_grid=parameter_grid,
            scoring="average_precision",
            cv=cross_validation,
            n_jobs=1 ,
            refit=True,
            verbose=2
        )

        # Train and tune the model
        search.fit(X_train, y_train)

        # Select the best model
        best_model = search.best_estimator_
        # Save all hyperparameter tuning results
        cv_results_table = pd.DataFrame(search.cv_results_)
        cv_results_table["Algorithm"] = algorithm
        cv_results_table["Strategy"] = strategy

        cv_results_table.to_csv(
            output_folder / f"grid_search_{algorithm.replace(' ', '_')}_{strategy.replace(' ', '_')}.csv",
            index=False
        )

        # Calculate scores on the test dataset
        scores = get_scores(best_model, X_test)

        # Set the classification threshold
        threshold = 0.5 if hasattr(best_model, "predict_proba") else 0.0

        # Convert scores into fraud or normal predictions
        predictions = (scores >= threshold).astype(int)

        # Calculate confusion matrix values
        tn, fp, fn, tp = confusion_matrix(y_test, predictions).ravel()

        # Calculate evaluation metrics
        precision = precision_score(y_test, predictions, zero_division=0)
        recall = recall_score(y_test, predictions)
        f1 = f1_score(y_test, predictions)
        mcc = matthews_corrcoef(y_test, predictions)
        roc_auc = roc_auc_score(y_test, scores)
        pr_auc = average_precision_score(y_test, scores)
        # Calculate 95% bootstrap confidence intervals
        confidence_intervals = bootstrap_metric_confidence_intervals(
        y_test, scores, predictions
        )

        # Calculate false-positive rate
        false_positive_rate = (fp / (fp + tn)) * 100

        # Calculate false alarms per 100,000 transactions
        false_alarms = (fp / (fp + tn)) * 100000

        # Save the results of this configuration
        results.append({
            "Algorithm": algorithm,
            "Strategy": strategy,

            "Precision": precision,
            "Recall": recall,
            "F1": f1,
            "MCC": mcc,
            "ROC-AUC": roc_auc,
            "PR-AUC": pr_auc,

            "TP": tp,
            "FN": fn,
            "FP": fp,
            "TN": tn,

            "FPR (%)": false_positive_rate,
            "False alarms per 100k": false_alarms,

            "CV PR-AUC": search.best_score_,
            **confidence_intervals,
            "Best params": json.dumps(search.best_params_, default=str),
            "Seconds": time.time() - start_time
        })

        # Keep the trained model and predictions
        model_key = (algorithm, strategy)
        trained_models[model_key] = best_model
        test_scores[model_key] = scores
        test_predictions[model_key] = predictions

        print(
            "PR-AUC:", round(pr_auc, 3),
            "| F1:", round(f1, 3),
            "| FP:", fp,
            "| FN:", fn
        )

    # Save prediction-level results for all configurations
    prediction_records = []

    for algorithm, strategy in itertools.product(ALGORITHMS, STRATEGIES):
        model_key = (algorithm, strategy)

        for i in range(len(y_test)):
            prediction_records.append({
                "Test_Row_Index": int(y_test.index[i]),
                "Actual_Class": int(y_test.iloc[i]),
                "Predicted_Class": int(test_predictions[model_key][i]),
                "Prediction_Score": float(test_scores[model_key][i]),
                "Algorithm": algorithm,
                "Strategy": strategy
            })

    prediction_table = pd.DataFrame(prediction_records)

    prediction_table.to_csv(
        output_folder / "prediction_level_results.csv",
        index=False
    )


    # Convert the results into a table
    results_table = pd.DataFrame(results)

    # Save all 25 configurations
    results_table.to_csv(output_folder / "table2_all_configurations.csv", index=False)

    return results_table, trained_models, test_scores, test_predictions

# STEP 12: CREATE SUMMARY TABLES

def create_summary_tables(results, output_folder):

    # Metrics used for comparison
    metrics = ["Precision", "Recall", "F1", "MCC", "ROC-AUC", "PR-AUC", "FP", "FN"]

    # Average performance of each algorithm
    algorithm_summary = results.groupby("Algorithm")[metrics].mean().loc[ALGORITHMS]

    # Average performance of each strategy
    strategy_summary = results.groupby("Strategy")[metrics].mean().loc[STRATEGIES]

    # Find the best configuration for every algorithm
    best_models = results.loc[results.groupby("Algorithm")["CV PR-AUC"].idxmax()]

    # Compare PR-AUC across all algorithms and strategies
    comparison_table = results.pivot(
        index="Algorithm", columns="Strategy", values="PR-AUC"
    ).loc[ALGORITHMS, STRATEGIES]

    # Save all summary tables
    algorithm_summary.to_csv(output_folder / "table4_mean_by_algorithm.csv")
    best_models.to_csv(output_folder / "table5_best_per_algorithm.csv", index=False)
    comparison_table.to_csv(output_folder / "table6_prauc_algorithm_x_strategy.csv")
    strategy_summary.to_csv(output_folder / "table7_mean_by_strategy.csv")

    print("\nAverage performance by algorithm:")
    print(algorithm_summary.round(3))

    print("\nPR-AUC comparison:")
    print(comparison_table.round(3))

# STEP 13: CREATE CONFUSION MATRIX CHARTS
def create_confusion_charts(results, output_folder):

    # Create 5 rows and 5 columns of charts
    figure, axes = plt.subplots(5, 5, figsize=(15, 15))

    for row, algorithm in enumerate(ALGORITHMS):

        for column, strategy in enumerate(STRATEGIES):

            # Find the result for this model configuration
            result = results[
                (results["Algorithm"] == algorithm) &
                (results["Strategy"] == strategy)
            ].iloc[0]

            # Create the confusion matrix
            matrix = np.array([
                [result["TN"], result["FP"]],
                [result["FN"], result["TP"]]
            ])

            chart = axes[row, column]

            chart.imshow(np.log1p(matrix), cmap="Blues")

            # Show the actual values inside the chart
            for (i, j), value in np.ndenumerate(matrix):
                chart.text(j, i, f"{value:,}", ha="center", va="center")

            chart.set_xticks([0, 1], ["Legit", "Fraud"])
            chart.set_yticks([0, 1], ["Legit", "Fraud"])

            if row == 0:
                chart.set_title(strategy)

            if column == 0:
                chart.set_ylabel(algorithm + "\nTrue")

            chart.set_xlabel("Predicted")

    figure.suptitle("Confusion Matrices of the Twenty-five Configurations")
    figure.tight_layout()
    figure.savefig(output_folder / "fig1_confusion_matrices.png", dpi=200)
    plt.close(figure)



# STEP 14: CALIBRATION ANALYSIS
def create_calibration_charts(results, trained_models, test_scores, y_test, output_folder):

    # Create two charts
    figure, (chart1, chart2) = plt.subplots(1, 2, figsize=(12, 5))

    # Find the best configuration for each algorithm
    best_models = results.loc[results.groupby("Algorithm")["CV PR-AUC"].idxmax()]

    # Chart 1: Best configuration of each algorithm
    for _, result in best_models.iterrows():

        key = (result["Algorithm"], result["Strategy"])
        model = trained_models[key]

        # Linear SVM does not provide probability predictions
        if not hasattr(model, "predict_proba"):
            continue

        observed, predicted = calibration_curve(
            y_test, test_scores[key], n_bins=10, strategy="quantile"
        )

        chart1.plot(predicted, observed, marker="o", label=result["Algorithm"])

    # Chart 2: XGBoost with all five  strategies
    for strategy in STRATEGIES:

        key = ("XGBoost", strategy)

        observed, predicted = calibration_curve(
            y_test, test_scores[key], n_bins=10, strategy="quantile"
        )

        chart2.plot(predicted, observed, marker="o", label=strategy)

    # Format both charts
    for chart, title in [
        (chart1, "Best Model per Algorithm"),
        (chart2, "XGBoost under all five Strategies")
    ]:
        chart.plot([0, 1], [0, 1], "k--")
        chart.set_xlabel("Predicted Probability")
        chart.set_ylabel("Observed Fraud Rate")
        chart.set_xlim(0, 1)
        chart.set_ylim(0, 1)
        chart.set_title(title)
        chart.legend(fontsize=8)

    figure.tight_layout()
    figure.savefig(output_folder / "fig2_calibration.png", dpi=200)
    plt.close(figure)



# STEP 15: McNEMAR STATISTICAL TESTS
def run_mcnemar_tests(results, test_predictions, y_test, output_folder):

    # Find the best configuration for each algorithm
    best_models = results.loc[results.groupby("Algorithm")["CV PR-AUC"].idxmax()]

    # Remember which strategy was best for each algorithm
    best_configurations = {
        row["Algorithm"]: (row["Algorithm"], row["Strategy"])
        for _, row in best_models.iterrows()
    }

    actual = y_test.to_numpy()

    # Identify fraud transactions
    fraud_rows = actual == 1

    # Compare the algorithms
    def compare_models(selected_rows):

        comparisons = []

        for model_a, model_b in itertools.combinations(ALGORITHMS, 2):

            # Get predictions from both algorithms
            prediction_a = test_predictions[best_configurations[model_a]][selected_rows]
            prediction_b = test_predictions[best_configurations[model_b]][selected_rows]

            # Get actual labels for the selected transactions
            actual_labels = actual[selected_rows]

            # Check whether each prediction was correct
            correct_a = prediction_a == actual_labels
            correct_b = prediction_b == actual_labels

            # Count cases where only one model was correct
            only_a_correct = int((correct_a & ~correct_b).sum())
            only_b_correct = int((~correct_a & correct_b).sum())
            both_correct = int((correct_a & correct_b).sum())
            both_wrong = int((~correct_a & ~correct_b).sum())

            # Create the McNemar table
            test_table = [
                [both_correct, only_a_correct],
                [only_b_correct, both_wrong]
            ]

            # Perform the exact McNemar test
            test_result = mcnemar(test_table, exact=True)

            comparisons.append({
                "Model A": model_a,
                "Model B": model_b,
                "Only A correct": only_a_correct,
                "Only B correct": only_b_correct,
                "p (exact)": test_result.pvalue
            })

        return pd.DataFrame(comparisons)

    # Compare all test transactions
    all_transactions = compare_models(np.ones(len(actual), dtype=bool))

    # Correct p-values for multiple comparisons
    all_transactions["p (Holm)"] = multipletests(
        all_transactions["p (exact)"], method="holm"
    )[1]

    # Compare fraud transactions only
    fraud_transactions = compare_models(fraud_rows)
    # Correct fraud-only p-values for multiple comparisons
    fraud_transactions["p (Holm)"] = multipletests(
        fraud_transactions["p (exact)"], method="holm"
    )[1]

    # Save both statistical test tables
    all_transactions.to_csv(output_folder / "table8_mcnemar_all.csv", index=False)
    fraud_transactions.to_csv(output_folder / "table9_mcnemar_fraud_only.csv", index=False)

    print("\nMcNemar test results:")
    print(all_transactions.round(4))

# STEP 16: GLOBAL SHAP FEATURE IMPORTANCE
def run_shap_analysis(results,trained_models, X_test, output_folder):

    # Select the XGBoost strategy with the highest CV PR-AUC
    xgboost_results = results[results["Algorithm"] == "XGBoost"]
    best_strategy = xgboost_results.loc[
        xgboost_results["CV PR-AUC"].idxmax(), "Strategy"
    ]

    best_model = trained_models[("XGBoost", best_strategy)]

    print("SHAP analysis uses XGBoost strategy:", best_strategy)

    # Apply the fitted scaler to the test data
    scaled_test_data = pd.DataFrame(
        best_model.named_steps["scaler"].transform(X_test),
        columns=X_test.columns,
        index=X_test.index
    )

    # Select the trained XGBoost classifier
    xgboost_model = best_model.named_steps["clf"]

    # Create the SHAP explainer
    explainer = shap.TreeExplainer(xgboost_model)

    # Calculate SHAP values for the test data
    shap_values = explainer(scaled_test_data)
        # Verify that SHAP contributions reconstruct the model output
    shap_base = np.asarray(shap_values.base_values).reshape(-1)

    shap_base = np.broadcast_to(shap_base, (len(X_test),))

    shap_reconstructed = (
        shap_base + shap_values.values.sum(axis=1)
    )

    model_raw_output = xgboost_model.predict(
        scaled_test_data,
        output_margin=True
    )

    shap_difference = np.abs(
        shap_reconstructed - model_raw_output
    )

    # Save the SHAP prediction reconciliation audit
    shap_audit = pd.DataFrame({
        "Test_Row_Index": X_test.index,
        "SHAP_Base_Value": shap_base,
        "SHAP_Contribution_Sum": shap_values.values.sum(axis=1),
        "SHAP_Reconstructed_Output": shap_reconstructed,
        "Model_Raw_Output": model_raw_output,
        "Absolute_Difference": shap_difference
    })

    shap_audit.to_csv(
        output_folder / "shap_reconciliation.csv",
        index=False
    )

    print(
        "Maximum SHAP reconciliation difference:",
        float(shap_difference.max())
    )

    # Calculate average absolute SHAP importance
    feature_importance = pd.Series(
        np.abs(shap_values.values).mean(axis=0),
        index=X_test.columns
    )

    # Sort features from most to least important
    feature_importance = feature_importance.sort_values(ascending=False)

    total = feature_importance.sum()

    print("Total SHAP importance:", total)
    print("V14 + V4 (%):", feature_importance.head(2).sum() / total * 100)
    print("Top five (%):", feature_importance.head(5).sum() / total * 100)
    print("Time (%):", feature_importance["Time"] / total * 100)
    print("Amount (%):", feature_importance["Amount"] / total * 100)

    # Save the 15 most important features
    feature_importance.head(15).rename("mean |SHAP|").to_csv(
        output_folder / "table10_shap_top15.csv"
    )

    print("\nTop 15 SHAP features:")
    print(feature_importance.head(15).round(4))

    # Calculate the contribution of the top features
    total_importance = feature_importance.sum()
    top_two_share = feature_importance.head(2).sum() / total_importance
    top_five_share = feature_importance.head(5).sum() / total_importance

    print("Top 2 feature share:", f"{top_two_share:.1%}")
    print("Top 5 feature share:", f"{top_five_share:.1%}")

    # Create the global SHAP chart
    figure, chart = plt.subplots(figsize=(7, 6))

    feature_importance.head(15)[::-1].plot.barh(ax=chart, color="#1f77b4")

    chart.set_xlabel("Mean Absolute SHAP Value")
    chart.set_title(f"Global SHAP Importance - XGBoost ({best_strategy})")

    figure.tight_layout()
    figure.savefig(output_folder / "fig3_shap_importance.png", dpi=200)
    plt.close(figure)

    # Return SHAP values for local explanations
    return shap_values

# STEP 17: LOCAL SHAP WATERFALL EXPLANATIONS
def create_shap_waterfalls(shap_values, y_test, predictions, output_folder):

    actual = y_test.to_numpy()

    # Find a correctly detected fraud transaction
    detected_fraud = np.where((actual == 1) & (predictions == 1))[0]

    # Find a legitimate transaction incorrectly flagged as fraud
    false_alarm = np.where((actual == 0) & (predictions == 1))[0]

    # Find a fraudulent transaction incorrectly classified as legitimate
    missed_fraud = np.where((actual == 1) & (predictions == 0))[0]

    examples = [
        ("fig4_waterfall_detected_fraud", detected_fraud),
        ("fig5_waterfall_false_alarm", false_alarm),
        ("fig6_waterfall_missed_fraud", missed_fraud)
 ]

    # Create one waterfall plot for each example
    for file_name, indexes in examples:

        if len(indexes) == 0:
            print("No example available for:", file_name)
            continue

        # Select the first matching transaction
        transaction_index = int(indexes[0])

        # Create the SHAP waterfall plot
        shap.plots.waterfall(shap_values[transaction_index], max_display=10, show=False)

        plt.tight_layout()

        # Save the explanation chart
        plt.savefig(output_folder / f"{file_name}.png", dpi=200, bbox_inches="tight")
        plt.close()

    print("SHAP local explanations completed.")

# STEP 18: CALCULATE FINANCIAL COST
def calculate_total_cost(actual, predictions, original_amount, fraud_cost_multiplier, false_alarm_cost):

    # A false negative means fraud was not detected
    missed_fraud = (actual == 1) & (predictions == 0)

    # A false positive means a normal transaction was flagged
    false_alarms = (actual == 0) & (predictions == 1)

    # Calculate the cost of missed fraud
    missed_fraud_cost = fraud_cost_multiplier * original_amount[missed_fraud].sum()

    # Calculate the cost of false alarms
    false_alarm_total = false_alarm_cost * false_alarms.sum()

    return missed_fraud_cost + false_alarm_total

# STEP 19: THRESHOLD AND COST ANALYSIS
def run_cost_analysis(
    results,trained_models, X_train, y_train, X_test, y_test,
    amount_train, amount_test, output_folder
):

    # Select the XGBoost strategy with the highest CV PR-AUC
    xgboost_results = results[results["Algorithm"] == "XGBoost"]
    best_strategy = xgboost_results.loc[
         xgboost_results["CV PR-AUC"].idxmax(), "Strategy"
    ]

    best_model = trained_models[("XGBoost", best_strategy)]

    print("Cost analysis uses XGBoost strategy:", best_strategy)

    # Generate probabilities on the separate threshold-validation dataset
    validation_scores = best_model.predict_proba(X_train)[:, 1]

    # Predict probabilities on the test dataset
    test_scores = best_model.predict_proba(X_test)[:, 1]

    actual_validation = y_train.to_numpy()
    actual_test = y_test.to_numpy()

    # Test thresholds from 0.01 to 0.99
    thresholds = np.round(np.arange(0.01, 1.0, 0.01), 2)

    cost_results = []

    # Test three missed-fraud cost multipliers
    # and six false-alarm costs
    for fraud_multiplier, false_alarm_cost in itertools.product(
        [1, 2, 5], [1, 2, 5, 10, 25, 50]
    ):

        # Calculate validation cost for each threshold
        validation_costs = []

        for threshold in thresholds:
            predictions = (validation_scores >= threshold).astype(int)
            cost = calculate_total_cost(
                actual_validation, predictions, amount_train,
                fraud_multiplier, false_alarm_cost
            )
            validation_costs.append(cost)

        # Select the threshold with the lowest validation cost
        best_threshold = thresholds[np.argmin(validation_costs)]

        # Calculate the cost on the test set using that threshold
        selected_predictions = (test_scores >= best_threshold).astype(int)

        selected_cost = calculate_total_cost(
            actual_test, selected_predictions, amount_test,
            fraud_multiplier, false_alarm_cost
        )

        # Calculate test cost using the default threshold
        default_predictions = (test_scores >= 0.5).astype(int)

        default_cost = calculate_total_cost(
            actual_test, default_predictions, amount_test,
            fraud_multiplier, false_alarm_cost
        )

        # Calculate cost when no fraud detection model is used
        no_model_predictions = np.zeros_like(actual_test)

        no_model_cost = calculate_total_cost(
            actual_test, no_model_predictions, amount_test,
            fraud_multiplier, false_alarm_cost
        )

        # Calculate the best possible test threshold for comparison
        # This is an oracle value, not a deployable threshold.
        test_costs = []

        for threshold in thresholds:
            predictions = (test_scores >= threshold).astype(int)
            cost = calculate_total_cost(
                actual_test, predictions, amount_test,
                fraud_multiplier, false_alarm_cost
            )
            test_costs.append(cost)

        oracle_threshold = thresholds[np.argmin(test_costs)]

        # Calculate savings compared with no model
        saving_no_model = 100 * (1 - selected_cost / no_model_cost)

        # Calculate savings compared with the default threshold
        saving_default = 100 * (1 - selected_cost / default_cost)

        # Save the scenario results
        cost_results.append({
            "FN multiplier": fraud_multiplier,
            "FP cost": false_alarm_cost,

            "Chosen thr": best_threshold,

            "Cost (chosen)": selected_cost,
            "Cost (0.5)": default_cost,
            "Cost (no model)": no_model_cost,

            "Oracle thr": oracle_threshold,

            "Saving vs no model (%)": saving_no_model,
            "Saving vs 0.5 (%)": saving_default
        })

    # Convert cost results into a table
    cost_table = pd.DataFrame(cost_results)

    # Save the table with all 18 cost scenarios
    cost_table.to_csv(output_folder / "table12_cost_scenarios.csv", index=False)

    print("\nFinancial cost analysis:")
    print(cost_table.round(2).to_string(index=False))


    # Create the three cost-analysis charts
    figure, axes = plt.subplots(1, 3, figsize=(17, 4.5))

    # Chart 1: Total cost for different thresholds
    for false_alarm_cost in [1, 2, 5, 10, 25, 50]:

        costs = []

        for threshold in thresholds:
            predictions = (test_scores >= threshold).astype(int)
            cost = calculate_total_cost(
                actual_test, predictions, amount_test, 1, false_alarm_cost
            )
            costs.append(cost)

        axes[0].plot(thresholds, costs, label=f"FP cost = {false_alarm_cost}")

    # Show the cost when no model is used
    no_model_line = calculate_total_cost(
        actual_test, np.zeros_like(actual_test), amount_test, 1, 1
    )

    axes[0].axhline(no_model_line, color="black", linestyle="--", label="No model")

    axes[0].set_xlabel("Threshold")
    axes[0].set_ylabel("Simulated total cost (cost units)")
    axes[0].set_title("Test-Set Cost Diagnostic")
    axes[0].legend(fontsize=7)

    # Chart 2: Precision and recall at different thresholds
    precision_values = []
    recall_values = []

    for threshold in thresholds:
        predictions = (test_scores >= threshold).astype(int)
        precision_values.append(precision_score(actual_test, predictions, zero_division=0))
        recall_values.append(recall_score(actual_test, predictions))

    axes[1].plot(thresholds, precision_values, label="Precision")
    axes[1].plot(thresholds, recall_values, label="Recall")

    axes[1].set_xlabel("Threshold")
    axes[1].set_title("Test-Set Precision and Recall Diagnostic")
    axes[1].legend()

    # Chart 3: How the selected threshold changes with cost
    for fraud_multiplier in [1, 2, 5]:

        selected_rows = cost_table[cost_table["FN multiplier"] == fraud_multiplier]

        axes[2].step(
            selected_rows["FP cost"],
            selected_rows["Chosen thr"],
            where="mid",
            marker="o",
            label=f"FN multiplier = {fraud_multiplier}"
        )

    axes[2].set_xscale("log")
    axes[2].set_xlabel("False-alarm cost")
    axes[2].set_ylabel("Selected threshold")
    axes[2].set_title("Threshold Sensitivity")
    axes[2].legend()

    figure.tight_layout()

    # Save the final cost-analysis figure
    figure.savefig(output_folder / "fig6_threshold_cost.png", dpi=200)
    plt.close(figure)

# STEP 20: MAIN PROGRAM
def main():

    # Read the dataset and output-folder arguments
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/creditcard.csv")
    parser.add_argument("--out", default="results")
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()

    # Create the output folder
    output_folder = Path(args.out)
    output_folder.mkdir(exist_ok=True, parents=True)

    # Save experiment progress and errors in a log file
    logging.basicConfig(
        filename=output_folder / "run_log.txt",
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        force=True
    )
    save_experiment_metadata(output_folder)

    # Set the random seed
    np.random.seed(SEED)
    logging.info("Random seed set to %s", SEED)
    logging.info("Dataset path: %s", args.data)
    logging.info("Output folder: %s", output_folder.resolve())
    logging.info("Quick mode: %s", args.quick)

    # Load and prepare the dataset
    X, y, original_amount = load_data(args.data, output_folder,args.quick)

    # Split the dataset
    X_train, X_test, y_train, y_test, amount_train, amount_test = split_data(
        X, y, original_amount,output_folder,
    )

    # Separate threshold-validation data from model-training data
    training_indices, validation_indices = train_test_split(
        np.arange(len(y_train)),
        test_size=0.20,
        stratify=y_train,
        random_state=SEED + 1
    )

    # Keep a separate dataset for threshold selection
    X_threshold_val = X_train.iloc[validation_indices]
    y_threshold_val = y_train.iloc[validation_indices]
    amount_threshold_val = amount_train[validation_indices]

    # Keep the remaining data for model training and cross-validation
    X_train = X_train.iloc[training_indices]
    y_train = y_train.iloc[training_indices]
    amount_train = amount_train[training_indices]
        # Save the final three-way dataset split for reproducibility
    partition_indices = pd.concat([
        pd.DataFrame({
            "row_index": X_train.index,
            "dataset_split": "model_training"
        }),
        pd.DataFrame({
            "row_index": X_threshold_val.index,
            "dataset_split": "threshold_validation"
        }),
        pd.DataFrame({
            "row_index": X_test.index,
            "dataset_split": "test"
        })
    ], ignore_index=True)

    partition_indices.to_csv(
        output_folder / "train_test_indices.csv",
        index=False
    )

    print("Three-way dataset split saved.")

    print("Model-training rows:", len(X_train))
    print("Threshold-validation rows:", len(X_threshold_val))
    print("Test rows:", len(X_test))


    print("\nDataset successfully loaded.")
    print("Training rows:", len(X_train), "| Fraud cases:", int(y_train.sum()))
    print("Threshold-validation rows:", len(X_threshold_val), "| Fraud cases:", int(y_threshold_val.sum()))
    print("Test rows:", len(X_test), "| Fraud cases:", int(y_test.sum()))

    logging.info(
    "Model-training rows: %s | Fraud cases: %s",
    len(X_train), int(y_train.sum())
    )
    logging.info(
    "Threshold-validation rows: %s | Fraud cases: %s",
    len(X_threshold_val), int(y_threshold_val.sum())
    )
    logging.info(
        "Test rows: %s | Fraud cases: %s",
        len(X_test), int(y_test.sum())
    )
    # Audit class counts before and after resampling
    audit_sampling_methods(X_train, y_train, output_folder)

    # Train and evaluate all 25 configurations
    logging.info("Starting model training and evaluation for all configurations.")

    results, trained_models, test_scores, test_predictions = run_experiments(
       X_train, y_train, X_test, y_test, args.quick, output_folder
     )
    logging.info("Model training and evaluation completed.")

    # Create summary tables
    create_summary_tables(results, output_folder)

    # Create confusion matrix charts
    create_confusion_charts(results, output_folder)

    # Create calibration charts
    create_calibration_charts(results, trained_models, test_scores, y_test, output_folder)

    # Perform McNemar statistical tests
    run_mcnemar_tests(results, test_predictions, y_test, output_folder)

    # Perform global SHAP analysis
    shap_values = run_shap_analysis(
        results,trained_models, X_test, output_folder
    )

    # Select the best XGBoost strategy using CV PR-AUC
    xgboost_results = results[results["Algorithm"] == "XGBoost"]
    best_xgboost_strategy = xgboost_results.loc[
        xgboost_results["CV PR-AUC"].idxmax(), "Strategy"
    ]

    # Create local SHAP waterfall explanations
    create_shap_waterfalls(
        shap_values, y_test,
        test_predictions[("XGBoost", best_xgboost_strategy)],
        output_folder
    )

    # Perform threshold and financial cost analysis
    run_cost_analysis(
    results, trained_models,
    X_threshold_val, y_threshold_val,
    X_test, y_test,
    amount_threshold_val, amount_test,
    output_folder
    )
    print("\nAll experiments completed.")
    print("Results saved in:", output_folder.resolve())
    logging.info("All experiments completed successfully.")
    logging.info("Results saved in: %s", output_folder.resolve())

# STEP 21: START THE PROGRAM
if __name__ == "__main__":
    try:
        main()
    except Exception:
        logging.exception("Experiment failed due to an unexpected error.")
        raise
