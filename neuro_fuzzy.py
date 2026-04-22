# project/neuro_fuzzy_fraud.py

from __future__ import annotations

import json

# Helps store results neatly
from dataclasses import asdict, dataclass

from pathlib import Path
from typing import Iterable

# Libraries to handle data
import numpy as np
import pandas as pd

# neuro-fuzzy model
from anfis_toolbox import ANFISClassifier

# Handles splitting data, scaling, imputing missing values, choosing features, and measuring performance
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Fixed seed to make results repeatable for debugging
RANDOM_STATE = 42

# dataclass decorator adds init and repr dunder methods to class by default
# EvalResult is simply a container to store evaluation results
@dataclass
class EvalResult:
    name: str
    accuracy: float
    balanced_accuracy: float
    precision: float
    recall: float
    f1: float
    roc_auc: float
    average_precision: float
    confusion_matrix: list[list[int]]

# Loads the dataset from csv file and prepares raw inputs
def load_dataset(csv_path: str | Path) -> tuple[pd.DataFrame, pd.Series]:
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Dataset not found: {csv_path}")

    df = pd.read_csv(csv_path)
    if df.empty:
        raise ValueError("Dataset is empty.")

    target_col = "is_fraud"
    drop_cols = [target_col, "transaction_id", "merchant_category"]

    y = df["is_fraud"].astype(int).copy()
    X = df.drop(columns=drop_cols).copy()

    return X, y

# Takes relatively more of fraudulent class to make up for imbalance
def undersample_training_data(
    X: np.ndarray,
    y: np.ndarray,
    majority_to_minority_ratio: float = 1.0,
    random_state: int = RANDOM_STATE,
) -> tuple[np.ndarray, np.ndarray]:
    classes, counts = np.unique(y, return_counts=True)
    if len(classes) != 2:
        raise ValueError("This helper expects binary targets.")

    minority_class = classes[np.argmin(counts)]
    majority_class = classes[np.argmax(counts)]

    minority_idx = np.where(y == minority_class)[0]
    majority_idx = np.where(y == majority_class)[0]

    minority_count = len(minority_idx)
    max_majority = int(minority_count * majority_to_minority_ratio)
    max_majority = max(1, min(max_majority, len(majority_idx)))

    rng = np.random.default_rng(random_state)
    majority_keep = rng.choice(majority_idx, size=max_majority, replace=False)

    keep_idx = np.concatenate([minority_idx, majority_keep])
    rng.shuffle(keep_idx)

    return X[keep_idx], y[keep_idx]

# Adds random noise to test features to simulate imperfect data to test how model handles uncertainty
def add_gaussian_noise(
    X: np.ndarray,
    noise_std_fraction: float,
    random_state: int = RANDOM_STATE,
) -> np.ndarray:
    rng = np.random.default_rng(random_state)
    feature_std = np.std(X, axis=0, ddof=0)
    safe_std = np.where(feature_std == 0, 1.0, feature_std)
    noise = rng.normal(loc=0.0, scale=safe_std * noise_std_fraction, size=X.shape)
    return X + noise

# Removes some values to test how model handles testing incomplete info
def inject_missing_values(
    X: np.ndarray,
    missing_fraction: float,
    random_state: int = RANDOM_STATE,
) -> np.ndarray:
    rng = np.random.default_rng(random_state)
    X_missing = X.copy()
    mask = rng.random(X_missing.shape) < missing_fraction
    X_missing[mask] = np.nan
    return X_missing

# Computes performance metrics using true labels, predicted labels, and predicted probability
# accuracy: overall fraction correct
# balanced accuracy: average accuracy across both classes
# precision: when it predicts fraud, how often is it right?
# recall: how many real fraud cases did it catch?
# F1: a balance between precision and recall
# ROC-AUC: how well it separates the two classes overall
# average precision: useful for imbalanced problems
# confusion matrix: counts of correct and incorrect predictions
def evaluate_predictions(
    name: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray,
) -> EvalResult:
    return EvalResult(
        name=name,
        accuracy=float(accuracy_score(y_true, y_pred)),
        balanced_accuracy=float(balanced_accuracy_score(y_true, y_pred)),
        precision=float(precision_score(y_true, y_pred, zero_division=0)),
        recall=float(recall_score(y_true, y_pred, zero_division=0)),
        f1=float(f1_score(y_true, y_pred, zero_division=0)),
        roc_auc=float(roc_auc_score(y_true, y_proba)),
        average_precision=float(average_precision_score(y_true, y_proba)),
        confusion_matrix=confusion_matrix(y_true, y_pred).tolist(),
    )


def print_eval(result: EvalResult) -> None:
    print(f"\n=== {result.name} ===")
    print(f"accuracy           : {result.accuracy:.4f}")
    print(f"balanced_accuracy  : {result.balanced_accuracy:.4f}")
    print(f"precision          : {result.precision:.4f}")
    print(f"recall             : {result.recall:.4f}")
    print(f"f1                 : {result.f1:.4f}")
    print(f"roc_auc            : {result.roc_auc:.4f}")
    print(f"average_precision  : {result.average_precision:.4f}")
    print("confusion_matrix   :")
    for row in result.confusion_matrix:
        print(f"  {row}")

# Turns fuzzy rule indices (returned from ANFIS library) into simple text
# of form "IF feature A is low AND feature B is high..."
def approximate_rule_text(
    rules: Iterable[Iterable[int]],
    feature_names: list[str],
    n_mfs: int,
    limit: int = 10,
) -> list[str]:
    texts: list[str] = []
    for i, rule in enumerate(rules):
        if i >= limit:
            break

        pieces = []
        for feature_name, mf_index in zip(feature_names, rule):
            if n_mfs == 2:
                label = "low" if mf_index == 0 else "high"
            elif n_mfs == 3:
                label = {0: "low", 1: "medium", 2: "high"}.get(mf_index, f"mf_{mf_index}")
            else:
                label = f"mf_{mf_index}"
            pieces.append(f"{feature_name} is {label}")

        texts.append(f"Rule {i + 1}: IF " + " AND ".join(pieces))
    return texts

# Creates and trains neuro-fuzzy model
def build_and_train_anfis(
    X_train_scaled: np.ndarray,
    y_train: np.ndarray,
    n_mfs: int = 2,
) -> ANFISClassifier:
    model = ANFISClassifier(
        n_classes=2, # fraud vs. non-fraud
        n_mfs=n_mfs, # 2 membership functions per feature to keep things simple (two fuzzy regions: high, low)
        mf_type="gaussian", # gaussian for smooth fuzzy sets
        init="grid", # generates rules from combos of feature membership functions (ex. feature1 low, feature2 low; feature1 high, feature2 low)
        optimizer="adam", # learning method used to adjust model parameters
        learning_rate=0.01,
        epochs=120,
        batch_size=256,
        shuffle=True,
        random_state=RANDOM_STATE,
        verbose=False,
    )
    model.fit(X_train_scaled, y_train)
    return model

# Helper functions for interpretability

# Computes the median value for each feature in the training set, which will be used to create simple "low/high" rules for interpretability.
def feature_medians_from_training(X_train_sel: pd.DataFrame) -> dict[str, float]:
    return {col: float(X_train_sel[col].median()) for col in X_train_sel.columns}

# For a given data row, assigns a binary code indicating whether each feature is above or below the median.
def assign_low_high_rule(
    row: pd.Series,
    feature_names: list[str],
    medians: dict[str, float],
) -> tuple[int, ...]:
    return tuple(int(row[feature] > medians[feature]) for feature in feature_names)

# Converts the binary rule key into a human-readable text description of the rule.
def rule_key_to_text(
    rule_key: tuple[int, ...],
    feature_names: list[str],
) -> str:
    parts = []
    for feature_name, bit in zip(feature_names, rule_key):
        label = "high" if bit == 1 else "low"
        parts.append(f"{feature_name} is {label}")
    return "IF " + " AND ".join(parts)

# Summarizes the rules by grouping test samples according to their assigned low/high rule and calculating statistics like support, actual fraud rate, predicted fraud rate, and average predicted fraud probability for each rule.
def summarize_rules_from_predictions(
    X_eval: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray,
    feature_names: list[str],
    medians: dict[str, float],
) -> pd.DataFrame:
    rows = []

    for i in range(len(X_eval)):
        row = X_eval.iloc[i]
        rule_key = assign_low_high_rule(row, feature_names, medians)
        rows.append(
            {
                "rule_key": rule_key,
                "rule_text": rule_key_to_text(rule_key, feature_names),
                "y_true": int(y_true[i]),
                "y_pred": int(y_pred[i]),
                "y_proba": float(y_proba[i]),
            }
        )

    df_rules = pd.DataFrame(rows)

    summary = (
        df_rules.groupby(["rule_key", "rule_text"], as_index=False)
        .agg(
            support=("y_true", "size"),
            actual_fraud_rate=("y_true", "mean"),
            predicted_fraud_rate=("y_pred", "mean"),
            avg_predicted_fraud_probability=("y_proba", "mean"),
        )
    )

    summary["then_interpretation"] = np.where(
        summary["avg_predicted_fraud_probability"] >= 0.5,
        "THEN likely fraud",
        "THEN likely non-fraud",
    )

    summary = summary.sort_values(
        by=["avg_predicted_fraud_probability", "actual_fraud_rate", "support"],
        ascending=[False, False, False],
    ).reset_index(drop=True)

    return summary

# Prints the top N rules from the summary, showing the rule text, interpretation, support, and fraud rates.
def print_rule_summary(summary: pd.DataFrame, top_n: int = 10) -> None:
    print("\n=== Interpretable Rule Summary ===")
    for _, row in summary.head(top_n).iterrows():
        print(row["rule_text"])
        print(f"  {row['then_interpretation']}")
        print(f"  support: {int(row['support'])}")
        print(f"  avg predicted fraud probability: {row['avg_predicted_fraud_probability']:.3f}")
        print(f"  actual fraud rate: {row['actual_fraud_rate']:.3f}")
        print(f"  predicted fraud rate: {row['predicted_fraud_rate']:.3f}")
        print()

# main function running the workflow from start to finish. Holds many values passed to functions
def run_experiment(
    csv_path: str | Path,
    n_mfs: int = 2,
    test_size: float = 0.2,
    training_majority_to_minority_ratio: float = 5.0,
    noise_std_fraction: float = 0.15,
    missing_fraction: float = 0.10,
    save_metrics_path: str | Path | None = "anfis_metrics.json",
) -> None:
    X, y = load_dataset(csv_path)

    print(f"Loaded dataset shape: {X.shape}")
    print("Class distribution   :")
    print(y.value_counts().sort_index())

    # splits training and test data, keeping same class proportion in both sets
    X_train_df, X_test_df, y_train_s, y_test_s = train_test_split(
        X,
        y,
        test_size=test_size,
        stratify=y,
        random_state=RANDOM_STATE,
    )

    selected_features = [
    "amount",
    "foreign_transaction",
    "location_mismatch",
    "device_trust_score"]

    print(f"\nSelected features ({len(selected_features)}): {selected_features}")

    X_train_sel = X_train_df[selected_features].copy()
    X_test_sel = X_test_df[selected_features].copy()

    # imputes missing values. If any feature value is missing, it is replaced with the median of that feature
    imputer = SimpleImputer(strategy="median")

    # transforms features so on similar numeric scale
    scaler = StandardScaler()

    X_train_imp = imputer.fit_transform(X_train_sel)
    X_test_imp = imputer.transform(X_test_sel)

    # Only undersamples training data because test set should reflect reality
    X_train_bal, y_train_bal = undersample_training_data(
        X_train_imp,
        y_train_s.to_numpy(),
        majority_to_minority_ratio=training_majority_to_minority_ratio,
        random_state=RANDOM_STATE,
    )

    X_train_bal_scaled = scaler.fit_transform(X_train_bal)
    X_test_scaled = scaler.transform(X_test_imp)

    print(f"Training samples after undersampling: {len(y_train_bal)}")
    print("Balanced training distribution:")
    unique, counts = np.unique(y_train_bal, return_counts=True)
    print(dict(zip(unique.tolist(), counts.tolist())))

    # creates the neuro-fuzzy systems and teaches it form training data
    model = build_and_train_anfis(X_train_bal_scaled, y_train_bal, n_mfs=n_mfs)

    toolbox_metrics = model.evaluate(X_test_scaled, y_test_s.to_numpy())
    print("\nToolbox evaluation output:")
    print(toolbox_metrics)

    y_test = y_test_s.to_numpy()

    # evaluate model on clean test set
    y_pred = model.predict(X_test_scaled) # predict gives class label (fraud vs. not fraud)
    y_proba = model.predict_proba(X_test_scaled)[:, 1] # predict_proba gives confidence-like probabilities

    medians = feature_medians_from_training(X_train_sel)

    rule_summary = summarize_rules_from_predictions(
    X_eval=X_test_sel.reset_index(drop=True),
    y_true=y_test,
    y_pred=y_pred,
    y_proba=y_proba,
    feature_names=selected_features,
    medians=medians)

    print_rule_summary(rule_summary, top_n=10)

    clean_result = evaluate_predictions("Clean test set", y_test, y_pred, y_proba)
    print_eval(clean_result)

    # Makes noisy version of test set and evaluates model on that
    X_test_noisy_raw = add_gaussian_noise(X_test_imp, noise_std_fraction=noise_std_fraction)
    X_test_noisy_scaled = scaler.transform(X_test_noisy_raw)
    y_pred_noisy = model.predict(X_test_noisy_scaled)
    y_proba_noisy = model.predict_proba(X_test_noisy_scaled)[:, 1]
    noisy_result = evaluate_predictions("Noisy test set", y_test, y_pred_noisy, y_proba_noisy)
    print_eval(noisy_result)

    # Evaluates model when dataset information is incomplete
    X_test_missing_raw = inject_missing_values(X_test_sel.to_numpy(dtype=float), missing_fraction=missing_fraction)
    X_test_missing_imp = imputer.transform(X_test_missing_raw)
    X_test_missing_scaled = scaler.transform(X_test_missing_imp)
    y_pred_missing = model.predict(X_test_missing_scaled)
    y_proba_missing = model.predict_proba(X_test_missing_scaled)[:, 1]
    missing_result = evaluate_predictions("Missing-value test set", y_test, y_pred_missing, y_proba_missing)
    print_eval(missing_result)

    print("\nDetailed classification report:")
    print(classification_report(y_test, y_pred, digits=4, zero_division=0))

    if save_metrics_path is not None:
        payload = {
            "selected_features": selected_features,
            "n_mfs": n_mfs,
            "test_size": test_size,
            "training_majority_to_minority_ratio": training_majority_to_minority_ratio,
            "noise_std_fraction": noise_std_fraction,
            "missing_fraction": missing_fraction,
            "clean": asdict(clean_result),
            "noisy": asdict(noisy_result),
            "missing": asdict(missing_result),
            "rule_summary": rule_summary.to_dict(orient="records")
        }
        save_metrics_path = Path(save_metrics_path)
        save_metrics_path.write_text(json.dumps(payload, indent=2))
        print(f"\nSaved metrics to: {save_metrics_path.resolve()}")


if __name__ == "__main__":
    DATASET_CSV = "credit_card_fraud.csv"
    run_experiment(
        csv_path=DATASET_CSV,
        n_mfs=2,
        test_size=0.2,
        training_majority_to_minority_ratio=5.0,
        noise_std_fraction=0.15,
        missing_fraction=0.10,
        save_metrics_path="anfis_metrics.json",
    )