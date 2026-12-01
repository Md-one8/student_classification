"""Student Performance Classification module (Phases 3–5).

Algorithms used are strictly drawn from the covered training materials:
- Day 2: ColumnTransformer + Pipeline (SimpleImputer, StandardScaler, OneHotEncoder)
- Day 3: Multinomial Logistic Regression (primary classifier)
- Day 4: Decision Tree Classifier, Random Forest Classifier, KNN Classifier (CV comparison)
"""

from dataclasses import dataclass
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from src.data_utils import (
    ALL_CLASSIFICATION_FEATURES,
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    PERFORMANCE_LABELS,
    assign_performance_category,
    load_deduplicated_dataset,
)

PRIMARY_MODEL_NAME = "Multinomial Logistic Regression (Day 3)"

COVERED_CLASSIFIERS = {
    "Multinomial Logistic Regression (Day 3)": {
        "factory": lambda: LogisticRegression(max_iter=1000, random_state=42),
        "needs_scaling": True,
        "syllabus_ref": "Day 3 — Supervised Learning I (Multinomial Softmax)",
        "is_extension": False,
        "description": (
            "Computes a linear score per performance class and applies softmax to output "
            "calibrated probabilities across Low, Average, and High Performance."
        ),
    },
    "Random Forest Classifier (Day 4)": {
        "factory": lambda: RandomForestClassifier(n_estimators=200, random_state=42),
        "needs_scaling": False,
        "syllabus_ref": "Day 4 — Supervised Learning: Trees, Forests & KNN",
        "is_extension": False,
        "description": (
            "Ensemble of 200 decision trees trained on bootstrap samples with random feature subsets; "
            "combines predictions via majority vote."
        ),
    },
    "k-Nearest Neighbours (Day 4)": {
        "factory": lambda: KNeighborsClassifier(n_neighbors=7),
        "needs_scaling": True,
        "syllabus_ref": "Day 4 — Supervised Learning: Trees, Forests & KNN",
        "is_extension": False,
        "description": (
            "Distance-based classifier predicting the majority performance category among the 7 most "
            "similar students in standardized feature space."
        ),
    },
    "Decision Tree Classifier (Day 4)": {
        "factory": lambda: DecisionTreeClassifier(max_depth=5, min_samples_leaf=5, random_state=42),
        "needs_scaling": False,
        "syllabus_ref": "Day 4 — Supervised Learning: Trees, Forests & KNN",
        "is_extension": False,
        "description": (
            "Rule-based flowchart splitting students using Gini impurity with depth=5 and "
            "min_samples_leaf=5 to prevent overfitting."
        ),
    },
}


@dataclass
class ClassificationArtifacts:
    """Container for trained classification pipeline, splits, predictions, and metadata."""

    model_name: str
    pipeline: Pipeline
    df_full: pd.DataFrame
    category_counts: pd.Series
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    y_pred: np.ndarray
    y_proba: np.ndarray
    class_labels: list[str]
    results_table: pd.DataFrame


def build_preprocessor(scale_numeric: bool = True) -> ColumnTransformer:
    """Build leakage-free ColumnTransformer fitted only on training rows."""
    num_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))

    cat_steps = [
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ]
    return ColumnTransformer(
        transformers=[
            ("num", Pipeline(num_steps), NUMERIC_FEATURES),
            ("cat", Pipeline(cat_steps), CATEGORICAL_FEATURES),
        ]
    )


def prepare_classification_data(test_size: float = 0.2, random_state: int = 42):
    """Deduplicate data, create Final_Marks performance categories, and split with stratification."""
    df = load_deduplicated_dataset()
    df["Performance_Category"] = assign_performance_category(df["Final_Marks"]).astype(str)

    X = df[ALL_CLASSIFICATION_FEATURES].copy()
    y = df["Performance_Category"].copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )
    return df, X_train, X_test, y_train, y_test


def compare_covered_classifiers(X_train: pd.DataFrame, y_train: pd.Series) -> pd.DataFrame:
    """Evaluate all Day 3-4 covered classifiers fairly using 5-fold Stratified CV on training data."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    rows = []
    for name, spec in COVERED_CLASSIFIERS.items():
        pipe = Pipeline([
            ("prep", build_preprocessor(scale_numeric=spec["needs_scaling"])),
            ("clf", spec["factory"]()),
        ])
        cv_out = cross_validate(
            pipe,
            X_train,
            y_train,
            cv=cv,
            scoring={"acc": "accuracy", "f1_w": "f1_weighted"},
        )
        rows.append({
            "Model": name,
            "CV Accuracy (Mean)": round(float(cv_out["test_acc"].mean()), 4),
            "CV Accuracy (Std)": round(float(cv_out["test_acc"].std()), 4),
            "CV F1 Weighted (Mean)": round(float(cv_out["test_f1_w"].mean()), 4),
            "Syllabus Coverage": spec["syllabus_ref"],
        })
    return pd.DataFrame(rows).sort_values(by="CV Accuracy (Mean)", ascending=False).reset_index(drop=True)


def train_classification_model(model_name: str = PRIMARY_MODEL_NAME) -> ClassificationArtifacts:
    """Train the selected classification pipeline without data leakage and return test predictions."""
    if model_name not in COVERED_CLASSIFIERS:
        raise ValueError(f"Unsupported model: {model_name}")

    df, X_train, X_test, y_train, y_test = prepare_classification_data()
    spec = COVERED_CLASSIFIERS[model_name]

    pipeline = Pipeline([
        ("prep", build_preprocessor(scale_numeric=spec["needs_scaling"])),
        ("clf", spec["factory"]()),
    ])
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    raw_proba = pipeline.predict_proba(X_test)
    model_classes = list(pipeline.named_steps["clf"].classes_)
    order_idx = [model_classes.index(lbl) for lbl in PERFORMANCE_LABELS]
    y_proba = raw_proba[:, order_idx]

    category_counts = (
        df["Performance_Category"]
        .value_counts()
        .reindex(PERFORMANCE_LABELS)
        .fillna(0)
        .astype(int)
    )

    test_meta = df.loc[X_test.index, ["Student_ID", "Final_Marks"]].copy()
    results_table = X_test.copy()
    results_table.insert(0, "Student_ID", test_meta["Student_ID"].values)
    results_table["Actual_Final_Marks"] = test_meta["Final_Marks"].values
    results_table["Actual_Category"] = y_test.values
    results_table["Predicted_Category"] = y_pred
    results_table["Prediction_Status"] = np.where(
        results_table["Actual_Category"] == results_table["Predicted_Category"],
        "Correct",
        "Incorrect",
    )
    results_table["P(Low)"] = np.round(y_proba[:, 0], 3)
    results_table["P(Average)"] = np.round(y_proba[:, 1], 3)
    results_table["P(High)"] = np.round(y_proba[:, 2], 3)
    results_table = results_table.reset_index(drop=True)

    return ClassificationArtifacts(
        model_name=model_name,
        pipeline=pipeline,
        df_full=df,
        category_counts=category_counts,
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        y_pred=y_pred,
        y_proba=y_proba,
        class_labels=PERFORMANCE_LABELS,
        results_table=results_table,
    )


def predict_single_student_category(
    artifacts: ClassificationArtifacts,
    student_input: dict,
) -> tuple[str, dict[str, float]]:
    """Predict performance category and class probabilities for a single student record."""
    input_df = pd.DataFrame([student_input])[ALL_CLASSIFICATION_FEATURES]
    pred_label = str(artifacts.pipeline.predict(input_df)[0])
    raw_proba = artifacts.pipeline.predict_proba(input_df)[0]
    model_classes = list(artifacts.pipeline.named_steps["clf"].classes_)
    probs = {lbl: float(raw_proba[model_classes.index(lbl)]) for lbl in PERFORMANCE_LABELS}
    return pred_label, probs


def compute_confusion_matrix_details(artifacts: ClassificationArtifacts) -> dict:
    """Compute labeled confusion matrix, correct/incorrect counts, and per-class breakdown."""
    cm = confusion_matrix(
        artifacts.y_test,
        artifacts.y_pred,
        labels=artifacts.class_labels,
    )
    cm_df = pd.DataFrame(
        cm,
        index=[f"Actual: {lbl}" for lbl in artifacts.class_labels],
        columns=[f"Predicted: {lbl}" for lbl in artifacts.class_labels],
    )
    total_test = int(cm.sum())
    correct_count = int(np.trace(cm))
    incorrect_count = total_test - correct_count

    per_class = []
    for idx, lbl in enumerate(artifacts.class_labels):
        actual_total = int(cm[idx, :].sum())
        pred_total = int(cm[:, idx].sum())
        tp = int(cm[idx, idx])
        fn = actual_total - tp
        fp = pred_total - tp
        per_class.append({
            "Category": lbl,
            "Actual Support": actual_total,
            "Correct (TP)": tp,
            "Missed (FN)": fn,
            "False Positives (FP)": fp,
        })

    return {
        "matrix": cm,
        "matrix_df": cm_df,
        "total_test": total_test,
        "correct_predictions": correct_count,
        "incorrect_predictions": incorrect_count,
        "per_class_breakdown": pd.DataFrame(per_class),
    }


def plot_confusion_matrix_heatmap(artifacts: ClassificationArtifacts, cm_details: dict):
    """Render a readable Confusion Matrix heatmap comparing actual vs predicted categories."""
    cm = cm_details["matrix"]
    total = cm_details["total_test"]
    short_labels = ["Low\n(<60)", "Average\n(60–79.9)", "High\n(>=80)"]

    annot_labels = np.empty_like(cm, dtype=object)
    for i in range(cm.shape[0]):
        row_sum = cm[i, :].sum()
        for j in range(cm.shape[1]):
            pct_row = (cm[i, j] / row_sum * 100.0) if row_sum else 0.0
            pct_all = (cm[i, j] / total * 100.0) if total else 0.0
            annot_labels[i, j] = f"{cm[i, j]}\n({pct_row:.1f}% row | {pct_all:.1f}% all)"

    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    sns.heatmap(
        cm,
        annot=annot_labels,
        fmt="",
        cmap="Blues",
        cbar=True,
        linewidths=1.0,
        linecolor="#e2e8f0",
        xticklabels=short_labels,
        yticklabels=short_labels,
        ax=ax,
    )
    ax.set_title(
        f"Confusion Matrix — {artifacts.model_name}\n"
        f"(Correct: {cm_details['correct_predictions']} / {total}, "
        f"Incorrect: {cm_details['incorrect_predictions']} / {total})",
        fontsize=12,
        fontweight="bold",
        pad=14,
    )
    ax.set_xlabel("Predicted Performance Category", fontsize=11, labelpad=10)
    ax.set_ylabel("Actual Performance Category", fontsize=11, labelpad=10)
    plt.yticks(rotation=0)
    plt.tight_layout()
    return fig


def compute_classification_metrics(artifacts: ClassificationArtifacts) -> dict:
    """Calculate test-set Accuracy, Precision, Recall, F1-score (weighted & macro), and report."""
    y_true = artifacts.y_test
    y_pred = artifacts.y_pred
    labels = artifacts.class_labels

    acc = float(accuracy_score(y_true, y_pred))
    prec_weighted = float(precision_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0))
    rec_weighted = float(recall_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0))
    f1_weighted = float(f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0))

    prec_macro = float(precision_score(y_true, y_pred, labels=labels, average="macro", zero_division=0))
    rec_macro = float(recall_score(y_true, y_pred, labels=labels, average="macro", zero_division=0))
    f1_macro = float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0))

    summary_table = pd.DataFrame([
        {
            "Metric": "Accuracy",
            "Averaging Method": "Overall (all test samples)",
            "Score": round(acc, 4),
            "Percentage": f"{acc * 100:.2f}%",
            "Explanation": "Proportion of all test students classified into the exact right performance level.",
        },
        {
            "Metric": "Precision (Weighted)",
            "Averaging Method": "Weighted by class support",
            "Score": round(prec_weighted, 4),
            "Percentage": f"{prec_weighted * 100:.2f}%",
            "Explanation": "Support-weighted average of how often each predicted category is actually correct.",
        },
        {
            "Metric": "Recall (Weighted)",
            "Averaging Method": "Weighted by class support",
            "Score": round(rec_weighted, 4),
            "Percentage": f"{rec_weighted * 100:.2f}%",
            "Explanation": "Support-weighted average of how many actual students in each category were caught.",
        },
        {
            "Metric": "F1-Score (Weighted)",
            "Averaging Method": "Weighted by class support",
            "Score": round(f1_weighted, 4),
            "Percentage": f"{f1_weighted * 100:.2f}%",
            "Explanation": "Harmonic mean of weighted precision and weighted recall; balances false positives and misses.",
        },
        {
            "Metric": "Precision (Macro)",
            "Averaging Method": "Unweighted mean across 3 classes",
            "Score": round(prec_macro, 4),
            "Percentage": f"{prec_macro * 100:.2f}%",
            "Explanation": "Equal-weight average precision across Low, Average, and High Performance regardless of class size.",
        },
        {
            "Metric": "Recall (Macro)",
            "Averaging Method": "Unweighted mean across 3 classes",
            "Score": round(rec_macro, 4),
            "Percentage": f"{rec_macro * 100:.2f}%",
            "Explanation": "Equal-weight average recall across all 3 categories (sensitive to minority Low/High classes).",
        },
        {
            "Metric": "F1-Score (Macro)",
            "Averaging Method": "Unweighted mean across 3 classes",
            "Score": round(f1_macro, 4),
            "Percentage": f"{f1_macro * 100:.2f}%",
            "Explanation": "Equal-weight harmonic balance across all 3 categories without letting the larger Average class dominate.",
        },
    ])

    report_dict = classification_report(
        y_true,
        y_pred,
        labels=labels,
        output_dict=True,
        zero_division=0,
    )
    report_rows = []
    for key in labels + ["macro avg", "weighted avg"]:
        entry = report_dict[key]
        report_rows.append({
            "Category / Average": key,
            "Precision": round(float(entry["precision"]), 4),
            "Recall": round(float(entry["recall"]), 4),
            "F1-Score": round(float(entry["f1-score"]), 4),
            "Support": int(entry["support"]),
        })
    report_df = pd.DataFrame(report_rows)

    return {
        "accuracy": acc,
        "precision_weighted": prec_weighted,
        "recall_weighted": rec_weighted,
        "f1_weighted": f1_weighted,
        "precision_macro": prec_macro,
        "recall_macro": rec_macro,
        "f1_macro": f1_macro,
        "summary_table": summary_table,
        "classification_report_df": report_df,
    }


def plot_category_distribution(artifacts: ClassificationArtifacts):
    """Plot the student count and share across Low, Average, and High Performance."""
    counts = artifacts.category_counts
    total = int(counts.sum())
    colors = ["#ef4444", "#3b82f6", "#10b981"]

    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    bars = ax.bar(counts.index, counts.values, color=colors, edgecolor="#1e293b", linewidth=0.8)
    for bar, count in zip(bars, counts.values):
        pct = (count / total * 100.0) if total else 0.0
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + max(counts.values) * 0.02,
            f"{int(count)} ({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )
    ax.set_ylim(0, max(counts.values) * 1.15)
    ax.set_title("Student Performance Category Distribution (N = 1,000)", fontsize=12, fontweight="bold", pad=12)
    ax.set_ylabel("Number of Students", fontsize=10)
    ax.set_xlabel("Performance Category (from Final_Marks)", fontsize=10)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    plt.tight_layout()
    return fig
