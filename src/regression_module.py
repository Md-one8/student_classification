"""Preserved Student Performance Analysis & Regression Modules (Modules 1–11).

Computes all analytical, statistical, linear algebra, gradient descent, and regression
metrics dynamically from dataset/student_performance_1000.csv while preserving the
original project workflow and visualizations.
"""

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

from src.data_utils import (
    REGRESSION_FEATURES,
    get_preprocessing_summary,
    load_cleaned_dataset_for_eda,
    load_raw_dataset,
)


def compute_all_regression_modules() -> dict:
    """Compute real statistics and models for all 11 preserved analysis & regression modules."""
    raw_df = load_raw_dataset()
    prep_summary = get_preprocessing_summary(raw_df)
    df = load_cleaned_dataset_for_eda()
    num_cols = prep_summary["numerical_cols"]

    # Module 2: Descriptive Statistics & Sampling
    desc_stats = pd.DataFrame({
        "Mean": df[num_cols].mean(),
        "Median": df[num_cols].median(),
        "Mode": df[num_cols].mode().iloc[0],
        "Variance": df[num_cols].var(),
        "Std_Dev": df[num_cols].std(),
    }).round(2)

    random_sample = df.sample(n=100, random_state=42)
    systematic_sample = df.iloc[::10]
    stratified_sample = (
        df.groupby("Gender", group_keys=False)[df.columns.tolist()]
        .apply(lambda x: x.sample(frac=0.1, random_state=42))
    )
    sampling_summary = pd.DataFrame([
        {"Technique": "Full Cleaned Population (N=1,000)", "Sample Size": len(df), "Mean Final_Marks": round(float(df["Final_Marks"].mean()), 2)},
        {"Technique": "Simple Random Sample", "Sample Size": len(random_sample), "Mean Final_Marks": round(float(random_sample["Final_Marks"].mean()), 2)},
        {"Technique": "Systematic Sample (every 10th)", "Sample Size": len(systematic_sample), "Mean Final_Marks": round(float(systematic_sample["Final_Marks"].mean()), 2)},
        {"Technique": "Stratified Sample (10% by Gender)", "Sample Size": len(stratified_sample), "Mean Final_Marks": round(float(stratified_sample["Final_Marks"].mean()), 2)},
    ])

    # Module 3: Inferential Statistics (Two-Sample T-Test)
    group_yes = df[df["Extracurricular_Activities"] == "Yes"]["Final_Marks"]
    group_no = df[df["Extracurricular_Activities"] == "No"]["Final_Marks"]
    t_stat, p_val = stats.ttest_ind(group_yes, group_no)
    ttest_summary = {
        "n_yes": int(len(group_yes)),
        "mean_yes": float(group_yes.mean()),
        "n_no": int(len(group_no)),
        "mean_no": float(group_no.mean()),
        "t_stat": float(t_stat),
        "p_value": float(p_val),
        "significant": bool(p_val < 0.05),
    }

    # Module 4: Probability Analysis
    event_a = df["Final_Marks"] > 80
    event_b = df["Attendance"] > 75
    p_a = float(event_a.mean())
    p_b = float(event_b.mean())
    p_a_and_b = float((event_a & event_b).mean())
    p_a_given_b = p_a_and_b / p_b if p_b > 0 else 0.0
    p_b_given_a = (p_a_given_b * p_b) / p_a if p_a > 0 else 0.0
    prob_summary = {
        "p_marks_gt_80": p_a,
        "p_att_gt_75": p_b,
        "p_joint": p_a_and_b,
        "p_marks_given_att": p_a_given_b,
        "p_att_given_marks": p_b_given_a,
    }

    # Module 5: Correlation Analysis
    pearson_corr = df[num_cols].corr(method="pearson").round(4)
    spearman_corr = df[num_cols].corr(method="spearman").round(4)
    corr_ranked = pd.DataFrame({
        "Pearson_r": pearson_corr["Final_Marks"],
        "Spearman_rho": spearman_corr["Final_Marks"],
    }).sort_values(by="Pearson_r", ascending=False).round(4)

    # Modules 6 & 7: Simple & Multiple Linear Regression (same 80/20 split as notebook)
    train_df, test_df = train_test_split(df, test_size=0.2, random_state=42)
    slr = LinearRegression().fit(train_df[["Attendance"]], train_df["Final_Marks"])
    y_pred_slr = slr.predict(test_df[["Attendance"]])

    mlr = LinearRegression().fit(train_df[REGRESSION_FEATURES], train_df["Final_Marks"])
    y_pred_mlr = mlr.predict(test_df[REGRESSION_FEATURES])

    def eval_reg(y_true, y_pred, name):
        mae = mean_absolute_error(y_true, y_pred)
        mse = mean_squared_error(y_true, y_pred)
        rmse = np.sqrt(mse)
        r2 = r2_score(y_true, y_pred)
        return {
            "Model": name,
            "MAE": round(float(mae), 3),
            "MSE": round(float(mse), 3),
            "RMSE": round(float(rmse), 3),
            "R2_Score": round(float(r2), 4),
        }

    reg_comparison = pd.DataFrame([
        eval_reg(test_df["Final_Marks"], y_pred_slr, "Simple Linear Regression (Attendance)"),
        eval_reg(test_df["Final_Marks"], y_pred_mlr, "Multiple Linear Regression (5 Features)"),
    ])

    # Module 8: Linear Algebra (Vectors + Normal Equation)
    X_raw = train_df[REGRESSION_FEATURES].values
    y_vec = train_df["Final_Marks"].values.reshape(-1, 1)
    X_mat = np.hstack([np.ones((X_raw.shape[0], 1)), X_raw])
    theta_normal = np.linalg.inv(X_mat.T @ X_mat) @ (X_mat.T @ y_vec)

    v1, v2 = X_raw[0], X_raw[1]
    linalg_summary = {
        "v1": np.round(v1, 2).tolist(),
        "v2": np.round(v2, 2).tolist(),
        "v_add": np.round(v1 + v2, 2).tolist(),
        "dot_product": round(float(np.dot(v1, v2)), 2),
        "weights_comparison": pd.DataFrame({
            "Term": ["Intercept"] + REGRESSION_FEATURES,
            "Normal Equation (NumPy)": np.round(theta_normal.flatten(), 4),
            "Scikit-Learn LinearRegression": np.round(np.insert(mlr.coef_, 0, mlr.intercept_), 4),
        }),
    }

    # Module 9: Calculus & Gradient Descent (300 epochs, lr=0.05)
    X_scaled = (X_raw - X_raw.mean(axis=0)) / X_raw.std(axis=0)
    X_gd = np.hstack([np.ones((X_scaled.shape[0], 1)), X_scaled])
    m = len(y_vec)
    theta_gd = np.zeros((X_gd.shape[1], 1))
    learning_rate = 0.05
    epochs = 300
    cost_history = []
    for _ in range(epochs):
        preds = X_gd @ theta_gd
        errors = preds - y_vec
        cost = (1.0 / (2.0 * m)) * float(np.sum(errors ** 2))
        grads = (1.0 / m) * (X_gd.T @ errors)
        theta_gd = theta_gd - learning_rate * grads
        cost_history.append(cost)

    gd_summary = {
        "epochs": epochs,
        "learning_rate": learning_rate,
        "initial_cost": round(cost_history[0], 2),
        "final_cost": round(cost_history[-1], 2),
        "theta_standardized": np.round(theta_gd.flatten(), 4).tolist(),
    }

    # Module 10: Residual Diagnostics
    y_actual = test_df["Final_Marks"].values
    residuals = y_actual - y_pred_mlr
    residual_summary = {
        "mean_residual": round(float(np.mean(residuals)), 4),
        "overestimated": int(np.sum(residuals < 0)),
        "underestimated": int(np.sum(residuals > 0)),
        "total_test": int(len(residuals)),
    }

    # Module 11: Predictor weights (matching scikit-learn / Normal Equation)
    mlr_metrics = reg_comparison.iloc[1]
    predictor_metrics = {
        "r2": float(mlr_metrics["R2_Score"]),
        "mae": float(mlr_metrics["MAE"]),
        "rmse": float(mlr_metrics["RMSE"]),
        "intercept": float(mlr.intercept_),
        "coefs": dict(zip(REGRESSION_FEATURES, [float(c) for c in mlr.coef_])),
    }

    return {
        "prep_summary": prep_summary,
        "df_clean": df,
        "desc_stats": desc_stats,
        "sampling_summary": sampling_summary,
        "ttest_summary": ttest_summary,
        "prob_summary": prob_summary,
        "pearson_corr": pearson_corr,
        "spearman_corr": spearman_corr,
        "corr_ranked": corr_ranked,
        "slr": slr,
        "mlr": mlr,
        "reg_comparison": reg_comparison,
        "linalg_summary": linalg_summary,
        "gd_summary": gd_summary,
        "residual_summary": residual_summary,
        "predictor_metrics": predictor_metrics,
    }


def predict_final_marks(reg_bundle: dict, student_inputs: dict) -> tuple[float, dict[str, float]]:
    """Predict continuous Final_Marks using the trained Multiple Linear Regression model."""
    mlr = reg_bundle["mlr"]
    coefs = reg_bundle["predictor_metrics"]["coefs"]
    input_df = pd.DataFrame([student_inputs])[REGRESSION_FEATURES]
    raw_pred = float(mlr.predict(input_df)[0])
    bounded_pred = max(0.0, min(100.0, raw_pred))
    impacts = {
        "Attendance": round(coefs["Attendance"] * student_inputs["Attendance"], 2),
        "Study Hours": round(coefs["Study_Hours"] * student_inputs["Study_Hours"], 2),
        "Assignments": round(coefs["Assignment_Score"] * student_inputs["Assignment_Score"], 2),
        "Internals": round(coefs["Internal_Marks"] * student_inputs["Internal_Marks"], 2),
        "Prev Semester": round(coefs["Previous_Semester_Marks"] * student_inputs["Previous_Semester_Marks"], 2),
    }
    return bounded_pred, impacts
