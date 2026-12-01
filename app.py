import streamlit as st

from src.classification_module import (
    COVERED_CLASSIFIERS,
    PRIMARY_MODEL_NAME,
    compare_covered_classifiers,
    compute_classification_metrics,
    compute_confusion_matrix_details,
    plot_category_distribution,
    plot_confusion_matrix_heatmap,
    predict_single_student_category,
    train_classification_model,
)
from src.data_utils import PERFORMANCE_LABELS, REGRESSION_FEATURES
from src.regression_module import compute_all_regression_modules, predict_final_marks

st.set_page_config(
    page_title="Student Performance Analysis, Classification & Prediction",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
    }
    .academic-banner {
        background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 100%);
        color: #f8fafc;
        padding: 1.25rem 1.5rem;
        border-radius: 12px;
        margin-bottom: 1.25rem;
        border: 1px solid rgba(255, 255, 255, 0.12);
    }
    .academic-banner h1 {
        margin: 0;
        font-size: 1.75rem;
        line-height: 1.25;
        color: #ffffff;
    }
    .academic-banner p {
        margin: 0.45rem 0 0 0;
        color: #cbd5e1;
        font-size: 0.96rem;
    }
    .info-card {
        background-color: #f8fafc;
        border: 1px solid #e2e8f0;
        border-left: 4px solid #2563eb;
        border-radius: 8px;
        padding: 0.9rem 1.1rem;
        margin-bottom: 1rem;
        color: #0f172a;
    }
    @media (max-width: 768px) {
        .academic-banner h1 { font-size: 1.35rem; }
        .block-container { padding-left: 1rem; padding-right: 1rem; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def get_regression_bundle():
    return compute_all_regression_modules()


@st.cache_resource
def get_classification_bundle(model_name: str):
    artifacts = train_classification_model(model_name)
    cm_details = compute_confusion_matrix_details(artifacts)
    metrics = compute_classification_metrics(artifacts)
    return artifacts, cm_details, metrics


@st.cache_resource
def get_cv_comparison_table():
    artifacts, _, _ = get_classification_bundle(PRIMARY_MODEL_NAME)
    return compare_covered_classifiers(artifacts.X_train, artifacts.y_train)


def render_team_expander():
    with st.expander("👥 Project Team Members", expanded=False):
        st.table([
            {"Member": "Member 1", "Name": "Ahmed Shariff.A", "Register Number": "311824102302"},
            {"Member": "Member 2", "Name": "Mohamed Sahith", "Register Number": "311824102039"},
            {"Member": "Member 3", "Name": "Mohammed Riyaz", "Register Number": "311824102045"},
            {"Member": "Member 4", "Name": "Ahamed Shariff.K", "Register Number": "311824102006"},
        ])


def render_student_input_form(key_prefix: str, include_extra_classification_inputs: bool = True) -> dict:
    """Responsive form collecting student features for regression and/or classification."""
    c1, c2 = st.columns(2)
    with c1:
        attendance = st.slider(
            "Attendance (%)", min_value=40.0, max_value=100.0, value=85.0, step=0.5, key=f"{key_prefix}_att"
        )
        study_hours = st.slider(
            "Daily Study Hours", min_value=0.5, max_value=10.0, value=4.5, step=0.5, key=f"{key_prefix}_sh"
        )
        assignment = st.slider(
            "Assignment Score (out of 100)", min_value=30.0, max_value=100.0, value=82.0, step=1.0, key=f"{key_prefix}_asg"
        )
    with c2:
        internal = st.slider(
            "Internal Marks (out of 100)", min_value=30.0, max_value=100.0, value=80.0, step=1.0, key=f"{key_prefix}_int"
        )
        prev_sem = st.slider(
            "Previous Semester Marks (out of 100)", min_value=30.0, max_value=100.0, value=78.0, step=1.0, key=f"{key_prefix}_prev"
        )
        if include_extra_classification_inputs:
            sleep_hours = st.slider(
                "Sleep Hours (per night)", min_value=4.0, max_value=10.0, value=6.8, step=0.1, key=f"{key_prefix}_slp"
            )
        else:
            sleep_hours = 6.8

    if include_extra_classification_inputs:
        c3, c4 = st.columns(2)
        with c3:
            gender = st.selectbox("Gender", options=["Male", "Female"], key=f"{key_prefix}_gen")
        with c4:
            extracurricular = st.selectbox(
                "Extracurricular Activities", options=["Yes", "No"], key=f"{key_prefix}_ext"
            )
    else:
        gender = "Male"
        extracurricular = "Yes"

    return {
        "Attendance": attendance,
        "Study_Hours": study_hours,
        "Assignment_Score": assignment,
        "Internal_Marks": internal,
        "Previous_Semester_Marks": prev_sem,
        "Sleep_Hours": sleep_hours,
        "Gender": gender,
        "Extracurricular_Activities": extracurricular,
    }


def show_prediction_page(reg_bundle: dict, cls_artifacts, cls_metrics: dict):
    st.markdown(
        """
        <div class="academic-banner">
            <h1>🎓 Student Performance Analysis & Prediction</h1>
            <p>Preserved Multiple Linear Regression Marks Predictor + Separate Supervised Classification Predictor (1,000 Unique Student Records)</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    render_team_expander()

    st.markdown(
        """
        <div class="info-card">
            <strong>Two Distinct Prediction Tasks:</strong><br>
            • <strong>Regression Prediction (Module 11):</strong> Estimates a student's continuous <code>Final_Marks</code> (0–100) using Multiple Linear Regression.<br>
            • <strong>Classification Prediction (New Module):</strong> Predicts a student's discrete performance category (<em>Low Performance</em>, <em>Average Performance</em>, or <em>High Performance</em>) using a supervised classifier trained without <code>Final_Marks</code> leakage.
        </div>
        """,
        unsafe_allow_html=True,
    )

    pred_tab_reg, pred_tab_cls = st.tabs([
        "📈 Regression: Estimated Final_Marks",
        "🏷️ Classification: Predicted Performance Category",
    ])

    with pred_tab_reg:
        col1, col2 = st.columns([1.15, 1])
        with col1:
            st.subheader("🎛️ Enter Student Inputs (5 Regression Predictors)")
            reg_inputs = render_student_input_form("reg_only", include_extra_classification_inputs=False)

        with col2:
            st.subheader("🎯 Regression Prediction: Estimated Final_Marks")
            predicted_marks, impact_data = predict_final_marks(reg_bundle, reg_inputs)
            st.metric(label="Estimated Final Examination Marks", value=f"{predicted_marks:.2f} / 100")

            if predicted_marks >= 80:
                st.success("Estimated Standing: High Performance Range (>= 80)")
            elif predicted_marks >= 60:
                st.info("Estimated Standing: Average Performance Range (60.0 – 79.9)")
            elif predicted_marks >= 50:
                st.warning("Estimated Standing: Low Performance / Pass Range (50.0 – 59.9)")
            else:
                st.error("Estimated Standing: Low Performance / At Risk (< 50.0)")

            st.markdown("#### 📊 Live Feature Contribution (Multiple Linear Regression)")
            st.bar_chart(impact_data, height=220)

            pm = reg_bundle["predictor_metrics"]
            st.markdown("#### 🧪 Regression Test-Set Evaluation (N = 200)")
            m1, m2, m3 = st.columns(3)
            m1.metric("R² Score", f"{pm['r2']:.4f}")
            m2.metric("MAE", f"{pm['mae']:.3f}")
            m3.metric("RMSE", f"{pm['rmse']:.3f}")

    with pred_tab_cls:
        col_in, col_out = st.columns([1.15, 1])
        with col_in:
            st.subheader("🎛️ Enter Student Details (8 Classification Features)")
            cls_inputs = render_student_input_form("cls_pred", include_extra_classification_inputs=True)

        with col_out:
            st.subheader("🏷️ Classification Prediction: Performance Category")
            pred_category, probs = predict_single_student_category(cls_artifacts, cls_inputs)
            st.metric(label="Predicted Performance Category", value=pred_category)

            if pred_category == "High Performance":
                st.success(f"Predicted Category: **{pred_category}** (`Final_Marks >= 80`)")
            elif pred_category == "Average Performance":
                st.info(f"Predicted Category: **{pred_category}** (`Final_Marks 60.0 – 79.9`)")
            else:
                st.error(f"Predicted Category: **{pred_category}** (`Final_Marks < 60`) — Academic Mentoring Recommended")

            st.markdown("#### 📊 Predicted Class Probabilities")
            prob_display = {k: round(v * 100.0, 2) for k, v in probs.items()}
            st.bar_chart(prob_display, height=220)
            st.caption(
                f"Model: **{cls_artifacts.model_name}** | Test Accuracy: **{cls_metrics['accuracy']*100:.2f}%** | "
                f"Weighted F1: **{cls_metrics['f1_weighted']:.4f}**"
            )


def show_classification_analysis_page():
    st.markdown(
        """
        <div class="academic-banner">
            <h1>🏷️ Student Performance Classification Analysis</h1>
            <p>End-to-End Supervised Classification Pipeline on Actual Student Dataset (Low, Average & High Performance)</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    selected_model = st.selectbox(
        "Select Covered Classification Model (from Training Materials Days 3–4)",
        options=list(COVERED_CLASSIFIERS.keys()),
        index=0,
        help="Multinomial Logistic Regression (Day 3) achieved the highest 5-fold Stratified CV accuracy and is selected as the default primary classifier.",
    )
    artifacts, cm_details, metrics = get_classification_bundle(selected_model)
    model_spec = COVERED_CLASSIFIERS[selected_model]

    # 1. Classification Overview
    st.subheader("1. Classification Overview")
    total_records = len(artifacts.df_full)
    train_n = len(artifacts.X_train)
    test_n = len(artifacts.X_test)
    o1, o2, o3, o4 = st.columns(4)
    o1.metric("Total Unique Records", f"{total_records:,}")
    o2.metric("Training Set (80%)", f"{train_n:,}")
    o3.metric("Test Set (20%)", f"{test_n:,}")
    o4.metric("Input Features", f"{len(artifacts.X_train.columns)}")

    st.markdown(
        """
        - **Objective:** Classify each student into one of three academic performance categories derived from `Final_Marks`:
          - **Low Performance:** `Final_Marks < 60.0`
          - **Average Performance:** `60.0 <= Final_Marks < 80.0`
          - **High Performance:** `Final_Marks >= 80.0`
        - **Data Leakage Prevention:**
          1. Exact duplicates (`10` rows) are removed before splitting (`1,010 → 1,000` unique students) so identical students never appear in both train and test.
          2. `Final_Marks`, `Performance_Remark` (which encodes marks/attendance rules), and `Student_ID` are strictly excluded from input features.
          3. A stratified `80/20` train-test split (`stratify=y, random_state=42`) is performed **before** fitting median/mode `SimpleImputer`, `OneHotEncoder`, and `StandardScaler` inside a `ColumnTransformer` + `Pipeline`.
        """
    )

    st.divider()

    # 2. Performance Category Distribution
    st.subheader("2. Performance Category Distribution")
    dist_col1, dist_col2 = st.columns([1.2, 1])
    with dist_col1:
        fig_dist = plot_category_distribution(artifacts)
        st.pyplot(fig_dist, width="stretch")
    with dist_col2:
        counts = artifacts.category_counts
        train_counts = artifacts.y_train.value_counts().reindex(PERFORMANCE_LABELS).fillna(0).astype(int)
        test_counts = artifacts.y_test.value_counts().reindex(PERFORMANCE_LABELS).fillna(0).astype(int)
        dist_df = [
            {
                "Performance Category": lbl,
                "Mark Range": "< 60" if lbl == "Low Performance" else ("60.0 – 79.9" if lbl == "Average Performance" else ">= 80.0"),
                "Total Students": int(counts[lbl]),
                "Share (%)": f"{counts[lbl] / total_records * 100:.1f}%",
                "Train (80%)": int(train_counts[lbl]),
                "Test (20%)": int(test_counts[lbl]),
            }
            for lbl in PERFORMANCE_LABELS
        ]
        st.dataframe(dist_df, width="stretch", hide_index=True)
        st.info(
            "Notice the class distribution: **Average Performance** forms the majority (`75.9%`), while **Low Performance** (`10.3%`) "
            "and **High Performance** (`13.8%`) are smaller bands. Stratified splitting preserves these exact proportions across train and test sets."
        )

    st.divider()

    # 3. Classification Model Information
    st.subheader("3. Classification Model Information & Syllabus Alignment")
    st.markdown(
        f"""
        - **Active Classifier:** `{artifacts.model_name}`
        - **Training Material Reference:** `{model_spec['syllabus_ref']}`
        - **How It Works:** {model_spec['description']}
        - **Additional Evaluation Extensions (Clearly Identified):** While Days 3–4 of your training materials cover Logistic Regression, Decision Trees, Random Forests, KNN, `accuracy_score`, and `confusion_matrix` (deferring full Confusion Matrix unpacking to Day 6), the **Seaborn Confusion Matrix heatmap**, **multiclass `classification_report`**, and **Weighted/Macro Precision, Recall, and F1-score tables** below are included as structured evaluation extensions built directly on `scikit-learn`.
        """
    )
    st.markdown("**5-Fold Stratified Cross-Validation Comparison (Training Set Only, N = 800):**")
    st.dataframe(get_cv_comparison_table(), width="stretch", hide_index=True)

    st.divider()

    # 4. Confusion Matrix
    st.subheader("4. Confusion Matrix (Test Set, N = 200)")
    cm_col1, cm_col2 = st.columns([1.25, 1])
    with cm_col1:
        fig_cm = plot_confusion_matrix_heatmap(artifacts, cm_details)
        st.pyplot(fig_cm, width="stretch")
    with cm_col2:
        c_m1, c_m2, c_m3 = st.columns(3)
        c_m1.metric("Test Samples", cm_details["total_test"])
        c_m2.metric("Correct Predictions", cm_details["correct_predictions"])
        c_m3.metric("Incorrect Predictions", cm_details["incorrect_predictions"])

        st.markdown("**Per-Class Prediction Breakdown:**")
        st.dataframe(cm_details["per_class_breakdown"], width="stretch", hide_index=True)

        st.markdown(
            """
            **How to Interpret the Confusion Matrix:**
            - **Rows** show each student's **Actual** performance category; **Columns** show the model's **Predicted** category.
            - **Diagonal cells** (top-left to bottom-right) are **correct predictions** (`True Positives` for each class).
            - **Off-diagonal cells** are **incorrect predictions** (misclassifications into another performance tier).
            - Check whether errors happen only between adjacent bands (e.g., *Low ↔ Average* or *Average ↔ High*) versus severe jumps (*Low ↔ High*).
            """
        )

    st.divider()

    # 5. Performance Metrics
    st.subheader("5. Classification Performance Metrics")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Accuracy", f"{metrics['accuracy']*100:.2f}%")
    k2.metric("Precision (Weighted)", f"{metrics['precision_weighted']*100:.2f}%")
    k3.metric("Recall (Weighted)", f"{metrics['recall_weighted']*100:.2f}%")
    k4.metric("F1-Score (Weighted)", f"{metrics['f1_weighted']*100:.2f}%")

    st.markdown(
        """
        > **Multiclass Averaging Method:** Because the three classes have unequal sizes in the test set (`21` Low, `152` Average, `27` High),
        > **Weighted Average** weights each class metric by its test-set support so the overall score reflects real dataset proportions,
        > while **Macro Average** computes an unweighted mean across all three classes to highlight performance on minority tiers equally.
        """
    )

    met_tab1, met_tab2 = st.tabs(["📋 Metrics Summary & Explanations", "📑 Detailed Classification Report"])
    with met_tab1:
        st.dataframe(metrics["summary_table"], width="stretch", hide_index=True)
    with met_tab2:
        st.dataframe(metrics["classification_report_df"], width="stretch", hide_index=True)

    st.divider()

    # 6. Actual vs Predicted Results
    st.subheader("6. Actual vs. Predicted Results (Test Set)")
    filter_col1, filter_col2 = st.columns(2)
    with filter_col1:
        status_filter = st.selectbox("Filter by Prediction Status", ["All (200)", "Correct Only", "Incorrect Only"])
    with filter_col2:
        actual_filter = st.selectbox("Filter by Actual Category", ["All Categories"] + PERFORMANCE_LABELS)

    df_res = artifacts.results_table.copy()
    if status_filter == "Correct Only":
        df_res = df_res[df_res["Prediction_Status"] == "Correct"]
    elif status_filter == "Incorrect Only":
        df_res = df_res[df_res["Prediction_Status"] == "Incorrect"]
    if actual_filter != "All Categories":
        df_res = df_res[df_res["Actual_Category"] == actual_filter]

    st.caption(f"Showing **{len(df_res)}** of **{len(artifacts.results_table)}** test students.")
    st.dataframe(df_res, width="stretch", hide_index=True)

    st.divider()

    # 7. Individual Student Classification
    st.subheader("7. Individual Student Classification")
    ind_col1, ind_col2 = st.columns([1.15, 1])
    with ind_col1:
        ind_inputs = render_student_input_form("cls_analysis_ind", include_extra_classification_inputs=True)
    with ind_col2:
        pred_cat, ind_probs = predict_single_student_category(artifacts, ind_inputs)
        st.metric("Predicted Performance Category", pred_cat)
        if pred_cat == "High Performance":
            st.success("High Performance (`Final_Marks >= 80` tier)")
        elif pred_cat == "Average Performance":
            st.info("Average Performance (`60.0 – 79.9` tier)")
        else:
            st.error("Low Performance (`< 60` tier) — Recommend academic mentoring")

        st.markdown("**Class Probability Breakdown (%)**")
        st.bar_chart({k: round(v * 100.0, 2) for k, v in ind_probs.items()}, height=210)


def show_regression_modules_page(reg_bundle: dict):
    st.markdown(
        """
        <div class="academic-banner">
            <h1>📈 Preserved Regression & Statistical Analysis Modules (1–10)</h1>
            <p>All original mathematical, statistical, linear algebra, gradient descent, and regression modules computed from the actual dataset</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tabs = st.tabs([
        "1. Preprocessing",
        "2. Descriptive Stats",
        "3. Inferential Stats",
        "4. Probability & LLN",
        "5. Correlation",
        "6–7. SLR & MLR",
        "8. Linear Algebra",
        "9. Gradient Descent",
        "10. Model Evaluation",
    ])

    with tabs[0]:
        st.subheader("Module 1 — Data Preprocessing")
        ps = reg_bundle["prep_summary"]
        p1, p2, p3, p4 = st.columns(4)
        p1.metric("Raw Rows", ps["raw_rows"])
        p2.metric("Duplicates Removed", ps["duplicate_rows"])
        p3.metric("Cleaned Rows", ps["clean_rows"])
        p4.metric("Missing Values Imputed", ps["total_missing"])
        st.write("**Missing Values by Column (Before Median Imputation):**", ps["missing_by_col"])
        st.write("**Numerical Columns:**", ", ".join(ps["numerical_cols"]))
        st.write("**Categorical Columns:**", ", ".join(ps["categorical_cols"]))
        st.dataframe(reg_bundle["df_clean"].head(10), width="stretch", hide_index=True)

    with tabs[1]:
        st.subheader("Module 2 — Descriptive Statistics & Sampling")
        st.dataframe(reg_bundle["desc_stats"], width="stretch")
        st.markdown("**Sampling Techniques Comparison (Final_Marks Mean):**")
        st.dataframe(reg_bundle["sampling_summary"], width="stretch", hide_index=True)
        st.image("plots/marks_distribution.png", width="stretch")

    with tabs[2]:
        st.subheader("Module 3 — Inferential Statistics (Two-Sample T-Test)")
        ts = reg_bundle["ttest_summary"]
        t1, t2, t3, t4 = st.columns(4)
        t1.metric(f"Extracurricular = Yes (n={ts['n_yes']})", f"{ts['mean_yes']:.2f}")
        t2.metric(f"Extracurricular = No (n={ts['n_no']})", f"{ts['mean_no']:.2f}")
        t3.metric("t-statistic", f"{ts['t_stat']:.4f}")
        t4.metric("p-value", f"{ts['p_value']:.4f}")
        if ts["significant"]:
            st.success("Decision (alpha = 0.05): Reject H₀ — Statistically significant difference in Final_Marks.")
        else:
            st.info("Decision (alpha = 0.05): Fail to Reject H₀ — No statistically significant difference.")

    with tabs[3]:
        st.subheader("Module 4 — Probability Analysis & Law of Large Numbers")
        pr = reg_bundle["prob_summary"]
        pr1, pr2, pr3, pr4 = st.columns(4)
        pr1.metric("P(Final_Marks > 80)", f"{pr['p_marks_gt_80']:.4f}")
        pr2.metric("P(Attendance > 75%)", f"{pr['p_att_gt_75']:.4f}")
        pr3.metric("P(Marks > 80 | Att > 75%)", f"{pr['p_marks_given_att']:.4f}")
        pr4.metric("Bayes P(Att > 75% | Marks > 80)", f"{pr['p_att_given_marks']:.4f}")
        st.image("plots/law_of_large_numbers.png", width="stretch")

    with tabs[4]:
        st.subheader("Module 5 — Correlation Analysis (Pearson & Spearman)")
        c1, c2 = st.columns([1.25, 1])
        with c1:
            st.image("plots/correlation_heatmap.png", width="stretch")
        with c2:
            st.markdown("**Ranked Correlations with `Final_Marks`**")
            st.dataframe(reg_bundle["corr_ranked"], width="stretch")

    with tabs[5]:
        st.subheader("Modules 6 & 7 — Simple & Multiple Linear Regression")
        slr = reg_bundle["slr"]
        mlr = reg_bundle["mlr"]
        st.markdown(
            f"- **Module 6 (Simple Linear Regression: Attendance → Final_Marks):** "
            f"`Final_Marks = {slr.intercept_:.4f} + {slr.coef_[0]:.4f} * Attendance`"
        )
        coef_terms = " + ".join(f"{c:.4f}*{f}" for f, c in zip(REGRESSION_FEATURES, mlr.coef_))
        st.markdown(
            f"- **Module 7 (Multiple Linear Regression: 5 Predictors → Final_Marks):** "
            f"`Final_Marks = {mlr.intercept_:.4f} + {coef_terms}`"
        )
        st.dataframe(reg_bundle["reg_comparison"], width="stretch", hide_index=True)

    with tabs[6]:
        st.subheader("Module 8 — Linear Algebra (Vectors & Normal Equation)")
        la = reg_bundle["linalg_summary"]
        st.write("**Student 1 Feature Vector (`v1`):**", la["v1"])
        st.write("**Student 2 Feature Vector (`v2`):**", la["v2"])
        st.write("**Vector Addition (`v1 + v2`):**", la["v_add"])
        st.write("**Dot Product (`v1 · v2`):**", la["dot_product"])
        st.markdown("**Normal Equation $\\theta = (X^T X)^{-1} X^T y$ vs. Scikit-Learn Weights:**")
        st.dataframe(la["weights_comparison"], width="stretch", hide_index=True)

    with tabs[7]:
        st.subheader("Module 9 — Calculus & Batch Gradient Descent")
        gd = reg_bundle["gd_summary"]
        g1, g2, g3, g4 = st.columns(4)
        g1.metric("Epochs", gd["epochs"])
        g2.metric("Learning Rate", gd["learning_rate"])
        g3.metric("Initial Cost J(θ)", gd["initial_cost"])
        g4.metric("Final Cost J(θ)", gd["final_cost"])
        st.image("plots/gradient_descent_cost.png", width="stretch")

    with tabs[8]:
        st.subheader("Module 10 — Regression Model Evaluation & Residual Analysis")
        rs = reg_bundle["residual_summary"]
        r1, r2, r3 = st.columns(3)
        r1.metric("Mean Residual", f"{rs['mean_residual']:.4f}")
        r2.metric("Overestimated Test Cases", f"{rs['overestimated']} / {rs['total_test']}")
        r3.metric("Underestimated Test Cases", f"{rs['underestimated']} / {rs['total_test']}")
        st.dataframe(reg_bundle["reg_comparison"], width="stretch", hide_index=True)
        st.image("plots/actual_vs_predicted_residuals.png", width="stretch")


def main():
    reg_bundle = get_regression_bundle()
    primary_cls_artifacts, _, primary_cls_metrics = get_classification_bundle(PRIMARY_MODEL_NAME)

    with st.sidebar:
        st.header("📚 Navigation")
        page = st.radio(
            "Select Module",
            options=[
                "Student Marks & Category Prediction",
                "Classification Analysis",
                "Regression & Statistical Modules (1–10)",
            ],
            index=0,
        )
        st.divider()
        st.caption(
            "**Dataset:** `student_performance_1000.csv`\n\n"
            "**Records:** 1,000 unique students (800 train / 200 test)\n\n"
            "**Preserved Modules:** 1–11\n\n"
            "**Added Module:** Student Performance Classification"
        )

    if page == "Student Marks & Category Prediction":
        show_prediction_page(reg_bundle, primary_cls_artifacts, primary_cls_metrics)
    elif page == "Classification Analysis":
        show_classification_analysis_page()
    else:
        show_regression_modules_page(reg_bundle)


if __name__ == "__main__":
    main()
