# Student Academic Performance Analysis, Classification and Prediction

## Project Objective

Analyze multiple academic and behavioral factors influencing student performance across **1,000 unique student records**, preserve all statistical, mathematical, and regression modules (`scikit-learn` & `NumPy`), and extend the application with a leakage-free **Student Performance Classification** module (`Low Performance`, `Average Performance`, `High Performance`) integrated into an interactive Streamlit dashboard.

## Repository Structure

- `app.py` — Multi-module Streamlit web dashboard (**Student Marks & Category Prediction**, **Classification Analysis**, and **Regression & Statistical Modules 1–10**)
- `src/` — Modular Python implementation:
  - `src/data_utils.py` — Dataset loading, deduplication (`1,010 → 1,000`), feature definitions, and performance category mapping
  - `src/regression_module.py` — Preserved Modules 1–11 (preprocessing, statistics, probability, correlation, SLR, MLR, linear algebra, gradient descent, evaluation, and marks prediction)
  - `src/classification_module.py` — Leakage-free `ColumnTransformer` + `Pipeline`, 5-fold Stratified CV comparison, Confusion Matrix heatmap, Precision/Recall/F1, Classification Report, and individual category prediction
- `dataset/student_performance_1000.csv` — 1,000-record dataset (`1,010` raw rows before cleaning; `15` missing numerical values)
- `notebooks/Student_Performance_Analysis.ipynb` — Original executable Jupyter Notebook covering Tasks 1–8
- `plots/` — High-resolution visualizations for marks distribution, Law of Large Numbers, correlation, gradient descent, residuals, classification category distribution, and confusion matrix
- `requirements.txt` — Python dependencies (`streamlit`, `pandas`, `numpy`, `matplotlib`, `seaborn`, `scipy`, `scikit-learn`)

## Project Implementation Workflow (Preserved Tasks 1–8 + Classification Extension)

1. **Task 1 — Data Preprocessing:** Removed `10` duplicate records (`1,010 → 1,000`), imputed `15` missing numerical values (`5` each in `Attendance`, `Study_Hours`, `Sleep_Hours`) using column medians, and classified numerical vs. categorical variables.
2. **Task 2 — Descriptive & Inferential Statistics:** Computed mean, median, mode, variance, and standard deviation; executed random, systematic, and stratified sampling; conducted an independent two-sample t-test comparing extracurricular participation groups (`t = 2.7953`, `p = 0.0053`, significant at $\alpha = 0.05$).
3. **Task 3 — Probability Analysis:** Calculated $P(\text{Final Marks} > 80) = 0.1350$, conditional probability $P(\text{Marks} > 80 \mid \text{Attendance} > 75\%) = 0.1586$, Bayes' theorem, and demonstrated the Law of Large Numbers convergence.
4. **Task 4 — Correlation Analysis:** Generated Pearson and Spearman correlation matrices identifying `Internal_Marks`, `Previous_Semester_Marks`, and `Study_Hours` as the strongest predictors of final marks.
5. **Task 5 — Regression Analysis:** Developed and compared Simple Linear Regression (`Attendance` only: $R^2 = 0.1620$, MAE = `6.075`, RMSE = `7.525`) against Multiple Linear Regression (`5` predictors: $R^2 = 0.8068$, MAE = `2.877`, RMSE = `3.613`).
6. **Task 6 — Linear Algebra (NumPy):** Implemented vector addition, dot products, and solved the Normal Equation $\theta = (X^T X)^{-1} X^T y$ analytically, matching `scikit-learn` weights.
7. **Task 7 — Calculus & Optimization:** Derived partial derivatives of the Mean Squared Error cost function $J(\theta)$ and implemented Batch Gradient Descent over `300` epochs (`2534.1 → 6.89`).
8. **Task 8 — Model Evaluation & Residual Analysis:** Evaluated MAE (`2.877`), MSE (`13.054`), RMSE (`3.613`), and $R^2$ (`0.8068`); confirmed unbiased predictions (Mean Residual = `0.1502`; `100` overestimated vs. `100` underestimated test cases).
9. **Classification Extension — Student Performance Classification:** Derived three performance tiers from `Final_Marks` (`Low Performance < 60.0`, `Average Performance 60.0–79.9`, `High Performance >= 80.0`), prevented target leakage (excluding `Student_ID`, `Final_Marks`, and `Performance_Remark`; stratified `80/20` split before preprocessing inside a `Pipeline`), compared all covered Day 3–4 classifiers via 5-fold Stratified CV, and evaluated the primary **Multinomial Logistic Regression** model with a Confusion Matrix heatmap, Accuracy, Weighted/Macro Precision, Recall, F1-score, and full Classification Report.

---

## Project Output Summary (Calculated from Actual Dataset)

### A. Regression Model Comparison (Test Set, N = 200)

| Model | MAE | MSE | RMSE | $R^2$ Score |
| :--- | :---: | :---: | :---: | :---: |
| Simple Linear Regression (`Attendance`) | `6.075` | `56.622` | `7.525` | `0.1620` |
| Multiple Linear Regression (`5` Features) | `2.877` | `13.054` | `3.613` | `0.8068` |

### B. Classification Category Distribution (`N = 1,000` Unique Students)

| Performance Category | `Final_Marks` Range | Total Students | Share | Train (`80%`) | Test (`20%`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Low Performance** | `< 60.0` | `103` | `10.3%` | `82` | `21` |
| **Average Performance** | `60.0 – 79.9` | `759` | `75.9%` | `607` | `152` |
| **High Performance** | `>= 80.0` | `138` | `13.8%` | `111` | `27` |

### C. 5-Fold Stratified Cross-Validation Comparison (Training Set, N = 800)

| Classifier (From Training Materials) | CV Accuracy (Mean ± Std) | CV Weighted F1 |
| :--- | :---: | :---: |
| **Multinomial Logistic Regression (Day 3)** *(Primary)* | `0.8587 ± 0.0258` | `0.8549` |
| **Random Forest Classifier (Day 4)** | `0.8575 ± 0.0207` | `0.8496` |
| **k-Nearest Neighbours (Day 4)** | `0.8400 ± 0.0267` | `0.8287` |
| **Decision Tree Classifier (Day 4)** | `0.8213 ± 0.0249` | `0.8133` |

### D. Classification Test-Set Metrics & Report (`N = 200`, Multinomial Logistic Regression)

- **Overall Accuracy:** `87.00%` (`174` correct predictions, `26` incorrect predictions; `0` Low↔High misclassifications)
- **Weighted Average** *(accounts for class support)*: Precision = `86.64%`, Recall = `87.00%`, F1-Score = `86.35%`
- **Macro Average** *(equal weight across all 3 classes)*: Precision = `84.39%`, Recall = `72.54%`, F1-Score = `77.35%`

| Category / Average | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| **Low Performance** | `0.9333` | `0.6667` | `0.7778` | `21` |
| **Average Performance** | `0.8841` | `0.9539` | `0.9177` | `152` |
| **High Performance** | `0.7143` | `0.5556` | `0.6250` | `27` |
| **Macro Avg** | `0.8439` | `0.7254` | `0.7735` | `200` |
| **Weighted Avg** | `0.8664` | `0.8700` | `0.8635` | `200` |

---

## Visual Results

### 1. Final Marks Distribution

![Marks Distribution](plots/marks_distribution.png)

### 2. Law of Large Numbers Convergence

![Law of Large Numbers](plots/law_of_large_numbers.png)

### 3. Pearson Correlation Matrix

![Correlation Heatmap](plots/correlation_heatmap.png)

### 4. Gradient Descent Cost Function Convergence

![Gradient Descent](plots/gradient_descent_cost.png)

### 5. Actual vs. Predicted Marks & Residual Analysis

![Actual vs Predicted Residuals](plots/actual_vs_predicted_residuals.png)

### 6. Student Performance Category Distribution (Classification)

![Classification Category Distribution](plots/classification_category_distribution.png)

### 7. Classification Confusion Matrix (Test Set, N = 200)

![Classification Confusion Matrix](plots/classification_confusion_matrix.png)

---

## Run Locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Team Members

| Member       | Name             | Register Number |
| :----------- | :--------------- | :-------------- |
| **Member 1** | Ahmed Shariff.A  | 311824102302    |
| **Member 2** | Mohamed Sahith   | 311824102039    |
| **Member 3** | Mohammed Riyaz   | 311824102045    |
| **Member 4** | Ahamed Shariff.K | 311824102006    |
