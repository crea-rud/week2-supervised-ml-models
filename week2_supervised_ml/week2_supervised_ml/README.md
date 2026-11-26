# Week 2 Project – Supervised Machine Learning Models with Scikit-learn

**Internship:** AI Pioneers Internship (Machine Learning) – Yuva Intern
**Task:** Build Regression and Classification models with Scikit-learn and compare their performance with evaluation metrics.

## ⚠️ Dataset disclosure
The data is the **SYNTHETIC (computer-generated)** student-performance dataset created and cleaned in Week 1
(`data/cleaned_dataset.csv`, copied from the Week 1 project: https://github.com/crea-rud/week1-ml-preprocessing).
It is **not real data**.
- Regression target: `final_score`.
- Classification target `passed` is **derived**: `passed = 1` if `final_score >= 60`, else `0`. The pass mark is an assumption for this exercise.
- The synthetic scores were built mostly from straight-line relationships plus noise, so results show how the algorithms recover this synthetic pattern. They are **not** findings about real students and do **not** prove one algorithm is better than another in general.

## Models
| Task | Models | Baseline |
|---|---|---|
| Regression | Linear Regression, Decision Tree, Random Forest, KNN | Predict the mean |
| Classification | Logistic Regression, Decision Tree, Random Forest, KNN | Predict the most common class |

Metrics: MAE, RMSE, R² (regression); accuracy, precision, recall, F1 and confusion matrices (classification);
5-fold cross-validation on the training data; train-vs-test comparison to check overfitting.

## Folder structure
```
week2_supervised_ml/
├── README.md
├── requirements.txt
├── data/
│   └── cleaned_dataset.csv          # cleaned synthetic data from Week 1 (492 rows)
├── notebooks/
│   └── week2_supervised_models.ipynb  # main notebook (code, explanations, outputs, 10 charts)
├── figures/                         # fig01 ... fig10 saved by the notebook
├── outputs/
│   ├── regression_results.csv
│   ├── classification_results.csv
│   ├── test_predictions.csv         # actual and predicted values for each test student
│   └── report_stats.json            # numbers used in the report
└── report/
    ├── Week2_Project_Report.docx
    └── Week2_Project_Report.pdf
```

## Dependencies
Python 3.9 or newer.
```
pip install -r requirements.txt
```
Tested with Python 3.12, NumPy 2.5, Pandas 3.0, Matplotlib 3.11, Seaborn 0.13 and scikit-learn 1.9.

## How to run
1. Open a terminal in the project folder.
2. `pip install -r requirements.txt`
3. `jupyter notebook`, then open `notebooks/week2_supervised_models.ipynb` (the notebook uses relative paths, so open it from inside the `notebooks/` folder).
4. Choose **Kernel → Restart & Run All**. Every random step uses `random_state = 42`, so the numbers are reproducible.

## What the notebook does
1. Loads the cleaned data and creates the two targets
2. Encodes features and makes one 80/20 train/test split (stratified on the classification target)
3. Trains, predicts and evaluates the regression models, with charts (comparison, actual vs predicted, residuals, feature importance)
4. Trains, predicts and evaluates the classification models, with charts (confusion matrices, metric comparison, decision tree, KNN k selection)
5. Checks overfitting (train vs test) and writes a generated comparison summary
6. Saves result tables and runs automatic checks

## Limitations
- Synthetic data; linear relationships are built in, which favours linear models.
- Small test set (99 rows): differences of a few percentage points can be noise.
- Only `k` for KNN was explored; other hyperparameters were not tuned.
