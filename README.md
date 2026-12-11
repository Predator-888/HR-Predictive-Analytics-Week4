# Week 4: HR Metrics & Predictive Analytics

## Project Overview

This project focuses on applying machine learning techniques to predict employee attrition using HR data. The objective is to understand how employee-related factors can be used to identify potential attrition patterns and support HR decision-making.

A simulated HR dataset prepared and cleaned during Week 1 was used for this project. Two classification algorithms, Logistic Regression and Decision Tree, were trained, tuned, and evaluated.

## Objectives

- Develop a machine learning model to predict employee attrition.
- Prepare HR data for predictive modeling.
- Apply Logistic Regression and Decision Tree algorithms.
- Split data into training and testing sets.
- Tune model parameters using cross-validation.
- Evaluate model performance using classification metrics.
- Visualize model performance using confusion matrices and ROC curves.
- Save the trained model for future use.

## Dataset Description

The project uses a simulated HR employee dataset.

| Dataset Information | Details |
|---|---|
| Total records | 499 |
| Total columns | 33 |
| Employees who stayed | 429 |
| Employees who left | 70 |
| Attrition proportion | 14.03% |
| Target variable | Attrition |

### Important Features

The dataset includes employee information such as:

- Age
- Department
- Business Travel
- Education
- Gender
- Job Role
- Job Satisfaction
- Monthly Income
- OverTime
- Performance Rating
- Years at Company
- Work-Life Balance

**Target variable:** `Attrition`

- `Yes` = Employee left the organization.
- `No` = Employee stayed in the organization.

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Joblib

## Data Preprocessing

The following preprocessing steps were performed:

1. Loaded the cleaned HR dataset using Pandas.
2. Converted the attrition target into binary values.
3. Removed employee identifiers and target-derived variables to prevent data leakage.
4. Removed constant columns.
5. Identified numerical and categorical features.
6. Handled missing numerical values using median imputation.
7. Handled missing categorical values using mode imputation.
8. Applied StandardScaler to numerical features.
9. Applied OneHotEncoder to categorical features.
10. Used machine learning pipelines to keep preprocessing consistent.

## Model Development

Two machine learning algorithms were implemented.

### 1. Logistic Regression

Logistic Regression was used as a baseline classification model to estimate the probability of employee attrition.

Best parameter:

- C = 0.01

Cross-validation ROC-AUC: 0.5422

### 2. Decision Tree Classifier

A Decision Tree classifier was used to identify possible patterns and non-linear relationships in the HR dataset.

Best parameters:

- Maximum depth = 2
- Minimum samples per leaf = 2
- Minimum samples for split = 2

Cross-validation ROC-AUC: 0.6132

## Training and Testing

The dataset was divided using stratified sampling.

- Training data: 80% (399 records)
- Testing data: 20% (100 records)
- Random state: 42
- Cross-validation: 5-fold StratifiedKFold

Stratified sampling was used to maintain the distribution of attrition and non-attrition cases across the training and testing datasets.

## Model Evaluation Results

Both models were evaluated using accuracy, balanced accuracy, precision, recall, F1-score, ROC-AUC, and PR-AUC.

| Evaluation Metric | Logistic Regression | Decision Tree |
|---|---:|---:|
| Accuracy | 51.00% | **73.00%** |
| Balanced Accuracy | 44.60% | **60.40%** |
| Precision | 11.10% | **24.00%** |
| Recall | 35.70% | **42.90%** |
| F1-score | 16.90% | **30.80%** |
| ROC-AUC | 0.478 | **0.544** |
| PR-AUC | 0.147 | **0.179** |

### Selected Model

The Decision Tree model performed better than Logistic Regression across the reported test metrics.

Its five-fold cross-validation ROC-AUC was also higher at 0.6132, compared with 0.5422 for Logistic Regression.

The Decision Tree correctly identified 6 out of 14 employees who left in the test dataset.

Although it performed better, its ability to predict attrition remains limited.

## Model Evaluation Visualizations

The project generates the following visualizations:

1. **Confusion Matrix:** Shows correct and incorrect employee attrition predictions.
2. **ROC Curve:** Compares the classification performance of both models.
3. **Precision-Recall Curve:** Shows the relationship between precision and recall, particularly useful for an imbalanced dataset.

## Project Structure

```text
HR-Predictive-Analytics-Week4/
│
├── week1_hr_cleaned_dataset.csv
├── week4_attrition_prediction.py
├── requirements.txt
├── README.md
├── attrition_prediction_model.joblib
│
└── outputs/
    ├── confusion_matrix.png
    ├── roc_curve.png
    ├── precision_recall_curve.png
    ├── model_comparison.csv
    ├── classification_report.txt
    └── test_set_predictions.csv
```

## Installation and Execution

### Step 1: Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### Step 2: Navigate to the Project Folder

```bash
cd HR-Predictive-Analytics-Week4
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Run the Python Script

```bash
python week4_attrition_prediction.py
```

After successful execution, the model evaluation results and visualizations will be generated in the `outputs` folder.

## Key Findings

- The Decision Tree performed better than Logistic Regression on the test dataset.
- The Decision Tree achieved 73% accuracy.
- The Decision Tree achieved a recall of 42.9% for employees who left.
- The Decision Tree achieved a test ROC-AUC of 0.544.
- The Decision Tree had a higher cross-validation ROC-AUC than Logistic Regression.
- Both models showed limited predictive performance for employee attrition.

## HR Recommendations

Based on the project findings:

1. Monitor employee workload and overtime patterns.
2. Review employee satisfaction and engagement.
3. Analyze attrition trends across departments and job roles.
4. Conduct exit interviews to understand employee turnover.
5. Use predictive analytics as a supporting tool for HR planning.
6. Validate predictive models using larger and representative real-world HR datasets.

Predictions should not be used as the sole basis for employee-related decisions.

## Limitations

- The dataset is simulated and does not represent actual organizational employees.
- The dataset contains only 499 records.
- Only 70 employees belong to the attrition class.
- The test dataset contains just 14 attrition cases.
- The models have limited predictive performance.
- The results cannot be generalized to real organizations without further validation.

## Conclusion

This project demonstrated the application of machine learning techniques to an HR analytics problem.

Logistic Regression and Decision Tree models were developed and evaluated using Python and Scikit-learn. Model performance was compared using multiple evaluation metrics and visualizations.

The project provided practical experience in data preprocessing, model training, hyperparameter tuning, cross-validation, and predictive model evaluation.

The findings demonstrate how machine learning can support HR analytics while highlighting the importance of data quality, model validation, and responsible interpretation.

## Author

HR Data Analytics Internship – Week 4

**Project:** HR Metrics & Predictive Analytics  
**Domain:** Human Resources Analytics  
**Task:** Employee Attrition Prediction
