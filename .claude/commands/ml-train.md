# ML Train

Train a machine learning model on a dataset.

## Usage
```
/ml-train <file_path> --target <column> [--task <classification|regression>] [--model <model_type>]
```

## Instructions

When this command is invoked:

1. **Load and prepare the data**:
   - Read the dataset
   - Identify feature columns and target column
   - Handle missing values
   - Encode categorical variables
   - Scale numeric features

2. **Split the data** into training and test sets (80/20 by default)

3. **Train the model**:
   - For classification: Logistic Regression, Random Forest, Gradient Boosting
   - For regression: Linear Regression, Random Forest, Gradient Boosting

4. **Evaluate the model**:
   - Classification metrics: Accuracy, Precision, Recall, F1, ROC-AUC
   - Regression metrics: MSE, RMSE, MAE, R2
   - Feature importance analysis
   - Cross-validation results

5. **Provide model insights**:
   - Most important features
   - Model performance summary
   - Recommendations for improvement

## Examples

```
# Classification task
/ml-train ./data/customers.csv --target churn --task classification

# Regression task
/ml-train ./data/housing.csv --target price --task regression --model random_forest
```

## Available Models

**Classification:**
- logistic_regression
- decision_tree
- random_forest
- gradient_boosting
- svm
- knn

**Regression:**
- linear_regression
- ridge
- lasso
- decision_tree
- random_forest
- gradient_boosting
