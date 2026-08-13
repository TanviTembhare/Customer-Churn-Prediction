# Customer Churn Prediction

## Project Overview

This project develops a Machine Learning solution to predict customer churn
for a telecommunications business.

The project covers the complete Machine Learning workflow, including data
understanding, data validation, exploratory data analysis, feature engineering,
data preprocessing, model development, model evaluation, hyperparameter
tuning, prediction, and deployment using Streamlit.

## Objective

The objective of this project is to predict whether a customer is likely to
churn.

The prediction can help a telecommunications business identify customers who
may be at risk of leaving and support customer retention strategies.

## Dataset

The project uses a telecommunications customer churn dataset containing
customer account information, service information, usage behaviour, charges,
customer service interactions, and churn information.

The target variable is:

- `Churn` — indicates whether the customer churned.

The dataset contains 3,333 customer records and 20 original variables.

## Project Workflow

The project follows an end-to-end Machine Learning workflow:

1. Data loading and reconstruction
2. Dataset structure verification
3. Missing-value analysis
4. Duplicate-record analysis
5. Descriptive statistics
6. Exploratory Data Analysis
7. Feature engineering
8. Train-test splitting
9. Data preprocessing
10. Machine Learning model development
11. Model evaluation
12. Hyperparameter tuning
13. Final model selection
14. Model saving
15. Saved-model testing
16. Customer churn prediction
17. Streamlit application development
18. Deployment validation

## Feature Engineering

The project creates the following engineered features:

- `Total minutes`
- `Total calls`
- `Total charge`
- `High service calls`

These features summarize customer usage and service interaction behaviour.

The same feature-engineering logic is applied during both model development
and prediction in the Streamlit application.

## Machine Learning Models

The following classification models were developed and evaluated:

1. Logistic Regression
2. Random Forest
3. Tuned Random Forest

Hyperparameter tuning was performed using `GridSearchCV` to improve the
Random Forest model.

## Final Model

The final selected model is the **Tuned Random Forest**.

Final model performance:

| Metric | Score |
|---|---:|
| Accuracy | 95.65% |
| Precision | 95.95% |
| Recall | 73.20% |
| F1-Score | 83.04% |
| ROC-AUC | 90.24% |

Multiple evaluation metrics are used because customer churn prediction should
not be evaluated using accuracy alone.

## Model and Preprocessing Files

The trained Machine Learning model is saved as:

```text
customer_churn_model.pkl
```

The preprocessing pipeline is saved as:

```text
customer_churn_preprocessor.pkl
```

Both files are required by the Streamlit application.

Saving the preprocessing pipeline ensures that new customer data is
transformed consistently with the data used during model training.

## Streamlit Application

The project includes an interactive Streamlit application.

The application allows users to enter customer information and receive:

- Customer churn prediction
- Churn probability
- Prediction interpretation
- Basic customer-retention recommendation

The Streamlit application is contained in:

```text
app.py
```

The application loads the saved Tuned Random Forest model and preprocessing
pipeline and applies the same feature-engineering workflow used during model
development.

## Project Structure

```text
Customer-Churn-Prediction/
│
├── README.md
├── Customer_Churn_Business.ipynb
├── app.py
├── customer_churn_model.pkl
├── customer_churn_preprocessor.pkl
├── requirements.txt
├── .gitignore
└── telecom_churn.csv
```

## Installation

Clone the repository:

```bash
git clone https://github.com/YOUR_USERNAME/Customer-Churn-Prediction.git
```

Move into the project directory:

```bash
cd Customer-Churn-Prediction
```

Install the required Python packages:

```bash
pip install -r requirements.txt
```

## Run the Streamlit Application

Run the following command:

```bash
streamlit run app.py
```

The Streamlit application will open in your web browser.

## Run the Jupyter Notebook

Open:

```text
Customer_Churn_Business.ipynb
```

using Jupyter Notebook, JupyterLab, or another compatible notebook
environment.

The notebook contains the complete Machine Learning workflow, including data
analysis, feature engineering, model development, evaluation, model saving,
prediction testing, and deployment preparation.

## Required Deployment Files

The Streamlit application requires these files to be available in the same
project directory:

```text
app.py
customer_churn_model.pkl
customer_churn_preprocessor.pkl
```

The notebook includes validation checks to confirm that the model,
preprocessing pipeline, and Streamlit application files are available.

## Project Outcome

This project provides an end-to-end customer churn prediction solution,
covering:

- Data analysis
- Data preprocessing
- Feature engineering
- Machine Learning
- Hyperparameter tuning
- Model evaluation
- Customer churn prediction
- Business interpretation
- Streamlit deployment

The final solution demonstrates how a Machine Learning model can be developed,
evaluated, saved, and converted into an interactive application for customer
churn prediction.