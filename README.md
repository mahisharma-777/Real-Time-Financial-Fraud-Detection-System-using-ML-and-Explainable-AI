# Real-Time Financial Fraud Detection System using Machine Learning and Explainable AI

> **Beginner-friendly project report \| GitHub README**

## 1. Project Overview

The **Financial Fraud Detection System** is a machine learning project
that helps identify suspicious financial transactions.

In simple words, the model checks transaction details and predicts
whether a transaction is:

-   **Legitimate (Not Fraud):** A normal transaction.
-   **Fraudulent:** A suspicious transaction that may involve fraud.

The system can also show a fraud probability and use Explainable AI
(XAI) to help users understand which factors influenced a prediction.

## 2. Problem Statement

Banks and digital payment companies process a very large number of
transactions every day. Checking every transaction manually is difficult
and time-consuming.

Fraudulent transactions can cause financial losses. This project uses
machine learning to learn patterns from previous transactions and
identify transactions that may be fraudulent.

**Main goal:** Build a model that detects possible fraud while keeping
false alarms as low as possible.

## 3. Project Objectives

1.  Understand transaction data using data analysis.
2.  Clean and prepare the data for machine learning.
3.  Handle the imbalance between normal and fraudulent transactions.
4.  Train and compare machine learning models.
5.  Evaluate the model using suitable classification metrics.
6.  Explain model predictions using Explainable AI.
7.  Build a simple dashboard to demonstrate predictions.

## 4. Dataset

The initial model-training work used the **Credit Card Fraud Detection**
dataset.

  Detail                               Information
  ------------------------------------ ------------------------
  Approximate number of transactions   284,807
  Fraudulent transactions              492
  Normal transactions                  284,315
  Input columns                        Time, V1--V28, Amount
  Target column                        Class
  Class 0                              Normal transaction
  Class 1                              Fraudulent transaction

The columns `V1` to `V28` are anonymized numerical features created
through a transformation process. They do not directly describe things
such as customer name or card number.

**Important:** A separate PaySim-style dataset was later used for
dashboard development. It contains 6,362,620 rows and 11 columns,
including `step`, `type`, `amount`, balance fields, `isFraud`, and
`isFlaggedFraud`. Keep the training dataset and dashboard dataset
clearly identified in your GitHub repository. Do not claim that a model
trained on one dataset was evaluated on the other unless you actually
performed that experiment.

## 5. Technologies Used

  Technology                            Purpose
  ------------------------------------- -------------------------------------
  Python                                Main programming language
  Pandas                                Data loading and manipulation
  NumPy                                 Numerical calculations
  Matplotlib and Seaborn                Charts and data visualization
  Scikit-learn                          Machine learning and evaluation
  Imbalanced-learn (SMOTE)              Handling class imbalance
  Random Forest / Logistic Regression   Fraud classification models
  SHAP                                  Explaining model predictions
  Streamlit                             Interactive dashboard
  Joblib                                Saving trained model files
  Git and GitHub                        Version control and project sharing

Use only the libraries that are actually present in your code and
`requirements.txt`.

## 6. Project Workflow

### Step 1: Load the data

Import the dataset using Pandas and inspect its rows, columns, data
types, and target values.

``` python
import pandas as pd

df = pd.read_csv("creditcard.csv")

print(df.head())
print(df.shape)
print(df.info())
print(df["Class"].value_counts())
```

### Step 2: Exploratory Data Analysis (EDA)

EDA means understanding the data before training a model.

Examples: - Count normal and fraudulent transactions. - Check missing
values. - Study transaction amount distribution. - Compare fraud and
normal transaction patterns. - Use charts to identify useful patterns.

### Step 3: Data preprocessing

Prepare the data for machine learning.

Typical tasks: - Separate input features (`X`) and target (`y`). - Split
data into training and testing sets. - Scale numerical features when
required. - Avoid data leakage by fitting preprocessing steps only on
training data.

### Step 4: Handle class imbalance

The dataset contains far fewer fraud cases than normal cases. A model
could predict almost every transaction as normal and still appear highly
accurate.

To reduce this problem, the project explored class weighting and
**SMOTE**. SMOTE creates synthetic examples of the minority class using
only the training data.

### Step 5: Train machine learning models

Models considered in the project workflow include:

-   Logistic Regression
-   Decision Tree
-   Random Forest
-   XGBoost (if installed and used)

Train models on the training data and compare their results on unseen
test data.

### Step 6: Evaluate the model

Do not judge a fraud model using accuracy alone.

  -----------------------------------------------------------------------
  Metric                              Simple meaning
  ----------------------------------- -----------------------------------
  Precision                           Of the transactions predicted as
                                      fraud, how many were actually
                                      fraud?

  Recall                              Of all actual fraud transactions,
                                      how many did the model detect?

  F1-score                            A balance between precision and
                                      recall

  ROC-AUC                             How well the model separates the
                                      two classes across thresholds

  PR-AUC                              How well the model identifies the
                                      minority fraud class; especially
                                      useful for imbalanced data
  -----------------------------------------------------------------------

### Step 7: Explain predictions using SHAP

SHAP (SHapley Additive exPlanations) helps explain how input features
influence a model prediction.

For example, an explanation may show that certain transaction features
pushed a prediction toward the fraud class or toward the normal class.

SHAP explains the model's output; it does not prove that a transaction
is fraudulent.

### Step 8: Build a dashboard

A Streamlit dashboard can present: - Project overview and dataset
information. - Fraud vs. normal transaction counts. - Model performance
metrics. - A transaction prediction section. - Fraud probability or risk
score. - SHAP explanation for a prediction, where supported.

For a dashboard input form, use fields that match the model's actual
training features. Do not ask users to enter PCA columns (`V1`--`V28`)
unless the interface clearly explains what they mean. If the dashboard
uses the PaySim-style dataset, build a separate prediction pipeline
trained and tested on that dataset.

### Step 9: Save the model

Save the trained model and any preprocessing objects needed for
prediction.

``` python
import joblib

joblib.dump(model, "fraud_detection_model.pkl")
```

If scaling or other preprocessing was used, save the complete
preprocessing pipeline too. The dashboard must apply the same
preprocessing used during training.

## 7. Model Results

The following results were recorded during the earlier Random Forest +
SMOTE experiment:

  Metric                      Result
  ------------------------- --------
  Precision                    0.911
  Recall                       0.758
  F1-score                     0.828
  PR-AUC                       0.800
  Cross-validation PR-AUC      0.831

These values are experiment results, not a guarantee of future
performance. Include them in the final report only if they match the
saved experiment and evaluation code. Mention the exact test split and
preprocessing method in your final project documentation.

**What do these results mean?**

-   Precision of 0.911 means about 91 out of every 100 transactions
    predicted as fraud were fraud in that evaluation.
-   Recall of 0.758 means the model detected about 76 out of every 100
    actual fraud transactions.
-   The model still missed some fraud cases, so recall and the business
    cost of missed fraud remain important.

## 8. Example of How the System Works

1.  A transaction's input features are provided to the model.
2.  The model processes the features using the same preprocessing as
    training.
3.  The model returns a prediction and, if configured, a probability
    score.
4.  The application displays a normal/fraud warning.
5.  The explanation section shows which features influenced the
    prediction.

This project is a demonstration and decision-support prototype. It
should not be used to block real customer transactions without
additional testing, monitoring, security, and human review.

## 9. Suggested GitHub Folder Structure

``` text
financial-fraud-detection/
│
├── data/
│   └── README.md
│
├── notebooks/
│   ├── 01_EDA.ipynb
│   ├── 02_Preprocessing.ipynb
│   └── 03_Model_Training.ipynb
│
├── models/
│   └── README.md
│
├── app.py
├── requirements.txt
├── README.md
└── .gitignore
```

Do not upload private or very large datasets, credentials, or
unnecessary generated files. Add dataset download instructions and
source information in `data/README.md`. If model files are too large for
GitHub, explain how to obtain them.

## 10. How to Run the Project

1.  Clone or download the repository.
2.  Create and activate a Python virtual environment.
3.  Install the required packages.
4.  Add the dataset in the expected location.
5.  Run the notebooks in order.
6.  Start the dashboard if `app.py` is ready.

Example commands:

``` bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd financial-fraud-detection

python -m venv .venv
```

On Windows PowerShell:

``` powershell
.venv\Scripts\Activate.ps1
```

Install packages:

``` bash
pip install -r requirements.txt
```

Run Streamlit:

``` bash
streamlit run app.py
```

Replace `YOUR_GITHUB_REPOSITORY_URL` with your actual repository URL.
The commands assume the repository contains the listed files and a
working Streamlit application.

## 11. Challenges and Learning

**Challenges** - Fraud cases are much rarer than normal transactions. -
Accuracy alone can give a misleading picture. - Resampling must be done
carefully to avoid data leakage. - Model explanations must be presented
clearly. - The dashboard must use the same features and preprocessing as
the trained model.

**What I learned** - How to explore and prepare real-world transaction
data. - How to train and evaluate classification models. - Why
precision, recall, F1-score, and PR-AUC matter. - How class imbalance
affects model performance. - How Explainable AI can make model
predictions easier to understand. - How to organize a machine learning
project for GitHub.

## 12. Future Improvements

-   Train and evaluate a separate model on the PaySim-style dataset.
-   Add a clear risk threshold that can be adjusted.
-   Improve recall while controlling false alarms.
-   Add transaction monitoring and drift checks.
-   Add model versioning and automated tests.
-   Deploy the dashboard after security and performance testing.

## 13. Short Project Explanation for Interviews

"I developed a Financial Fraud Detection System using machine learning.
The goal was to identify suspicious transactions and distinguish
fraudulent transactions from normal ones. I started by exploring and
cleaning transaction data, then handled class imbalance using techniques
such as SMOTE. I trained and evaluated classification models using
precision, recall, F1-score, and PR-AUC instead of relying only on
accuracy. I also explored SHAP, an Explainable AI technique, to
understand which features influenced model predictions. Finally, I
worked toward presenting the results through a Streamlit dashboard."

## 14. Resume Description

**Financial Fraud Detection System \| Python, Machine Learning, SMOTE,
Random Forest, SHAP, Streamlit**

-   Developed a machine learning workflow to classify financial
    transactions as fraudulent or legitimate.
-   Applied data analysis, preprocessing, and class-imbalance handling
    to prepare transaction data.
-   Evaluated model performance using precision, recall, F1-score, and
    PR-AUC.
-   Used Explainable AI concepts (SHAP) to interpret feature
    contributions to model predictions.
-   Worked on an interactive dashboard to present transaction insights
    and prediction results.

------------------------------------------------------------------------

**Author:** Add your name here\
**Project Type:** Machine Learning + Explainable AI\
**Note:** Update dataset paths, model names, metrics, screenshots, and
run commands so they exactly match the code in your final GitHub
repository.
