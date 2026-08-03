# Customer Country Classification Using Machine Learning

## Project Overview

This project demonstrates a complete Machine Learning workflow using Python and Scikit-learn. A synthetic retail transaction dataset is generated, preprocessed, visualized, and used to train multiple classification models that predict whether a transaction originated from the **United Kingdom** or another country.

The project compares the performance of three popular classification algorithms:

- Logistic Regression
- Decision Tree Classifier
- K-Nearest Neighbors (KNN)

---

## Dataset

Since no external dataset is used, the project generates a synthetic dataset containing **1000 retail transactions**.

### Features

| Feature | Description |
|----------|-------------|
| Quantity | Number of items purchased |
| UnitPrice | Price per item |
| Country | Customer's country |

### Target Variable

The target variable is:

- **Is_UK**
  - `1` → United Kingdom
  - `0` → Other Countries

Countries included:

- United Kingdom
- Germany
- France
- Spain
- EIRE

---

## Project Workflow

### 1. Data Generation

- Generate 1000 synthetic customer transactions
- Randomly assign quantities, prices, and countries

### 2. Data Preprocessing

- Check for missing values
- Fill missing numerical values using median
- Fill missing categorical values using mode

### 3. Feature Engineering

Create a binary target variable:

```
Is_UK = 1 if Country == "United Kingdom"
Else 0
```

Also encode the Country column using `LabelEncoder`.

### 4. Data Visualization

Visualizations include:

- Customer distribution by country
- Scatter plot of Quantity vs Unit Price
- Model accuracy comparison
- Confusion matrices for each classifier

### 5. Data Splitting

Dataset is divided into:

- 70% Training Data
- 30% Testing Data

### 6. Feature Scaling

StandardScaler is applied for:

- Logistic Regression
- K-Nearest Neighbors

Decision Tree does not require feature scaling.

### 7. Model Training

The following classifiers are trained:

- Logistic Regression
- Decision Tree (Max Depth = 5)
- K-Nearest Neighbors (K = 5)

### 8. Model Evaluation

Each model is evaluated using:

- Accuracy Score
- Confusion Matrix
- Precision
- Recall
- F1-Score
- Classification Report

### 9. Performance Comparison

A bar chart compares the accuracy of all models.

---

## Technologies Used

- Python
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn

---

## Required Libraries

Install the dependencies using:

```bash
pip install numpy pandas matplotlib seaborn scikit-learn
```

---

## Project Structure

```
Customer-Country-Classification/
│
├── customer_country_classification.py
├── README.md
└── requirements.txt
```

---

## Machine Learning Models

| Model | Purpose |
|--------|----------|
| Logistic Regression | Linear classification |
| Decision Tree | Rule-based classification |
| K-Nearest Neighbors | Distance-based classification |

---

## Evaluation Metrics

The project evaluates model performance using:

- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix

---

## Sample Output

```
=== Logistic Regression ===
Accuracy Score: 0.72

=== Decision Tree ===
Accuracy Score: 0.70

=== K-Nearest Neighbors ===
Accuracy Score: 0.74
```

*(Results may vary because the dataset is randomly generated.)*

---

## Visualizations

The project generates the following plots:

- Customer Distribution by Country
- Quantity vs Unit Price Scatter Plot
- Model Accuracy Comparison
- Confusion Matrix for Logistic Regression
- Confusion Matrix for Decision Tree
- Confusion Matrix for KNN

---

## Learning Objectives

This project demonstrates:

- Data preprocessing
- Handling missing values
- Feature engineering
- Label encoding
- Feature scaling
- Data visualization
- Training multiple ML models
- Model comparison
- Classification evaluation metrics

---

## Future Improvements

- Use a real-world retail dataset (e.g., Online Retail Dataset from the UCI Machine Learning Repository)
- Perform hyperparameter tuning using GridSearchCV
- Add Random Forest, XGBoost, and Support Vector Machine models
- Implement cross-validation
- Save the trained model using Pickle or Joblib
- Build a web interface using Flask or Streamlit

---

## Author

Developed as a Machine Learning classification project using Python and Scikit-learn to demonstrate an end-to-end supervised learning workflow.
