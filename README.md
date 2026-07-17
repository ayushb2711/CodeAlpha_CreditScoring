# 💳 Credit Scoring Model

A Machine Learning project that predicts a customer's credit score category (**Good**, **Standard**, or **Poor**) based on financial and credit-related information.

This project was developed as part of the **CodeAlpha Machine Learning Internship**.

---

## 📌 Project Overview

Credit scoring is an important task in the banking and financial sector. It helps financial institutions assess a customer's creditworthiness before approving loans or credit cards.

In this project, multiple machine learning algorithms were trained and compared to classify customers into different credit score categories.

---

## ✨ Features

- Data preprocessing and cleaning
- Handling missing values
- Encoding categorical features
- Feature scaling using StandardScaler
- Training multiple Machine Learning models
- Model comparison
- Credit score prediction
- Save trained model using Joblib
- Accuracy comparison graph
- Confusion matrix visualization

---

## 📂 Dataset

**Dataset:** Credit Score Classification Dataset

The dataset contains customer financial information such as:

- Age
- Occupation
- Annual Income
- Monthly Salary
- Number of Bank Accounts
- Number of Credit Cards
- Interest Rate
- Number of Loans
- Outstanding Debt
- Credit Utilization Ratio
- Payment Behaviour
- Monthly Balance
- Credit Score (Target)

---

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Joblib

---

## 🤖 Machine Learning Models

The following models were trained and compared:

- Logistic Regression
- Decision Tree Classifier
- Random Forest Classifier

---

## 📊 Model Performance

| Model | Accuracy |
|--------|----------|
| Logistic Regression | **60.91%** |
| Decision Tree | **68.08%** |
| ⭐ Random Forest | **78.12%** |

**Best Model:** Random Forest Classifier

---

## 📈 Results

### Classification Accuracy

- Overall Accuracy: **78.12%**

The Random Forest model achieved the highest performance and was selected as the final model.

---

## 📁 Project Structure

```text
CodeAlpha_CreditScoring/
│
├── dataset/
│   ├── train.csv
│   └── test.csv
│
├── model/
│   ├── best_model.pkl
│   └── scaler.pkl
│
├── results/
│   ├── accuracy_comparison.png
│   └── confusion_matrix.png
│
├── train.py
├── predict.py
├── requirements.txt
├── README.md
└── .gitignore
```

---

## ⚙️ Installation

Clone the repository:

```bash
git clone https://github.com/YourUsername/CodeAlpha_CreditScoring.git
```

Move into the project directory:

```bash
cd CodeAlpha_CreditScoring
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## ▶️ How to Run

### Train the model

```bash
python train.py
```

### Predict Credit Score

```bash
python predict.py
```

---

## 📷 Output

The project generates:

- Trained Machine Learning Model (`best_model.pkl`)
- Standard Scaler (`scaler.pkl`)
- Model Accuracy Comparison Graph
- Confusion Matrix Heatmap

---

## 🚀 Future Improvements

- Hyperparameter tuning
- Feature engineering
- Cross-validation
- Web application using Flask or Streamlit
- Automatic encoding for user-friendly predictions
- Deploy the model on cloud platforms

---

## 📜 License

This project is developed for educational and internship purposes.