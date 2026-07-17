import joblib
import pandas as pd

# Load model and scaler
model = joblib.load("model/best_model.pkl")
scaler = joblib.load("model/scaler.pkl")

# Take user input
age = float(input("Age: "))
occupation = int(input("Occupation (encoded): "))
annual_income = float(input("Annual Income: "))
monthly_salary = float(input("Monthly Inhand Salary: "))
num_bank_accounts = int(input("Number of Bank Accounts: "))
num_credit_card = int(input("Number of Credit Cards: "))
interest_rate = int(input("Interest Rate: "))
num_loan = float(input("Number of Loans: "))
delay_due = int(input("Delay From Due Date: "))
delayed_payment = float(input("Number of Delayed Payments: "))
changed_credit_limit = float(input("Changed Credit Limit: "))
credit_inquiries = float(input("Credit Inquiries: "))
credit_mix = int(input("Credit Mix (encoded): "))
outstanding_debt = float(input("Outstanding Debt: "))
credit_utilization = float(input("Credit Utilization Ratio: "))
credit_history = int(input("Credit History Age (encoded): "))
payment_min = int(input("Payment of Minimum Amount (encoded): "))
emi = float(input("Total EMI per Month: "))
amount_invested = float(input("Amount Invested Monthly: "))
payment_behaviour = int(input("Payment Behaviour (encoded): "))
monthly_balance = float(input("Monthly Balance: "))

data = pd.DataFrame([[

    age,
    occupation,
    annual_income,
    monthly_salary,
    num_bank_accounts,
    num_credit_card,
    interest_rate,
    num_loan,
    delay_due,
    delayed_payment,
    changed_credit_limit,
    credit_inquiries,
    credit_mix,
    outstanding_debt,
    credit_utilization,
    credit_history,
    payment_min,
    emi,
    amount_invested,
    payment_behaviour,
    monthly_balance

]], columns=[
    "Age",
    "Occupation",
    "Annual_Income",
    "Monthly_Inhand_Salary",
    "Num_Bank_Accounts",
    "Num_Credit_Card",
    "Interest_Rate",
    "Num_of_Loan",
    "Delay_from_due_date",
    "Num_of_Delayed_Payment",
    "Changed_Credit_Limit",
    "Num_Credit_Inquiries",
    "Credit_Mix",
    "Outstanding_Debt",
    "Credit_Utilization_Ratio",
    "Credit_History_Age",
    "Payment_of_Min_Amount",
    "Total_EMI_per_month",
    "Amount_invested_monthly",
    "Payment_Behaviour",
    "Monthly_Balance"
])

data = scaler.transform(data)

prediction = model.predict(data)[0]

labels = {
    0: "Good",
    1: "Poor",
    2: "Standard"
}

print("\nPredicted Credit Score:", labels[prediction])