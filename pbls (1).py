import pickle
import pandas as pd
import warnings
#For the program to not show the warnings:
warnings.filterwarnings('ignore')
try:
    with open('best_model.pkl','rb') as f:
        model = pickle.load(f)
    with open("scaler.pkl", "rb") as f:
        scaler = pickle.load(f)
except:
    print("Failed to load scaler.pkl")
#Writing all the features which are important to predict loan default
features = ['annual_income', 'loan_amnt', 'loan_int_rate', 'credit_score',
       'NumberOfDependents', 'NumberOfOpenCreditLinesAndLoans']
#User inputt area
print("automated credit risk catogarization for loan approval")
print("Enter Data:")
B = {}
for j in features:
    a = input(f"Enter {j}:")
    B[j] = a
#Converting list into dataset:
df = pd.DataFrame([B])
#Scaling given data
df = scaler.transform(df)
# Predicting Loan Default
pred = model.predict(df)
if pred[0] == 1:
    print(" loan default ")
else:
    print(" no loan default ")