import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.metrics import accuracy_score
from sklearn.model_selection import LeaveOneOut
from sklearn.model_selection import KFold


df = pd.read_csv('income.csv')

# input and output variables for regression
Xlogistic = df[['age', 'fnlwgt', 'education-num', 'capital-gain', 'capital-loss', 'hours-per-week']]
Ylogistic = df['income']

Xlog_train, Xlog_test, ylog_train, ylog_test = train_test_split(Xlogistic, Ylogistic, test_size=0.2, random_state=42)
model = LogisticRegression()
model.fit(Xlog_train, ylog_train)

#beta intercept and beta coefficients for x variable (how much input has on the output)
print(model.intercept_)
print(model.coef_)

# predicting the output variable
y_pred = model.predict(Xlog_test)

# comparing results to predictions 
predictions = pd.DataFrame({'Actual': ylog_test, 'Predicted': y_pred})
print(predictions.head()) # head displays first few rows of the dataframe

# evaluating the model, the closer it is to one the more accurate our model is 
print("Accuracy:", accuracy_score(ylog_test, y_pred))


# input and output variables for regression
X = df[['age', 'education-num' ,'fnlwgt', 'capital-loss']]
Y = df[ 'hours-per-week']

# training sets and making it into a model
X_train, X_test, y_train, y_test = train_test_split(X, Y, test_size=0.2, random_state=42)
modellinear = LinearRegression()
modellinear.fit(X_train, y_train)

#beta intercept and beta coefficients for x variable (how much input has on the output)
print(modellinear.intercept_)
print(modellinear.coef_)

# predicting the output variable
y_predlinear = modellinear.predict(X_test)

# comparing results to predictions 
predictionslinear = pd.DataFrame({'Actual': y_test, 'Predicted': y_predlinear})
print(predictionslinear.head()) # head displays first few rows of the dataframe

# evaluating the model, the closer it is to one the more accurate our model is 
r2 = r2_score(y_test, y_predlinear)
print(f"R-squared score: {r2}")

# leave one out 
loo = LeaveOneOut()
loo_errors = []

for train_idx, val_idx in loo.split(X):
    X_train_loo, X_val_loo = X.iloc[train_idx], X.iloc[val_idx]
    y_train_loo, y_val_loo = Y.iloc[train_idx], Y.iloc[val_idx]
    
    modellinear_loo = LinearRegression()
    modellinear_loo.fit(X_train_loo, y_train_loo)
    
    pred = modellinear_loo.predict(X_val_loo)
    loo_errors.append((y_val_loo.values[0] - pred[0]) ** 2) 
loo_mse = np.mean(loo_errors)
loo_rmse = np.sqrt(loo_mse)

print(f"L00CV MSE: {loo_mse:.4f}")
print(f"L00CV RMSE: {loo_rmse:.4f}")

# k-fold cross-validation
kf = KFold(n_splits=5, shuffle=True, random_state=42)
kf_errors = []

for train_idx, val_idx in kf.split(X):
    X_train_kf, X_val_kf = X.iloc[train_idx], X.iloc[val_idx]
    y_train_kf, y_val_kf = Y.iloc[train_idx], Y.iloc[val_idx]
    
    modellinear_kf = LinearRegression()
    modellinear_kf.fit(X_train_kf, y_train_kf)
    
    pred = modellinear_kf.predict(X_val_kf)
    kf_errors.append(mean_squared_error(y_val_kf, pred)) # accumulate MSE for each fold, this is necessary because we have multiple folds

kf_mse = np.mean(kf_errors)
kf_rmse = np.sqrt(kf_mse)
print(f"K-Fold CV MSE: {kf_mse:.4f}")
print(f"K-Fold CV RMSE: {kf_rmse:.4f}") 