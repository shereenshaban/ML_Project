import numpy as np, pandas as pd, joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder, PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

df = pd.read_csv("insurance.csv").drop_duplicates()
X, Y = df.drop("charges", axis=1), df["charges"]
X_train, X_temp, Y_train, Y_temp = train_test_split(X, Y, test_size=0.3, random_state=42)
X_val, X_test, Y_val, Y_test = train_test_split(X_temp, Y_temp, test_size=0.5, random_state=42)

num_cols, cat_cols = ["age","bmi","children"], ["sex","smoker","region"]
scaler = StandardScaler().fit(X_train[num_cols])
encoder = OneHotEncoder(drop="first", sparse_output=False).fit(X_train[cat_cols])
prep = lambda d: np.hstack((scaler.transform(d[num_cols]), encoder.transform(d[cat_cols])))
poly = PolynomialFeatures(degree=2, include_bias=False).fit(prep(X_train))
model = LinearRegression().fit(poly.transform(prep(X_train)), Y_train)

pred = model.predict(poly.transform(prep(X_test)))
metrics = dict(MAE=mean_absolute_error(Y_test,pred), RMSE=float(np.sqrt(mean_squared_error(Y_test,pred))), R2=r2_score(Y_test,pred))
print(metrics)
joblib.dump({"model":model,"poly":poly,"scaler":scaler,"encoder":encoder,
             "num_cols":num_cols,"cat_cols":cat_cols,"metrics":metrics,
             "model_name":"Polynomial (deg 2) Regression"}, "app/models/Insurance_Prediction.pkl")
print("saved")
