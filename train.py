"""Retrain and save model.pkl.  Usage: python train.py "train (1).csv" """
import pickle
import sys

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import mean_squared_error

from features import daily_sales, lag_features

daily = daily_sales(pd.read_csv(sys.argv[1]))
X = lag_features(daily)
y = daily.loc[X.index]

cut = int(len(X) * 0.8)  # first 80% of dates train, last 20% test
model = xgb.XGBRegressor(objective="reg:squarederror", n_estimators=100,
                         learning_rate=0.05, max_depth=3)
model.fit(X[:cut], y[:cut])


def rmse(pred):
    return np.sqrt(mean_squared_error(y[cut:], pred))


print(f"Model RMSE:    {rmse(model.predict(X[cut:])):.2f}")
print(f"Baseline RMSE: {rmse(np.full(len(y) - cut, y[:cut].mean())):.2f} (always guess the average)")

with open("model.pkl", "wb") as f:
    pickle.dump(model, f)
print("Saved model.pkl")
