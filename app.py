import io
import os
import pickle

import numpy as np
import pandas as pd
from flask import Flask, render_template, request, send_file

from features import LAGS, daily_sales, lag_features

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024  # 10 MB

# Only load model files you created yourself: pickle can run code.
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "model.pkl"), "rb") as f:
    model = pickle.load(f)


def fail(message, status=400):
    return render_template("index.html", error_text=message), status


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    file = request.files.get("file")
    if not file or not file.filename:
        return fail("Choose a CSV file first.")
    if not file.filename.lower().endswith(".csv"):
        return fail("The file must be a .csv file.")
    try:
        daily = daily_sales(pd.read_csv(file))
        if len(daily) < LAGS:
            raise ValueError(f"Need at least {LAGS} different order dates.")
        # One extra row: the forecast after the last date (labelled as the next day).
        daily.loc[daily.index.max() + pd.Timedelta(days=1)] = np.nan
        X = lag_features(daily)
        result = daily.loc[X.index].to_frame("Sales")
        result["Predictions"] = model.predict(X)
    except Exception as e:
        return fail(f"Could not process the file. {e}")
    buffer = io.BytesIO(result.to_csv().encode())
    return send_file(buffer, mimetype="text/csv", as_attachment=True,
                     download_name="predictions.csv")


@app.errorhandler(413)
def too_large(_):
    return fail("The file is larger than 10 MB.", 413)


if __name__ == "__main__":
    app.run(debug=os.environ.get("FLASK_DEBUG") == "1")
