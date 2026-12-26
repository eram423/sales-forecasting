import numpy as np
import pandas as pd

LAGS = 5


def daily_sales(df):
    """Total sales per order date, oldest first."""
    missing = {"Order Date", "Sales"} - set(df.columns)
    if missing:
        raise ValueError("Missing column(s): " + ", ".join(sorted(missing)))
    df = df.copy()
    df["Order Date"] = pd.to_datetime(df["Order Date"], format="%d/%m/%Y")
    df["Sales"] = pd.to_numeric(df["Sales"])
    df = df.dropna(subset=["Order Date", "Sales"])
    return df.groupby("Order Date")["Sales"].sum().sort_index()


def lag_features(daily):
    """Sales of the previous LAGS order days."""
    return pd.DataFrame({f"lag_{i}": daily.shift(i) for i in range(1, LAGS + 1)}).dropna()
