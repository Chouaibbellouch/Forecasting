import pandas as pd
import holidays
import numpy as np


def load_and_prepare_data(path):
    df = pd.read_csv(path, sep=';')
    df["DATE"] = pd.to_datetime(df["DATE"], format="%d/%m/%Y", dayfirst=True, errors="coerce")
    df = df.dropna(subset=["DATE"]).dropna()
    return df


def split_by_customer(df):
    series = {}
    for customer_name, customer_data in df.groupby("CUSTOMER"):
        customer_data = customer_data.sort_values("DATE")
        customer_data = customer_data.set_index("DATE")
        full_range = pd.date_range(customer_data.index.min(), customer_data.index.max(), freq="D")
        full_df = pd.DataFrame({"DATE": full_range})
        merged = full_df.merge(customer_data, left_on="DATE", right_index=True, how="left").fillna(0)
        merged = merged.drop(columns=["CUSTOMER"])
        series[customer_name] = merged
    return series


def fr_holidays(data):
    years = range(data["DATE"].min().year, data["DATE"].max().year + 1)
    fr_holidays = holidays.France(years=years)
    return pd.to_datetime(list(fr_holidays.keys()))


def postprocess_predictions(y_pred):
    y_pred = np.round(y_pred).astype(int)
    y_pred = np.clip(y_pred, 0, None)
    return y_pred