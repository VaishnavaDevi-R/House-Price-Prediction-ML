import pandas as pd
import os

def load_data(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found!")

    if os.stat(path).st_size == 0:
        raise ValueError("Dataset file is empty!")

    return pd.read_csv(path)

def clean_data(df):
    df = df.copy()
    df.drop_duplicates(inplace=True)
    df.dropna(inplace=True)
    return df

def save_processed_data(df, path):
    df.to_csv(path, index=False)