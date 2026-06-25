import pandas as pd


def load_raw_data(file_path: str, parse_dates: list | None = None) -> pd.DataFrame:
    df = pd.read_csv(file_path, parse_dates=parse_dates)
    return df