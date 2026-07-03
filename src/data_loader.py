import pandas as pd
from typing import Optional


def load_raw_data(file_path: str, parse_dates: Optional[list] = None) -> pd.DataFrame:
    df = pd.read_csv(file_path, parse_dates=parse_dates)
    return df
