from sklearn.model_selection import train_test_split


def split_data(X, y, test_size: float = 0.3, random_state: int = 42):
    """
    Split features and target into train and test sets.
    """
    return train_test_split(X, y, test_size=test_size, random_state=random_state)