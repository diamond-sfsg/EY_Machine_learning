import numpy as np
import pandas as pd

from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score


def evaluate_model(model, X, y_true, dataset_name: str = "Test"):
    """
    Backward-compatible single-dataset evaluation.

    Returns
    -------
    y_pred : np.ndarray
    r2 : float
    rmse : float
    """
    y_pred = model.predict(X)
    r2 = r2_score(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))

    print(f"\n{dataset_name} Evaluation:")
    print(f"R²: {r2:.3f}")
    print(f"RMSE: {rmse:.3f}")

    return y_pred, r2, rmse


def evaluate_train_test(model, X_train, y_train, X_test, y_test, verbose: bool = True):
    """
    Evaluate a trained model on both train and test sets.

    Returns
    -------
    dict
        {
            "R2_Train": ...,
            "RMSE_Train": ...,
            "R2_Test": ...,
            "RMSE_Test": ...,
            "Generalization_Gap": ...
        }
    """
    y_pred_train = model.predict(X_train)
    y_pred_test = model.predict(X_test)

    r2_train = r2_score(y_train, y_pred_train)
    rmse_train = np.sqrt(mean_squared_error(y_train, y_pred_train))

    r2_test = r2_score(y_test, y_pred_test)
    rmse_test = np.sqrt(mean_squared_error(y_test, y_pred_test))

    generalization_gap = r2_train - r2_test

    if verbose:
        print("\nTrain Evaluation:")
        print(f"R²: {r2_train:.3f}")
        print(f"RMSE: {rmse_train:.3f}")

        print("\nTest Evaluation:")
        print(f"R²: {r2_test:.3f}")
        print(f"RMSE: {rmse_test:.3f}")

        print(f"\nGeneralization Gap (R2_Train - R2_Test): {generalization_gap:.3f}")

    return {
        "R2_Train": r2_train,
        "RMSE_Train": rmse_train,
        "R2_Test": r2_test,
        "RMSE_Test": rmse_test,
        "Generalization_Gap": generalization_gap,
    }


def evaluate_predictions(y_train, y_pred_train, y_test, y_pred_test):
    """
    Evaluate using already-generated predictions.

    Useful when you want explicit control outside this module.
    """
    r2_train = r2_score(y_train, y_pred_train)
    rmse_train = np.sqrt(mean_squared_error(y_train, y_pred_train))

    r2_test = r2_score(y_test, y_pred_test)
    rmse_test = np.sqrt(mean_squared_error(y_test, y_pred_test))

    generalization_gap = r2_train - r2_test

    return {
        "R2_Train": r2_train,
        "RMSE_Train": rmse_train,
        "R2_Test": r2_test,
        "RMSE_Test": rmse_test,
        "Generalization_Gap": generalization_gap,
    }


def cross_validate_model(
    model,
    X,
    y,
    cv=5,
    scoring_r2: str = "r2",
    scoring_rmse: str = "neg_root_mean_squared_error",
    random_state: int = 42,
    shuffle: bool = True,
    verbose: bool = True,
):
    """
    Standard KFold cross-validation evaluation.

    Parameters
    ----------
    model : estimator
    X : pd.DataFrame or np.ndarray
    y : pd.Series or np.ndarray
    cv : int or CV splitter
        If int, KFold will be created.
    scoring_r2 : str
    scoring_rmse : str
    random_state : int
    shuffle : bool

    Returns
    -------
    dict
        {
            "CV_R2_Mean": ...,
            "CV_R2_Std": ...,
            "CV_RMSE_Mean": ...,
            "CV_RMSE_Std": ...
        }
    """
    if isinstance(cv, int):
        cv = KFold(n_splits=cv, shuffle=shuffle, random_state=random_state)

    r2_scores = cross_val_score(
        model,
        X,
        y,
        cv=cv,
        scoring=scoring_r2,
        n_jobs=-1,
    )

    rmse_scores = cross_val_score(
        model,
        X,
        y,
        cv=cv,
        scoring=scoring_rmse,
        n_jobs=-1,
    )

    # rmse scoring is negative in sklearn
    rmse_scores = -rmse_scores

    results = {
        "CV_R2_Mean": float(np.mean(r2_scores)),
        "CV_R2_Std": float(np.std(r2_scores)),
        "CV_RMSE_Mean": float(np.mean(rmse_scores)),
        "CV_RMSE_Std": float(np.std(rmse_scores)),
    }

    if verbose:
        print("\nCross Validation Evaluation:")
        print(f"CV R² Mean: {results['CV_R2_Mean']:.3f}")
        print(f"CV R² Std : {results['CV_R2_Std']:.3f}")
        print(f"CV RMSE Mean: {results['CV_RMSE_Mean']:.3f}")
        print(f"CV RMSE Std : {results['CV_RMSE_Std']:.3f}")

    return results


def build_result_row(
    parameter: str,
    feature_set: str,
    model_name: str,
    num_features: int,
    metrics: dict,
):
    """
    Build one flat result row for CSV logging.
    """
    row = {
        "Parameter": parameter,
        "Feature_Set": feature_set,
        "Model": model_name,
        "Num_Features": num_features,
    }
    row.update(metrics)
    return row


def results_to_dataframe(results: list[dict]) -> pd.DataFrame:
    """
    Convert a list of experiment result dicts into a DataFrame.
    """
    return pd.DataFrame(results)