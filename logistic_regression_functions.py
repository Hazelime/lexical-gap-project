import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import LeaveOneOut
from sklearn.preprocessing import StandardScaler
from sklearn.base import clone

from config import CONFIG

# Functions to run Logistic Regression

def loo_auc(X: np.ndarray, y: np.ndarray, clf: LogisticRegression) -> dict:
    """ 
    Runs LOO logistic regression predicting for a given classifier configuration. For each n
    observations (words), build model on all other observations, and generate the probability
    of the left-out word being a gap word. Calculates AUC, precision, and recall at 0.5
    cutoff on resulting predictions across all words. Also save feature coefficients.

    Parameters:
        X: np.ndarray
            array of predictors
        y: np.ndarray
            array of labels (0 = test, 1 = gap)
        clf: LogisticRegression 
            Classifier configuration
    Returns:
        dict
            Dictionary of individual word predictions, model performance metrics, and model
            feature coefficients.
    """
    loo = LeaveOneOut()
    
    # Create empty array to save test probabilities during loop
    probs = np.zeros(len(y))  

    # Save coefficients for downstream analysis.
    coefficients = []

    # For each left out word (test_idx), build model on all other words (train_idx)
    for train_idx, test_idx in loo.split(X):

        # Scaler fit on training data, applied to training and the left-out test observation.
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X[train_idx])
        X_test = scaler.transform(X[test_idx])

        # Safety for re-using same model each loop iteration
        clf_clone = clone(clf)

        # Fit model
        clf_clone.fit(X_train, y[train_idx])

        # Get coefficients.
        coefficients.append(clf_clone.coef_[0].copy())

        # Grab probability for leave-out
        p = clf_clone.predict_proba(X_test)[0, 1]

        # Input probability into probability matrix at test_index position
        probs[test_idx[0]] = float(p)

    # AUC where gap = 1. This is the probability that gap word pred prob > test word pred prob.
    auc = roc_auc_score(y, probs)  
        
    # Precision and recall metrics at p > .5
    gap_probs = probs[y == 1]
    n_gap = y.sum()
    retrieved_50 = probs >= 0.5
    gap_retrieved_50 = (gap_probs >= 0.5).sum()
    precision_50 = gap_retrieved_50 / retrieved_50.sum() if retrieved_50.sum() > 0 else 0.0
    recall_50 = gap_retrieved_50 / n_gap
    
    return {
        "probs": probs,
        "auc": auc,
        "gap_retrieved_50": gap_retrieved_50,
        "precision_50": precision_50,
        "recall_50": recall_50,
        "coefficients": np.stack(coefficients)}


def run_model(df_in: pd.DataFrame, language: str, c_value: float) -> dict: 
    """
    Select observations (by language) and predictors in scope for the model. For each
    remaining predictor (trial combination), for each word in test or gap trials, aggregate
    CSLS metric across all random seeds to median. Resulting data for model input is one row
    per word, where each predictor is a unique combination of trial parameters, and the 
    value is the median CSLS metric across all random seeds for that combination.

    Parameters:
        df_in : pd.DataFrame
            The input data.
        language: str
            Swedish or English language
        c_value: float
            Regularization strength 
    Returns:
        dict
            Dictionary of individual word predictions and model performance metrics.
    """    
    df_model = df_in.copy()

    # Remove train words
    df_model = df_model[(df_model.eval_type != "train") & 
                        (df_model.language == language)].copy()

    # For each embedding type, for each source word, compute median neighbor_1_csls score
    df_model = (df_model.groupby(["model_name","vector_type", "eval_type","src_word"])
                ["neighbor_1_csls"].median().reset_index())

    # Create predictor columns
    df_model.rename(columns = {"neighbor_1_csls": "predictor_value"}, inplace = True)
    df_model['predictor'] = ("pred__" + df_model["model_name"]
                             + "__" + df_model["vector_type"])

    # Pivot on eval_type/src_word -> predictors as columns
    df_model = df_model.pivot_table(
        index = ["eval_type", "src_word"],
        columns = "predictor",
        values = "predictor_value").reset_index(drop = False)
    
    # Positive class: word is a gap word
    df_model["y"] = df_model["eval_type"].eq("gap").astype(int)
    
    # X = predictors values (median CSLS metric across all runs of a given trial combination)
    predictors = [c for c in df_model.columns if c.startswith("pred_")]
    X = df_model[predictors].to_numpy(dtype = float)

    # y = gap (1), test (0)
    y = df_model["y"].values

    # Assert no NaNs, equal number of X predictor values and y eval_type assignments
    assert np.isfinite(df_model[predictors].values).all(), f"NaNs present in predictor set"
    assert X.shape[0] == len(y), f"Different number of observations in X and y inputs"

    # L1 logistic regression with weight class balancing
    model = LogisticRegression(
                l1_ratio = 1,
                solver = "liblinear",
                C = c_value,
                class_weight = "balanced",
                random_state = 42,
                max_iter = 2000
            )

    # Check that we have enough data.
    if np.bincount(y).min() < 2:
        raise ValueError("LOOCV requires at least two words per class.")
    
    # Run LOO model
    model_output = loo_auc(X = X, y = y, clf = model)

    # Save which predictors were used for this particular model.
    model_output["predictors"] = predictors

    # Assign probabilities to original df with eval_type for plotting
    df_model["prob"] = model_output["probs"]

    # Save final dataframe to model_output dictionary
    model_output["df_model"] = df_model
    
    return model_output