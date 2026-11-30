
"""
INFERENCE PIPELINE
Telco Customer Churn Prediction
"""

import os
import glob
import pandas as pd
import mlflow
from pathlib import Path


# ==================================================
# CONFIGURATION
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_DIR = PROJECT_ROOT / "app" / "model"

MLRUNS_DIR = PROJECT_ROOT / "mlruns"


# ==================================================
# LOAD MODEL
# ==================================================

def load_model():

    # First try Docker model directory
    if MODEL_DIR.exists():

        try:

            loaded_model = mlflow.pyfunc.load_model(
                str(MODEL_DIR)
            )

            print(
                f"✅ Model loaded from {MODEL_DIR}"
            )

            return loaded_model, MODEL_DIR

        except Exception as e:

            print(
                f"⚠️ Could not load Docker model: {e}"
            )

    # Local development fallback
    model_paths = glob.glob(
        str(MLRUNS_DIR / "*" / "*" / "artifacts" / "model")
    )

    if not model_paths:

        raise FileNotFoundError(
            "No MLflow model found in local mlruns directory"
        )

    # Select latest model artifact
    latest_model = max(
        model_paths,
        key=os.path.getmtime
    )

    loaded_model = mlflow.pyfunc.load_model(
        latest_model
    )

    print(
        f"✅ Model loaded from {latest_model}"
    )

    return loaded_model, Path(latest_model)


model, MODEL_PATH = load_model()


# ==================================================
# LOAD FEATURE COLUMNS
# ==================================================

def load_feature_columns():

    # 1. Try feature_columns.txt inside model directory
    feature_file = MODEL_PATH / "feature_columns.txt"

    if feature_file.exists():

        with open(
            feature_file,
            "r",
            encoding="utf-8"
        ) as f:

            feature_columns = [
                line.strip()
                for line in f
                if line.strip()
            ]

        print(
            f"✅ Loaded {len(feature_columns)} feature columns from model"
        )

        return feature_columns

    # 2. Try local artifacts/feature_columns.json
    local_feature_file = (
        PROJECT_ROOT
        / "artifacts"
        / "feature_columns.json"
    )

    if local_feature_file.exists():

        import json

        with open(
            local_feature_file,
            "r",
            encoding="utf-8"
        ) as f:

            feature_columns = json.load(f)

        print(
            f"✅ Loaded {len(feature_columns)} feature columns from local artifacts"
        )

        return feature_columns

    # 3. Find feature columns in the same MLflow run
    model_path_string = str(MODEL_PATH)

    marker = os.path.join(
        "artifacts",
        "model"
    )

    if marker in model_path_string:

        run_artifact_dir = model_path_string.split(
            marker
        )[0]

        mlflow_feature_file = os.path.join(
            run_artifact_dir,
            "artifacts",
            "feature_columns.txt"
        )

        if os.path.exists(mlflow_feature_file):

            with open(
                mlflow_feature_file,
                "r",
                encoding="utf-8"
            ) as f:

                feature_columns = [
                    line.strip()
                    for line in f
                    if line.strip()
                ]

            print(
                f"✅ Loaded {len(feature_columns)} feature columns from MLflow run"
            )

            return feature_columns

    raise FileNotFoundError(
        "Feature columns not found. "
        "Expected feature_columns.txt in model artifacts, "
        "artifacts/feature_columns.json locally, "
        "or feature_columns.txt in the MLflow run."
    )


FEATURE_COLS = load_feature_columns()


# ==================================================
# FEATURE TRANSFORMATION
# ==================================================

BINARY_MAP = {

    "gender": {
        "Female": 0,
        "Male": 1,
    },

    "Partner": {
        "No": 0,
        "Yes": 1,
    },

    "Dependents": {
        "No": 0,
        "Yes": 1,
    },

    "PhoneService": {
        "No": 0,
        "Yes": 1,
    },

    "PaperlessBilling": {
        "No": 0,
        "Yes": 1,
    },

}


NUMERIC_COLS = [
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
]


def _serve_transform(df: pd.DataFrame) -> pd.DataFrame:

    """
    Apply feature transformations and align with training columns.
    """

    df = df.copy()

    # Clean column names
    df.columns = df.columns.str.strip()

    # Numeric conversion
    for column in NUMERIC_COLS:

        if column in df.columns:

            df[column] = pd.to_numeric(
                df[column],
                errors="coerce"
            )

            df[column] = df[column].fillna(0)

    # Binary encoding
    for column, mapping in BINARY_MAP.items():

        if column in df.columns:

            df[column] = (
                df[column]
                .astype(str)
                .str.strip()
                .map(mapping)
                .fillna(0)
                .astype(int)
            )

    # One-hot encoding remaining categorical columns
    categorical_columns = (
        df.select_dtypes(
            include=["object", "category"]
        ).columns.tolist()
    )

    if categorical_columns:

        df = pd.get_dummies(
            df,
            columns=categorical_columns,
            drop_first=True
        )

    # Boolean conversion
    boolean_columns = (
        df.select_dtypes(
            include=["bool"]
        ).columns
    )

    if len(boolean_columns):

        df[boolean_columns] = (
            df[boolean_columns].astype(int)
        )

    # Align features with training schema
    df = df.reindex(
        columns=FEATURE_COLS,
        fill_value=0
    )

    return df


# ==================================================
# PREDICTION
# ==================================================

def predict(input_dict: dict) -> str:

    """
    Predict customer churn.

    Returns:
        Likely to churn
        Not likely to churn
    """

    try:

        df = pd.DataFrame(
            [input_dict]
        )

        # Feature transformation
        df_encoded = _serve_transform(df)

        # Model prediction
        predictions = model.predict(
            df_encoded
        )

        # Normalize output
        if hasattr(predictions, "tolist"):

            predictions = predictions.tolist()

        if isinstance(
            predictions,
            (list, tuple)
        ):

            result = predictions[0]

        else:

            result = predictions

        # Convert to business-friendly output
        if result == 1:

            return "Likely to churn"

        return "Not likely to churn"

    except Exception as e:

        raise Exception(
            f"Prediction failed: {e}"
        )
