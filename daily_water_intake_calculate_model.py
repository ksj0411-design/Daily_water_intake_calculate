from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "dataset" / "Daily_Water_Intake.csv"
MODEL_PATH = BASE_DIR / "models" / "water_intake_model.joblib"

FEATURE_COLUMNS = [
    "Age",
    "Gender",
    "Weight (kg)",
    "Physical Activity Level",
    "Weather",
]
TARGET_COLUMN = "Daily Water Intake (liters)"
RANDOM_STATE = 42
TEST_SIZE = 0.2


def train_and_save_model(
    data_path: Path = DATA_PATH,
    model_path: Path = MODEL_PATH,
) -> dict[str, float]:
    data = pd.read_csv(data_path)
    required_columns = FEATURE_COLUMNS + [TARGET_COLUMN]
    missing_columns = [column for column in required_columns if column not in data.columns]
    if missing_columns:
        raise ValueError(f"Dataset is missing required columns: {missing_columns}")
    if data.empty:
        raise ValueError("Dataset must contain at least one row.")
    if data[TARGET_COLUMN].isna().any():
        raise ValueError(f"Target column '{TARGET_COLUMN}' contains missing values.")

    numeric_features = ["Age", "Weight (kg)"]
    categorical_features = [
        "Gender",
        "Physical Activity Level",
        "Weather",
    ]
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numeric",
                SimpleImputer(strategy="median"),
                numeric_features,
            ),
            (
                "categorical",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                categorical_features,
            ),
        ]
    )
    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "regressor",
                GradientBoostingRegressor(
                    n_estimators=100,
                    learning_rate=0.1,
                    max_depth=3,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )

    features = data[FEATURE_COLUMNS]
    target = data[TARGET_COLUMN]
    X_train, X_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
    )
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    metrics = {
        "r2": float(r2_score(y_test, predictions)),
        "mae": float(mean_absolute_error(y_test, predictions)),
    }

    metadata = {
        "model_name": "GradientBoostingRegressor",
        "feature_columns": FEATURE_COLUMNS,
        "target_column": TARGET_COLUMN,
        "test_size": TEST_SIZE,
        "random_state": RANDOM_STATE,
        "train_rows": len(X_train),
        "test_rows": len(X_test),
        "metrics": metrics,
        "training_data": data_path.name,
    }
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "metadata": metadata}, model_path)

    print(f"Test R²: {metrics['r2']:.4f}")
    print(f"Test MAE: {metrics['mae']:.4f} liters")
    print(f"Saved model and metadata to: {model_path}")
    return metrics


if __name__ == "__main__":
    train_and_save_model()