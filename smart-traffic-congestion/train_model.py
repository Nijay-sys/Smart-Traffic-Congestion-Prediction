"""Train, evaluate and save the Random Forest model."""
import joblib
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder

from utils.preprocessing import (CATEGORICAL, DATA_PATH, FEATURES, LABELS, MODEL_PATH,
                                 NUMERIC, add_target, generate_data, load_data)


def build_pipeline() -> Pipeline:
    """Imputing and encoding live inside the pipeline, so they learn from training data only."""
    prep = ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), NUMERIC),
        ("cat", make_pipeline(SimpleImputer(strategy="most_frequent"),
                              OneHotEncoder(handle_unknown="ignore")), CATEGORICAL),
    ])
    forest = RandomForestClassifier(n_estimators=150, max_depth=12, min_samples_leaf=5,
                                    random_state=42, n_jobs=-1)
    return Pipeline([("prep", prep), ("model", forest)])


def explore(df) -> None:
    print("Shape:", df.shape)
    print("Missing values:\n", df.isna().sum().to_string())
    print(df.describe().round(1).to_string())


def train() -> dict:
    if not DATA_PATH.exists():
        DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
        generate_data().to_csv(DATA_PATH, index=False)
        print("Created synthetic dataset:", DATA_PATH)
    raw = load_data()
    explore(raw)
    df = add_target(raw)

    # Chronological split: train on the earlier 80% of time, test on the later 20%
    cutoff = df["date_time"].quantile(0.8)
    train_df, test_df = df[df["date_time"] < cutoff], df[df["date_time"] > cutoff]
    pipe = build_pipeline().fit(train_df[FEATURES], train_df["congestion"])
    predicted = pipe.predict(test_df[FEATURES])
    truth = test_df["congestion"]

    names = [n.split("__")[1] for n in pipe["prep"].get_feature_names_out()]
    bundle = {
        "pipeline": pipe,
        "accuracy": accuracy_score(truth, predicted),
        "baseline": float((truth == train_df["congestion"].mode()[0]).mean()),
        "report": classification_report(truth, predicted, labels=LABELS,
                                        output_dict=True, zero_division=0),
        "matrix": confusion_matrix(truth, predicted, labels=LABELS),
        "importance": dict(zip(names, pipe["model"].feature_importances_)),
        "train_rows": len(train_df), "test_rows": len(test_df),
        "sklearn_version": sklearn.__version__,
    }
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, MODEL_PATH, compress=3)
    print(f"\nAccuracy: {bundle['accuracy']:.4f} (baseline {bundle['baseline']:.4f})")
    print(classification_report(truth, predicted, labels=LABELS, zero_division=0))
    print("Confusion matrix:\n", bundle["matrix"])
    print("Model saved to", MODEL_PATH)
    return bundle


if __name__ == "__main__":
    train()
