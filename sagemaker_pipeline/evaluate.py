import argparse
import json
import os
import tarfile

import pandas as pd
import xgboost as xgb
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-tar", required=True)
    parser.add_argument("--test-csv", required=True)
    parser.add_argument("--output-dir", default="/opt/ml/processing/evaluation")
    args = parser.parse_args()

    os.makedirs("/tmp/model_extract", exist_ok=True)
    with tarfile.open(args.model_tar, "r:gz") as tar:
        tar.extractall("/tmp/model_extract")

    # Standard SageMaker XGBoost built-in artifact filename is 'xgboost-model'
    model_file = os.path.join("/tmp/model_extract", "xgboost-model")
    booster = xgb.Booster()
    booster.load_model(model_file)

    df = pd.read_csv(args.test_csv, header=None)
    y_test = df.iloc[:, 0].values
    X_test = df.iloc[:, 1:].values

    dtest = xgb.DMatrix(X_test)
    y_prob = booster.predict(dtest)
    y_pred = (y_prob >= 0.5).astype(int)

    roc_auc = float(roc_auc_score(y_test, y_prob))
    report = {
        "binary_classification_metrics": {
            "roc_auc": {"value": roc_auc},
            "f1": {"value": float(f1_score(y_test, y_pred))},
            "precision": {"value": float(precision_score(y_test, y_pred))},
            "recall": {"value": float(recall_score(y_test, y_pred))},
            "accuracy": {"value": float(accuracy_score(y_test, y_pred))},
        }
    }

    os.makedirs(args.output_dir, exist_ok=True)
    out_path = os.path.join(args.output_dir, "evaluation.json")
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)

    print("Evaluation metrics:", json.dumps(report, indent=2))


if __name__ == "__main__":
    main()