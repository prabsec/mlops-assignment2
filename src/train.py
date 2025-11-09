# Digits classification — Logistic Regression
# Trains from JSON config, prints loss/accuracy/F1, saves model.

import json
import argparse
import joblib
from pathlib import Path

from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, accuracy_score, f1_score


def load_config(cfg_path: str):
    with open(cfg_path, "r") as f:
        return json.load(f)


def build_pipeline(cfg):
    params = {
        "solver": cfg["model"]["params"]["solver"],
        "max_iter": int(cfg["model"]["params"]["max_iter"]),
        "C": float(cfg["model"]["params"]["C"]),
    }
    lr = LogisticRegression(**params)
    steps = [("scaler", StandardScaler()), ("clf", lr)] if cfg.get("scale_features", True) else [("clf", lr)]
    return Pipeline(steps)


def train_and_eval(cfg):
    digits = load_digits()
    X, y = digits.data, digits.target

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=cfg.get("test_size", 0.2), random_state=cfg.get("seed", 42), stratify=y
    )

    pipe = build_pipeline(cfg)
    pipe.fit(X_train, y_train)

    y_pred = pipe.predict(X_test)
    y_prob = pipe.predict_proba(X_test)

    print(f"Loss (log loss): {log_loss(y_test, y_prob):.4f}")
    print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
    print(f"F1 (macro): {f1_score(y_test, y_pred, average='macro'):.4f}")

    out_dir = Path(cfg.get("artifacts_dir", "artifacts"))
    out_dir.mkdir(parents=True, exist_ok=True)
    model_path = out_dir / cfg.get("model_filename", "model_train.pkl")
    joblib.dump(pipe, model_path)
    return model_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-c", "--config", default="config/config.json")
    args = parser.parse_args()

    cfg = load_config(args.config)
    train_and_eval(cfg)


if __name__ == "__main__":
    main()
