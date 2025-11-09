# Inference utility for trained model
import argparse
import ast
import joblib
import numpy as np
from sklearn.datasets import load_digits

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="artifacts/model_train.pkl")
    p.add_argument("--index", type=int, default=0)
    p.add_argument("--pixels", type=str, default=None)
    return p.parse_args()

def main():
    args = parse_args()
    model = joblib.load(args.model)

    if args.pixels:
        try:
            if args.pixels.strip().startswith('['):
                arr = np.array(ast.literal_eval(args.pixels), dtype=float)
            else:
                arr = np.array([float(v) for v in args.pixels.split(',')], dtype=float)
        except Exception as e:
            raise SystemExit(f"Could not parse --pixels: {e}")
        if arr.size != 64:
            raise SystemExit("Expected exactly 64 values for --pixels.")
        X = arr.reshape(1, -1)
        print("Prediction:", model.predict(X)[0])
        print("Class probabilities:", model.predict_proba(X).round(4).tolist()[0])
    else:
        digits = load_digits()
        X, y = digits.data, digits.target
        idx = max(0, min(args.index, len(X)-1))
        print(f"Using dataset sample index {idx}, true label={y[idx]}")
        pred = model.predict(X[idx:idx+1])[0]
        print("Prediction:", pred)
        print("Class probabilities:", model.predict_proba(X[idx:idx+1]).round(4).tolist()[0])

if __name__ == "__main__":
    main()
