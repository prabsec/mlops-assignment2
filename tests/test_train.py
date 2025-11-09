import os
import joblib
from sklearn.linear_model import LogisticRegression
from src.train import load_config, build_pipeline, train_and_eval
from sklearn.datasets import load_digits

def test_config_loads_and_has_required_keys():
    cfg = load_config("config/config.json")
    params = cfg["model"]["params"]
    assert isinstance(params["C"], (int, float))
    assert isinstance(params["solver"], str)
    assert isinstance(params["max_iter"], int)

def test_model_creation_and_fit():
    cfg = load_config("config/config.json")
    pipe = build_pipeline(cfg)
    assert isinstance(pipe.named_steps["clf"], LogisticRegression)
    digits = load_digits()
    X, y = digits.data[:200], digits.target[:200]
    pipe.fit(X, y)
    assert hasattr(pipe.named_steps["clf"], "classes_")

def test_training_script_saves_model(tmp_path):
    cfg = load_config("config/config.json")
    cfg["artifacts_dir"] = str(tmp_path)
    model_path = train_and_eval(cfg)
    assert os.path.exists(model_path)
    model = joblib.load(model_path)
    assert isinstance(model.named_steps["clf"], LogisticRegression)
