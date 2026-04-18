import yaml
import importlib
import pickle
import os
import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder
from sklearn.base import TransformerMixin

class DenseTransformer(TransformerMixin):
    def fit(self, X, y=None, **fit_params):
        return self
    def transform(self, X, y=None, **fit_params):
        return X.toarray()

df = pd.read_csv("spamham.csv")
df.columns = df.columns.str.strip()
df = df[["message", "label"]].dropna()

le = LabelEncoder()
df["label"] = le.fit_transform(df["label"])

X_train, X_test, y_train, y_test = train_test_split(
    df["message"], df["label"], test_size=0.2, random_state=42
)

with open("config/model.yaml", "r") as f:
    config = yaml.safe_load(f)

grid_config = config["grid_search"]
model_configs = config["model_selection"]
best_model, best_score, best_model_name = None, 0, ""

for module_key, model_def in model_configs.items():
    class_name = model_def["class"]
    module_name = model_def["module"]
    param_grid = model_def["search_param_grid"]
    try:
        model_class = getattr(importlib.import_module(module_name), class_name)
        steps = [("tfidf", TfidfVectorizer())]
        if class_name in ["GaussianNB"]:
            steps.append(("to_dense", DenseTransformer()))
        steps.append(("clf", model_class()))
        pipeline = Pipeline(steps)
        gs = GridSearchCV(
            pipeline,
            {f"clf__{k}": v for k, v in param_grid.items()},
            cv=grid_config["params"]["cv"],
            verbose=grid_config["params"]["verbose"],
            n_jobs=-1
        )
        print(f"Training: {class_name}")
        gs.fit(X_train, y_train)
        print(f"Score: {gs.best_score_}")
        if gs.best_score_ > best_score:
            best_score, best_model, best_model_name = gs.best_score_, gs.best_estimator_, class_name
    except Exception as e:
        print(f"Skipping {class_name}: {e}")

if best_model:
    os.makedirs("artifacts", exist_ok=True)
    pickle.dump(best_model, open("artifacts/best_model.pkl", "wb"))
    print(f"Best: {best_model_name} score={best_score}")
    print("Saved to artifacts/best_model.pkl")
else:
    print("No model trained. Check model.yaml")