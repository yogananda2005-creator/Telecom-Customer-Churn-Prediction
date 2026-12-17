"""Split the data and tune the four required classifiers with the same CV protocol."""

from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.tree import DecisionTreeClassifier

from src.preprocessing.preprocessing_pipeline import build_pipeline

# Listed from simplest to most complex; model selection relies on this order.
CANDIDATES = ["Logistic Regression", "Decision Tree", "Gradient Boosting", "Random Forest"]
WEIGHTS = [None, "balanced"]


def candidates(seed: int) -> dict:
    return {
        "Logistic Regression": (
            LogisticRegression(max_iter=5000),
            {"model__alpha": [100.0, 10.0, 1.0, 0.1], "model__class_weight": WEIGHTS},
        ),
        "Decision Tree": (
            DecisionTreeClassifier(random_state=seed),
            {
                "model__max_depth": [2, 3, 5],
                "model__min_samples_leaf": [10, 30],
                "model__class_weight": WEIGHTS,
            },
        ),
        "Gradient Boosting": (
            GradientBoostingClassifier(random_state=seed),
            {
                "model__n_estimators": [50, 150],
                "model__learning_rate": [0.03, 0.1],
                "model__max_depth": [1, 2],
            },
        ),
        "Random Forest": (
            RandomForestClassifier(random_state=seed, n_estimators=200),
            {
                "model__max_depth": [3, 6, None],
                "model__min_samples_leaf": [5, 20],
                "model__class_weight": WEIGHTS,
            },
        ),
    }


def split(df, cfg):
    """Stratified hold-out. The same seed and data always give the same rows."""
    y = df["churn"].astype(int)
    X = df.drop(columns=["churn"])
    return train_test_split(
        X,
        y,
        test_size=cfg["training"]["test_size"],
        stratify=y,
        random_state=cfg["training"]["random_seed"],
    )


def folds(cfg):
    return StratifiedKFold(
        cfg["training"]["cv_folds"], shuffle=True, random_state=cfg["training"]["random_seed"]
    )


def train_all(X, y, cfg, names=None) -> dict:
    results = {}
    for name, (model, grid) in candidates(cfg["training"]["random_seed"]).items():
        if names and name not in names:
            continue
        search = GridSearchCV(
            build_pipeline(cfg["features"], model),
            grid,
            cv=folds(cfg),
            n_jobs=-1,
            scoring={"average_precision": "average_precision", "roc_auc": "roc_auc"},
            refit=cfg["training"]["scoring"],
            error_score="raise",
        )
        search.fit(X, y)
        best, cv = search.best_index_, search.cv_results_
        results[name] = {
            "estimator": search.best_estimator_,
            "params": {k.replace("model__", ""): v for k, v in search.best_params_.items()},
            **{
                f"cv_{metric}_{stat}": float(cv[f"{stat}_test_{metric}"][best])
                for metric in ("average_precision", "roc_auc")
                for stat in ("mean", "std")
            },
        }
    return results
