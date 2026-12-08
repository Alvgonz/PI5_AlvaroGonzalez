import joblib
from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline

from sklearn.model_selection import (
    StratifiedKFold,
    cross_validate
)

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    make_scorer
)

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier,
    AdaBoostClassifier
)

from src.ft_engineering import (
    prepare_data,
    build_preprocessor,
    RANDOM_STATE
)


N_SPLITS = 10

ROOT_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT_DIR / "model.joblib"

def build_models():
    """Define los modelos candidatos para el entrenamiento."""

    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            random_state=RANDOM_STATE
        ),

        "Decision Tree": DecisionTreeClassifier(
            random_state=RANDOM_STATE
        ),

        "Random Forest": RandomForestClassifier(
            random_state=RANDOM_STATE
        ),

        "Gradient Boosting": GradientBoostingClassifier(
            random_state=RANDOM_STATE
        ),

        "AdaBoost": AdaBoostClassifier(
            random_state=RANDOM_STATE
        )
    }

    return models

def summarize_classification(y_true, y_pred):
    """Calcula las métricas de clasificación enfocadas en la clase 0."""

    return {
        "accuracy": accuracy_score(y_true, y_pred),

        "precision": precision_score(
            y_true, y_pred, pos_label=0, zero_division=0
        ),

        "recall": recall_score(
            y_true, y_pred, pos_label=0, zero_division=0
        ),

        "f1": f1_score(
            y_true, y_pred, pos_label=0, zero_division=0
        )
    }

def build_model(classifier):
    """Construye el pipeline completo de clasificación."""

    model = Pipeline(steps=[
        ("preprocessor", build_preprocessor()),
        ("classifier", classifier)
    ])

    return model

def train_and_select_model(X_train, y_train):
    """Compara modelos mediante validación cruzada y selecciona el mejor."""

    models = build_models()

    cv = StratifiedKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    results = []

    for name, classifier in models.items():

        print(f"Evaluando: {name}")

        model = build_model(classifier)

        cv_results = cross_validate(
            model,
            X_train,
            y_train,
            cv=cv,
            scoring=SCORING_METRICS,
            n_jobs=-1
        )

        results.append({
            "model": name,
            "accuracy": np.mean(cv_results["test_accuracy"]),
            "precision": np.mean(cv_results["test_precision"]),
            "recall": np.mean(cv_results["test_recall"]),
            "f1": np.mean(cv_results["test_f1"]),
            "roc_auc": np.mean(cv_results["test_roc_auc"]),
            "roc_auc_std": np.std(cv_results["test_roc_auc"])
        })

    # Crear tabla comparativa
    results_df = pd.DataFrame(results)

    # Ordenar según ROC-AUC
    results_df = results_df.sort_values(
        by="roc_auc",
        ascending=False
    ).reset_index(drop=True)

    # Seleccionar el mejor modelo
    best_model_name = results_df.loc[0, "model"]

    best_model = build_model(models[best_model_name])

    # Entrenar con todo el conjunto de entrenamiento
    best_model.fit(X_train, y_train)

    return best_model, best_model_name, results_df

SCORING_METRICS = {
    "accuracy": "accuracy",

    "precision": make_scorer(
        precision_score, pos_label=0, zero_division=0
    ),

    "recall": make_scorer(
        recall_score, pos_label=0, zero_division=0
    ),

    "f1": make_scorer(
        f1_score, pos_label=0, zero_division=0
    ),

    "roc_auc": "roc_auc"
}

def save_model(model, model_name, results_df):
    """Serializa el modelo y sus metadatos."""

    artifact = {
        "model": model,
        "model_name": model_name,
        "cv_results": results_df
    }

    joblib.dump(artifact, MODEL_PATH)

    print(f"\nModelo guardado en: {MODEL_PATH}")

if __name__ == "__main__":

    X_train, X_test, y_train, y_test = prepare_data()

    best_model, best_model_name, results_df = train_and_select_model(
        X_train,
        y_train
    )

    print("\nResultados de validación cruzada:")
    print(results_df.round(4).to_string(index=False))

    print(f"\nMejor modelo: {best_model_name}")

    save_model(
        best_model,
        best_model_name,
        results_df
    )