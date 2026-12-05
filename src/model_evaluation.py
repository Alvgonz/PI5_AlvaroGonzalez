import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    roc_auc_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    RocCurveDisplay
)

from src.ft_engineering import prepare_data

from src.model_training import (
    train_and_select_model,
    summarize_classification
)

def evaluate_model(model, X_test, y_test):

    y_pred = model.predict(X_test)

    y_proba = model.predict_proba(X_test)[:, 1]

    metrics = summarize_classification(y_test, y_pred)

    metrics["roc_auc"] = roc_auc_score(y_test, y_proba)

    return metrics

def plot_model_comparison(results_df):

    metrics = [
        "accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc"
    ]

    results_df.set_index("model")[metrics].plot(
        kind="bar",
        figsize=(12, 6),
        width=0.8
    )

    plt.title("Comparación de modelos - Validación cruzada")
    plt.xlabel("Modelo")
    plt.ylabel("Score")
    plt.ylim(0, 1)
    plt.xticks(rotation=25, ha="right")
    plt.legend(title="Métricas")
    plt.tight_layout()
    plt.show()

def plot_confusion_matrix(model, X_test, y_test):

    y_pred = model.predict(X_test)

    cm = confusion_matrix(
        y_test,
        y_pred,
        labels=[0, 1]
    )

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["Incumplimiento", "Pago a tiempo"]
    )

    display.plot(cmap="Blues")

    plt.title("Matriz de confusión - Testing")
    plt.tight_layout()
    plt.show()

def plot_roc_curve(model, X_test, y_test):

    # Probabilidad de incumplimiento (clase 0)
    y_proba = model.predict_proba(X_test)[:, 0]

    RocCurveDisplay.from_predictions(
        y_test,
        y_proba,
        pos_label=0,
        name="Modelo seleccionado"
    )

    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        color="gray",
        label="Clasificador aleatorio"
    )

    plt.title("Curva ROC - Testing")
    plt.legend()
    plt.tight_layout()
    plt.show()

def build_evaluation_summary(
    results_df,
    best_model_name,
    test_metrics
):

    metrics = [
        "accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc"
    ]

    cv_metrics = results_df.set_index("model").loc[
        best_model_name, metrics
    ]

    summary = pd.DataFrame({
        "cross_validation": cv_metrics,
        "test": pd.Series(test_metrics)
    })

    summary["difference"] = (
        summary["test"] - summary["cross_validation"]
    )

    return summary

if __name__ == "__main__":

    X_train, X_test, y_train, y_test = prepare_data()

    best_model, best_model_name, results_df = train_and_select_model(
        X_train,
        y_train
    )

    metrics = evaluate_model(
        best_model,
        X_test,
        y_test
    )

    print("\nComparación de modelos:")
    print(results_df.round(4).to_string(index=False))

    print(f"\nModelo seleccionado: {best_model_name}")

    summary = build_evaluation_summary(
        results_df,
        best_model_name,
        metrics
    )

    print("\nResumen de evaluación:")
    print(summary.round(4))

    # Visualizaciones
    plot_model_comparison(results_df)

    plot_confusion_matrix(
        best_model,
        X_test,
        y_test
    )

    plot_roc_curve(
        best_model,
        X_test,
        y_test
    )

    plt.show()