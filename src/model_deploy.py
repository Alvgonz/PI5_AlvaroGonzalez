import pandas as pd
import numpy as np

from pydantic import BaseModel, Field, ConfigDict

from pathlib import Path
from contextlib import asynccontextmanager

import joblib

from fastapi import FastAPI

from src.ft_engineering import (
    NUMERIC_FEATURES,
    CATEGORICAL_FEATURES
)


ROOT_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT_DIR / "model.joblib"

FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

class CreditRecord(BaseModel):
    """Variables de entrada para una predicción."""

    model_config = ConfigDict(
        extra="forbid",
        allow_inf_nan=False
    )

    # Variables numéricas
    capital_prestado: float | None
    plazo_meses: float
    edad_cliente: float
    salario_cliente: float | None
    total_otros_prestamos: float | None
    cuota_pactada: float | None
    puntaje_datacredito: float
    cant_creditosvigentes: float | None
    huella_consulta: float | None
    saldo_mora: float | None
    saldo_total: float | None
    saldo_principal: float | None
    creditos_sectorFinanciero: float | None
    creditos_sectorCooperativo: float | None
    creditos_sectorReal: float | None
    promedio_ingresos_datacredito: float | None

    # Variables categóricas
    tipo_credito: int
    tipo_laboral: str | None
    tendencia_ingresos: str | None

class PredictionRequest(BaseModel):
    """Solicitud de predicción por lotes."""

    records: list[CreditRecord] = Field(
        min_length=1,
        max_length=1000
    )

class PredictionResult(BaseModel):
    """Resultado de predicción de un cliente."""

    prediction: int
    probability_default: float
    probability_payment: float


class PredictionResponse(BaseModel):
    """Respuesta de predicción por lotes."""

    model_name: str
    n_records: int
    predictions: list[PredictionResult]


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Carga el modelo al iniciar la API."""

    artifact = joblib.load(MODEL_PATH)

    app.state.model = artifact["model"]
    app.state.model_name = artifact["model_name"]
    app.state.cv_results = artifact["cv_results"]

    yield

    app.state.model = None


app = FastAPI(
    title="Credit Risk Prediction API",
    description=(
        "API para la predicción del cumplimiento "
        "de pagos de créditos."
    ),
    version="1.4.0",
    lifespan=lifespan
)


@app.get("/")
def root():
    """Información general de la API."""

    return {
        "message": "Credit Risk Prediction API",
        "version": app.version,
        "documentation": "/docs"
    }


@app.get("/health")
def health():
    """Verifica el estado del servicio."""

    return {
        "status": "ok",
        "model_loaded": app.state.model is not None
    }


@app.get("/model/info")
def model_info():
    """Retorna información del modelo desplegado."""

    return {
        "model_name": app.state.model_name,
        "features": FEATURES,
        "n_features": len(FEATURES),
        "classes": app.state.model.classes_.tolist(),
        "target": "Pago_atiempo"
    }

@app.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest):
    """Genera predicciones individuales o por lotes."""

    model = app.state.model

    # Convertir los registros a un DataFrame
    X_batch = pd.DataFrame(
        [record.model_dump() for record in request.records],
        columns=FEATURES
    )

    # Normalizar valores nulos
    X_batch = X_batch.replace({None: np.nan})

    # Generar predicciones
    predictions = model.predict(X_batch)
    probabilities = model.predict_proba(X_batch)

    # Identificar las posiciones de las clases
    default_index = np.where(model.classes_ == 0)[0][0]
    payment_index = np.where(model.classes_ == 1)[0][0]

    # Construir resultados
    results = []

    for i in range(len(X_batch)):

        results.append(
            PredictionResult(
                prediction=int(predictions[i]),
                probability_default=float(
                    probabilities[i, default_index]
                ),
                probability_payment=float(
                    probabilities[i, payment_index]
                )
            )
        )

    return PredictionResponse(
        model_name=app.state.model_name,
        n_records=len(X_batch),
        predictions=results
    )

@app.get("/model/metrics")
def model_metrics():
    """Retorna las métricas de validación cruzada."""

    return {
        "model_name": app.state.model_name,
        "cv_results": (
            app.state.cv_results.to_dict(
                orient="records"
            )
        )
    }