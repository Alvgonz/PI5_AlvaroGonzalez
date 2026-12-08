import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

from pathlib import Path
from scipy.stats import ks_2samp, chi2_contingency
from scipy.spatial.distance import jensenshannon

from src.ft_engineering import (
    prepare_data,
    NUMERIC_FEATURES,
    CATEGORICAL_FEATURES
)

import os
import json
import requests

# ================================
# 1. Configuración
# ================================

st.set_page_config(
    page_title="Monitoreo del Modelo Crediticio",
    layout="wide"
)

ROOT_DIR = Path(__file__).resolve().parent.parent

API_URL = os.getenv(
    "API_URL",
    "http://127.0.0.1:8000"
).rstrip("/")

API_TIMEOUT = 30

MONITOR_LOG = ROOT_DIR / "monitoring_log.csv"

SAMPLE_SIZE = 200

DRIFT_THRESHOLDS = {
    "KS": {
        "moderate": 0.15,
        "significant": 0.25
    },
    "PSI": {
        "moderate": 0.10,
        "significant": 0.25
    },
    "JSD": {
        "moderate": 0.10,
        "significant": 0.30
    },
    "CHI2": {
        "alpha": 0.05
    }
}

TREND_WINDOW = 5
PERSISTENCE_WINDOW = 3

ABRUPT_CHANGE_THRESHOLDS = {
    "KS": 0.10,
    "PSI": 0.15,
    "JSD": 0.10
}

# ================================
# 2. Carga de datos y modelo
# ================================

@st.cache_data
def load_data():
    """Carga los datos de referencia y monitoreo."""

    X_train, X_test, y_train, y_test = prepare_data()

    return X_train, X_test, y_train, y_test


@st.cache_data(ttl=60)
def load_model_info():
    """Recupera la información del modelo desplegado."""

    response = requests.get(
        f"{API_URL}/model/metrics",
        timeout=API_TIMEOUT
    )

    response.raise_for_status()

    data = response.json()

    return (
        data["model_name"],
        pd.DataFrame(data["cv_results"])
    )


X_ref, X_new, y_ref, y_new = load_data()

try:
    model_name, results_df = load_model_info()

except requests.exceptions.RequestException as error:

    st.error(
        "No fue posible establecer conexión "
        "con la API de predicción."
    )

    st.caption(str(error))

    st.stop()

# ================================
# 3. Interfaz de Streamlit
# ================================

st.title("Monitoreo del Modelo Crediticio")

st.markdown(
    "Sistema de monitoreo de predicciones "
    "y detección de Data Drift."
)

st.subheader("Información del modelo")

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric("Modelo seleccionado", model_name)

with col2:
    st.metric("Datos de referencia", len(X_ref))

with col3:
    st.metric("Datos de monitoreo", len(X_new))

with col4:
    st.metric("Variables monitoreadas", X_ref.shape[1])

st.subheader("Resultados de validación cruzada")

st.dataframe(results_df.round(4))

# ================================
# 3. Muestreo y predicciones
# ================================

def sample_data(data, sample_size):
    """Selecciona una muestra de la población de monitoreo."""

    sample_size = min(sample_size, len(data))

    return data.sample(
        n=sample_size,
        replace=False
    ).copy()

def simulate_drift(data, scenario):
    """Simula cambios en la población de monitoreo."""

    data = data.copy()

    if scenario == "Drift moderado":

        data["salario_cliente"] *= 0.80
        data["capital_prestado"] *= 1.25
        data["edad_cliente"] += 5

    elif scenario == "Drift significativo":

        data["salario_cliente"] *= 0.50
        data["capital_prestado"] *= 2
        data["edad_cliente"] += 15

    return data

def get_predictions(X_batch):
    """Obtiene predicciones mediante la API."""

    records = json.loads(
        X_batch.to_json(orient="records")
    )

    response = requests.post(
        f"{API_URL}/predict",
        json={"records": records},
        timeout=API_TIMEOUT
    )

    response.raise_for_status()

    results = response.json()["predictions"]

    predictions = np.array([
        record["prediction"]
        for record in results
    ])

    probabilities = np.array([
        record["probability_default"]
        for record in results
    ])

    return predictions, probabilities

def log_predictions(X_batch, predictions, probabilities):
    """Registra los datos y predicciones de cada muestra."""

    log_df = X_batch.copy()

    log_df["prediction"] = predictions
    log_df["probability_default"] = probabilities
    log_df["timestamp"] = pd.Timestamp.now()

    log_df.to_csv(
        MONITOR_LOG,
        mode="a",
        header=not MONITOR_LOG.exists() or MONITOR_LOG.stat().st_size == 0,
        index=False
    )

    return log_df

# ================================
# Muestreo de monitoreo
# ================================

st.sidebar.header("Configuración de monitoreo")

sample_size = st.sidebar.slider(
    "Tamaño de muestra",
    min_value=50,
    max_value=500,
    value=SAMPLE_SIZE,
    step=50
)

scenario = st.sidebar.selectbox(
    "Escenario de simulación",
    [
        "Sin drift",
        "Drift moderado",
        "Drift significativo"
    ]
)

def run_monitoring_cycle():
    """Ejecuta un ciclo de monitoreo del modelo."""

    X_batch = sample_data(X_new, sample_size)
    X_batch = simulate_drift(X_batch, scenario)

    try:
        predictions, probabilities = get_predictions(
            X_batch
        )

    except requests.exceptions.RequestException as error:

        st.error(
            "No fue posible obtener las predicciones "
            "desde la API."
        )

        st.caption(str(error))

        return None

    log_predictions(
        X_batch,
        predictions,
        probabilities
    )

    return len(X_batch)

automatic_monitoring = st.sidebar.checkbox(
    "Activar monitoreo automático",
    value=False
)

monitoring_interval = st.sidebar.selectbox(
    "Intervalo de monitoreo",
    options=[10, 30, 60, 300],
    index=1,
    format_func=lambda seconds: (
        f"{seconds} segundos"
        if seconds < 60
        else f"{seconds // 60} minuto(s)"
    )
)

manual_monitoring = st.sidebar.button(
    "Generar nuevas predicciones"
)

@st.fragment(
    run_every=(
        monitoring_interval
        if automatic_monitoring
        else None
    )
)
def monitoring_scheduler():

    now = pd.Timestamp.now()

    last_monitoring = st.session_state.get(
        "last_monitoring"
    )

    automatic_execution = (
        automatic_monitoring
        and (
            last_monitoring is None
            or (
                now - last_monitoring
            ).total_seconds() >= monitoring_interval
        )
    )

    if manual_monitoring or automatic_execution:

        records = run_monitoring_cycle()

        if records is not None:

            st.session_state["last_monitoring"] = now
            st.session_state["last_records"] = records

            st.rerun(scope="app")

monitoring_scheduler()

if automatic_monitoring:

    st.sidebar.success(
        f"Monitoreo activo cada "
        f"{monitoring_interval} segundos."
    )

else:

    st.sidebar.info("Monitoreo manual.")


if "last_monitoring" in st.session_state:

    st.sidebar.caption(
        "Última ejecución: "
        f"{st.session_state['last_monitoring']:%H:%M:%S}"
    )

    st.sidebar.caption(
        "Predicciones del último lote: "
        f"{st.session_state['last_records']}"
    )

# ================================
# 4. Detección de Data Drift
# ================================

def calculate_ks(reference, current):
    """Calcula el estadístico KS y su p-value."""

    reference = reference.dropna()
    current = current.dropna()

    if reference.empty or current.empty:
        return np.nan, np.nan

    statistic, p_value = ks_2samp(
        reference,
        current
    )

    return statistic, p_value

def classify_drift(metric, value):
    """Clasifica el drift según los umbrales definidos."""

    if pd.isna(value):
        return "No evaluable"

    thresholds = DRIFT_THRESHOLDS[metric]

    if metric == "CHI2":
        if value <= thresholds["alpha"]:
            return "Significativo"

        return "Estable"

    if value > thresholds["significant"]:
        return "Significativo"

    if value >= thresholds["moderate"]:
        return "Moderado"

    return "Estable"

def get_overall_status(statuses):
    """Determina el nivel general de drift de una variable."""

    if "Significativo" in statuses:
        return "Significativo"

    if "Moderado" in statuses:
        return "Moderado"

    if "Estable" in statuses:
        return "Estable"

    return "No evaluable"

def calculate_drift(reference, current):
    """Calcula las métricas de drift para todas las variables."""

    results = []

    for feature in NUMERIC_FEATURES + CATEGORICAL_FEATURES:

        ref = reference[feature]
        cur = current[feature]

        categorical = feature in CATEGORICAL_FEATURES

        ks = np.nan
        ks_p_value = np.nan
        chi2 = np.nan
        chi2_p_value = np.nan

        statuses = []

        # Métricas comunes
        psi = calculate_psi(ref, cur, categorical=categorical)
        jsd = calculate_jsd(ref, cur, categorical=categorical)

        statuses.append(classify_drift("PSI", psi))
        statuses.append(classify_drift("JSD", jsd))

        # Métricas específicas según el tipo de variable
        if categorical:

            chi2, chi2_p_value = calculate_chi2(ref, cur)

            statuses.append(
                classify_drift("CHI2", chi2_p_value)
            )

        else:

            ks, ks_p_value = calculate_ks(ref, cur)

            statuses.append(
                classify_drift("KS", ks)
            )

        results.append({
            "variable": feature,
            "tipo": "Categórica" if categorical else "Numérica",
            "KS": ks,
            "KS_p_value": ks_p_value,
            "PSI": psi,
            "JSD": jsd,
            "CHI2": chi2,
            "CHI2_p_value": chi2_p_value,
            "estado": get_overall_status(statuses)
        })

    return pd.DataFrame(results)

def calculate_drift_history(reference, logged_data):

    history = []

    for timestamp, batch in logged_data.groupby("timestamp"):

        drift_report = calculate_drift(
            reference,
            batch
        )

        drift_report["timestamp"] = timestamp
        drift_report["sample_size"] = len(batch)

        history.append(drift_report)

    if not history:
        return pd.DataFrame()

    history = pd.concat(history, ignore_index=True)

    history["timestamp"] = pd.to_datetime(
        history["timestamp"]
    )

    return history.sort_values("timestamp")

def analyze_drift_trend(history, variable, metric):
    """
    Analiza la evolución temporal de una métrica de drift.

    Detecta:
    - Tendencias crecientes y decrecientes.
    - Cambios abruptos.
    - Drift significativo persistente.
    """

    data = (
        history.loc[history["variable"] == variable]
        .sort_values("timestamp")
        .dropna(subset=[metric])
    )

    values = data[metric].to_numpy()

    result = {
        "trend": "Datos insuficientes",
        "slope": None,
        "change": None,
        "abrupt_change": False,
        "persistent_drift": None
    }

    if metric not in ABRUPT_CHANGE_THRESHOLDS:
        return result

    abrupt_threshold = ABRUPT_CHANGE_THRESHOLDS[metric]
    critical_threshold = DRIFT_THRESHOLDS[metric]["significant"]

    # Detección de cambios abruptos
    if len(values) >= 2:
        change = values[-1] - values[-2]

        result["change"] = float(change)
        result["abrupt_change"] = bool(
            abs(change) >= abrupt_threshold
        )

    # Detección de tendencias
    if len(values) >= TREND_WINDOW:
        recent_values = values[-TREND_WINDOW:]
        x = np.arange(TREND_WINDOW)

        slope = np.polyfit(x, recent_values, 1)[0]

        trend_threshold = abrupt_threshold / (TREND_WINDOW - 1)

        result["slope"] = float(slope)

        if slope >= trend_threshold:
            result["trend"] = "Creciente"

        elif slope <= -trend_threshold:
            result["trend"] = "Decreciente"

        else:
            result["trend"] = "Estable"

    # Detección de drift persistente
    if len(values) >= PERSISTENCE_WINDOW:
        recent_values = values[-PERSISTENCE_WINDOW:]

        result["persistent_drift"] = bool(
            np.all(recent_values > critical_threshold)
        )

    return result

def plot_drift_history(history, feature, metric):

    feature_history = history[
        history["variable"] == feature
    ].sort_values("timestamp")

    fig = px.line(
        feature_history,
        x="timestamp",
        y=metric,
        markers=True,
        title=f"Evolución de {metric} - {feature}",
        hover_data=["sample_size", "estado"]
    )

    if metric in ABRUPT_CHANGE_THRESHOLDS:

        moderate = DRIFT_THRESHOLDS[metric]["moderate"]
        significant = DRIFT_THRESHOLDS[metric]["significant"]

        fig.add_hline(
            y=moderate,
            line_dash="dash",
            line_color="orange",
            annotation_text="Umbral moderado"
        )

        fig.add_hline(
            y=significant,
            line_dash="dash",
            line_color="red",
            annotation_text="Umbral significativo"
        )

    elif metric == "CHI2_p_value":

        fig.add_hline(
            y=DRIFT_THRESHOLDS["CHI2"]["alpha"],
            line_dash="dash",
            line_color="red",
            annotation_text="Umbral de significancia"
        )

    fig.update_layout(
        xaxis_title="Fecha de monitoreo",
        yaxis_title=metric,
        hovermode="x unified"
    )

    return fig

def get_distributions(reference, current, categorical=False, bins=10):
    """Construye distribuciones de probabilidades comparables."""

    if reference.dropna().empty or current.dropna().empty:
        return None, None

    if categorical:

        reference = reference.astype("string").fillna("Sin información")
        current = current.astype("string").fillna("Sin información")

    else:

        reference = reference.dropna()
        current = current.dropna()

        # Intervalos definidos mediante cuantiles
        edges = np.unique(
            np.quantile(reference, np.linspace(0, 1, bins + 1))
        )

        # Manejar variables constantes
        if len(edges) == 1:
            edges = np.array([-np.inf, edges[0], np.inf])
        else:
            edges[0] = -np.inf
            edges[-1] = np.inf

        reference = pd.cut(
            reference, bins=edges, include_lowest=True
        )

        current = pd.cut(
            current, bins=edges, include_lowest=True
        )

    # Obtener proporciones
    ref_dist = reference.value_counts(normalize=True)
    cur_dist = current.value_counts(normalize=True)

    # Alinear intervalos o categorías
    ref_dist, cur_dist = ref_dist.align(
        cur_dist,
        join="outer",
        fill_value=0
    )

    return ref_dist.to_numpy(), cur_dist.to_numpy()

def calculate_psi(reference, current, categorical=False, bins=10):
    """Calcula el Population Stability Index."""

    ref_dist, cur_dist = get_distributions(
        reference,
        current,
        categorical=categorical,
        bins=bins
    )

    if ref_dist is None or cur_dist is None:
        return np.nan

    epsilon = 1e-6

    ref_dist = np.clip(ref_dist, epsilon, None)
    cur_dist = np.clip(cur_dist, epsilon, None)

    ref_dist = ref_dist / ref_dist.sum()
    cur_dist = cur_dist / cur_dist.sum()

    psi = np.sum(
        (cur_dist - ref_dist) *
        np.log(cur_dist / ref_dist)
    )

    return psi

def calculate_jsd(reference, current, categorical=False, bins=10):
    """Calcula la divergencia Jensen-Shannon."""

    ref_dist, cur_dist = get_distributions(
        reference,
        current,
        categorical=categorical,
        bins=bins
    )

    if ref_dist is None or cur_dist is None:
        return np.nan

    jsd = jensenshannon(
        ref_dist,
        cur_dist,
        base=2
    ) ** 2

    return jsd

def calculate_chi2(reference, current):
    """Calcula el estadístico Chi-cuadrado y su p-value."""

    if reference.empty or current.empty:
        return np.nan, np.nan

    reference = reference.astype("string").fillna("Sin información")
    current = current.astype("string").fillna("Sin información")

    ref_counts = reference.value_counts()
    cur_counts = current.value_counts()

    ref_counts, cur_counts = ref_counts.align(
        cur_counts,
        join="outer",
        fill_value=0
    )

    contingency_table = np.array([
        ref_counts.to_numpy(),
        cur_counts.to_numpy()
    ])

    if contingency_table.shape[1] < 2:
        return np.nan, np.nan

    statistic, p_value, dof, expected = chi2_contingency(
        contingency_table,
        correction=False
    )

    if (expected < 5).any():
        return statistic, np.nan

    return statistic, p_value

def color_status(value):
    """Asigna colores según el nivel de drift."""

    colors = {
        "Estable": "#16a34a",
        "Moderado": "#ca8a04",
        "Significativo": "#dc2626",
        "No evaluable": "#64748b"
    }

    color = colors.get(value, "#64748b")

    return f"background-color: {color}; color: white"

def generate_recommendation(status):
    """Genera recomendaciones según el nivel de drift."""

    recommendations = {
        "Estable": (
            "Continuar con el monitoreo periódico."
        ),
        "Moderado": (
            "Investigar cambios en la distribución "
            "y aumentar la frecuencia de monitoreo."
        ),
        "Significativo": (
            "Investigar las causas del drift, evaluar "
            "el desempeño del modelo y considerar "
            "su reentrenamiento."
        ),
        "No evaluable": (
            "Revisar la calidad de los datos "
            "o aumentar el tamaño de muestra."
        )
    }

    return recommendations.get(status, "Sin recomendación")

def plot_distribution(
        reference,
        current,
        feature,
        limit_outliers=False
    ):
    """Compara las distribuciones histórica y actual."""

    ref = reference[feature]
    cur = current[feature]

    fig = go.Figure()

    if feature in CATEGORICAL_FEATURES:

        ref = ref.astype("string").fillna("Sin información")
        cur = cur.astype("string").fillna("Sin información")

        ref_dist = ref.value_counts(normalize=True)
        cur_dist = cur.value_counts(normalize=True)

        ref_dist, cur_dist = ref_dist.align(
            cur_dist,
            join="outer",
            fill_value=0
        )

        fig.add_trace(go.Bar(
            x=ref_dist.index,
            y=ref_dist.values * 100,
            name="Referencia",
            marker_color="#3b82f6"
        ))

        fig.add_trace(go.Bar(
            x=cur_dist.index,
            y=cur_dist.values * 100,
            name="Actual",
            marker_color="#f59e0b"
        ))

        fig.update_layout(barmode="group")

    else:

        ref = ref.dropna()
        cur = cur.dropna()

        if limit_outliers and not ref.empty:

            lower = ref.quantile(0.01)
            upper = ref.quantile(0.99)

            if lower < upper:

                ref = ref[ref.between(lower, upper)]
                cur = cur[cur.between(lower, upper)]

        combined = pd.concat([ref, cur])

        if not combined.empty:

            edges = np.histogram_bin_edges(
                combined,
                bins=30
            )

            common_bins = dict(
                start=edges[0],
                end=edges[-1],
                size=edges[1] - edges[0]
            )

            fig.add_trace(go.Histogram(
                x=ref,
                name="Referencia",
                histnorm="percent",
                xbins=common_bins,
                marker_color="#3b82f6",
                opacity=0.6
            ))

            fig.add_trace(go.Histogram(
                x=cur,
                name="Actual",
                histnorm="percent",
                xbins=common_bins,
                marker_color="#f59e0b",
                opacity=0.6
            ))

        fig.update_layout(barmode="overlay")

    fig.update_layout(
        title=f"Distribución de {feature}",
        xaxis_title=feature,
        yaxis_title="Frecuencia relativa (%)",
        legend_title="Población",
        height=450
    )

    return fig

# ================================
# 7. Visualización y análisis de resultados
# ================================

if MONITOR_LOG.exists() and MONITOR_LOG.stat().st_size > 0:

    logged_data = pd.read_csv(MONITOR_LOG)

    st.subheader("Registro de monitoreo")

    st.metric(
        "Total de predicciones registradas",
        len(logged_data)
    )

    st.dataframe(logged_data.tail(10))

    st.subheader("Detección de Data Drift")

    latest_timestamp = logged_data["timestamp"].max()

    current_data = logged_data[
        logged_data["timestamp"] == latest_timestamp
    ]

    drift_df = calculate_drift(X_ref, current_data)

    stable_count = (
        drift_df["estado"] == "Estable"
    ).sum()

    moderate_count = (
        drift_df["estado"] == "Moderado"
    ).sum()

    significant_count = (
        drift_df["estado"] == "Significativo"
    ).sum()

    unavailable_count = (
        drift_df["estado"] == "No evaluable"
    ).sum()

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Variables estables", stable_count)
    col2.metric("Drift moderado", moderate_count)
    col3.metric("Drift significativo", significant_count)
    col4.metric("No evaluables", unavailable_count)

    st.caption(
        f"Último lote: {latest_timestamp} | "
        f"Observaciones: {len(current_data)}"
    )

    st.dataframe(
        drift_df.style
        .format(precision=4, na_rep="—")
        .map(color_status, subset=["estado"]),
        hide_index=True
    )

    st.subheader("Alertas y recomendaciones")

    alerts_df = drift_df[
        drift_df["estado"] != "Estable"
    ]

    if alerts_df.empty:

        st.success(
            "No se detectaron cambios relevantes "
            "en las métricas evaluadas."
        )

    else:

        for _, row in alerts_df.iterrows():

            feature = row["variable"]
            status = row["estado"]

            recommendation = generate_recommendation(status)

            message = (
                f"**{feature} — {status}:** "
                f"{recommendation}"
            )

            if status == "Significativo":
                st.error(message)

            elif status == "Moderado":
                st.warning(message)

            else:
                st.info(message)

    st.subheader("Comparación de distribuciones")

    selected_feature = st.selectbox(
        "Seleccionar variable",
        NUMERIC_FEATURES + CATEGORICAL_FEATURES
    )

    limit_outliers = False

    if selected_feature in NUMERIC_FEATURES:

        limit_outliers = st.checkbox(
            "Limitar visualización a percentiles 1 y 99",
            value=False
        )

    fig = plot_distribution(
        X_ref,
        current_data,
        selected_feature,
        limit_outliers=limit_outliers
    )

    feature_metrics = drift_df.loc[
        drift_df["variable"] == selected_feature
    ].iloc[0]

    col1, col2, col3, col4 = st.columns(4)

    if selected_feature in NUMERIC_FEATURES:

        col1.metric(
            "KS",
            f"{feature_metrics['KS']:.4f}"
        )

    else:

        p_value = feature_metrics["CHI2_p_value"]

        col1.metric(
            "Chi² (p-value)",
            f"{p_value:.4f}" if pd.notna(p_value)
            else "No evaluable"
        )

    col2.metric("PSI", f"{feature_metrics['PSI']:.4f}")
    col3.metric("JSD", f"{feature_metrics['JSD']:.4f}")
    col4.metric("Estado", feature_metrics["estado"])

    st.plotly_chart(fig, width="stretch")

    if limit_outliers:

        st.caption(
            "Visualización limitada a los percentiles "
            "1 y 99 de la población de referencia. "
            "Las métricas de drift utilizan todos los datos. "
            "Las frecuencias del gráfico se normalizan "
            "sobre las observaciones visibles."
        )

    st.subheader("Evolución temporal del Data Drift")

    drift_history = calculate_drift_history(
        X_ref,
        logged_data
    )

    col1, col2 = st.columns(2)

    with col1:

        temporal_feature = st.selectbox(
            "Variable a monitorear",
            options=drift_history["variable"].unique(),
            key="temporal_feature"
        )

    with col2:

        if temporal_feature in NUMERIC_FEATURES:

            available_metrics = ["KS", "PSI", "JSD"]

        else:

            available_metrics = [
                "PSI", "JSD", "CHI2_p_value"
            ]

        temporal_metric = st.selectbox(
            "Métrica de drift",
            options=available_metrics,
            key="temporal_metric"
        )

    fig_history = plot_drift_history(
        drift_history,
        temporal_feature,
        temporal_metric
    )

    st.plotly_chart(
        fig_history,
        width="stretch"
    )

    st.subheader("Análisis del comportamiento temporal")

    if temporal_metric in ABRUPT_CHANGE_THRESHOLDS:

        trend_analysis = analyze_drift_trend(
            drift_history,
            temporal_feature,
            temporal_metric
        )

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Tendencia",
            trend_analysis["trend"]
        )

        change = trend_analysis["change"]

        col2.metric(
            "Última variación",
            f"{change:+.4f}" if change is not None
            else "No disponible"
        )

        persistent = trend_analysis["persistent_drift"]

        col3.metric(
            "Drift persistente",
            "Datos insuficientes" if persistent is None
            else "Sí" if persistent
            else "No"
        )

        st.caption(
            f"Tendencia: últimas {TREND_WINDOW} mediciones válidas. "
            "Variación: diferencia respecto a la medición anterior. "
            f"Persistencia: últimas {PERSISTENCE_WINDOW} "
            "mediciones válidas sobre el umbral significativo."
        )

        if trend_analysis["abrupt_change"]:

            if change > 0:

                st.warning(
                    "Se detectó un incremento abrupto "
                    "del drift respecto al lote anterior. "
                    "Se recomienda investigar sus causas."
                )

            else:

                st.info(
                    "Se detectó una disminución abrupta "
                    "del drift respecto al lote anterior."
                )

        if trend_analysis["persistent_drift"]:

            st.error(
                "Se detectó drift significativo durante "
                f"{PERSISTENCE_WINDOW} monitoreos consecutivos. "
                "Se recomienda evaluar el desempeño del "
                "modelo y considerar su reentrenamiento."
            )

        if trend_analysis["trend"] == "Creciente":

            st.warning(
                "La métrica presenta una tendencia creciente. "
                "Se recomienda aumentar la frecuencia "
                "de monitoreo."
            )

        elif trend_analysis["trend"] == "Decreciente":

            st.info(
                "La métrica presenta una tendencia decreciente."
            )

        elif trend_analysis["trend"] == "Estable":

            st.info(
                "La métrica no presenta una tendencia "
                "creciente o decreciente relevante."
            )

        else:

            st.info(
                f"Se necesitan al menos {TREND_WINDOW} "
                "mediciones válidas para evaluar la tendencia."
            )

    else:

        st.info(
            "El análisis de tendencias está disponible "
            "para las métricas KS, PSI y JSD."
        )
else:
    st.info(
        "Aún no existen registros de monitoreo. "
        "Genera un lote de predicciones o activa "
        "el monitoreo automático para comenzar."
    )