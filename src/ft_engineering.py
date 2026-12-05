import numpy as np
import pandas as pd

from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import train_test_split

TARGET = "Pago_atiempo"
RANDOM_STATE = 42
TEST_SIZE = 0.2

def cargarDatos():
    """Carga la base de datos original desde el archivo Excel."""

    ruta = Path(__file__).resolve().parent.parent
    ruta_excel = ruta / "Base_de_datos.xlsx"

    return pd.read_excel(ruta_excel)

def clean_data(df):
    """Aplica las reglas de limpieza definidas durante el EDA."""

    df = df.copy()

    # Unificación de valores nulos
    df = df.replace(
        ["", " ", "NaN", "nan", "NULL", "null", "None", "N/A"],
        np.nan
    )

    # Limpieza de tendencia de ingresos
    categorias_validas = [
        "Creciente",
        "Estable",
        "Decreciente"
    ]

    df["tendencia_ingresos"] = (
        df["tendencia_ingresos"]
        .where(df["tendencia_ingresos"].isin(categorias_validas))
        .fillna("Sin información")
    )

    # Edades inconsistentes
    df = df.loc[df["edad_cliente"] <= 120].copy()

    # Salarios iguales a cero
    df["salario_cliente"] = df["salario_cliente"].replace(
        0, np.nan
    )

    # Puntajes de Datacrédito inconsistentes
    mask_datacredito = (
        df["puntaje_datacredito"].isin([-7, 7]) |
        df["puntaje_datacredito"].isna()
    )

    df = df.loc[~mask_datacredito].copy()

    # Plazos atípicos
    df = df.loc[df["plazo_meses"] != 90].copy()

    # Tipos de crédito excluidos
    df = df.loc[~df["tipo_credito"].isin([7, 68])].copy()

    # Eliminar variable con escasa variabilidad
    df = df.drop(columns=[
        "saldo_mora_codeudor",
        "puntaje",
        "fecha_prestamo"
    ])

    # Imputación condicionada de saldo principal
    mask_principal_cero = (
        df["saldo_principal"].isna() &
        (df["saldo_total"] == 0) &
        (df["saldo_mora"] == 0) &
        (df["cant_creditosvigentes"] == 0)
    )

    df.loc[mask_principal_cero, "saldo_principal"] = 0

    # Clientes sin obligaciones crediticias
    variables_saldo = [
        "saldo_total",
        "saldo_principal",
        "saldo_mora"
    ]

    mask_saldos_cero = (
        (df["cant_creditosvigentes"] == 0) &
        (df["creditos_sectorFinanciero"] == 0) &
        (df["creditos_sectorCooperativo"] == 0) &
        (df["creditos_sectorReal"] == 0)
    )

    df.loc[mask_saldos_cero, variables_saldo] = (
        df.loc[mask_saldos_cero, variables_saldo].fillna(0)
    )

    return df.reset_index(drop=True)

NUMERIC_FEATURES = [
    "capital_prestado",
    "plazo_meses",
    "edad_cliente",
    "salario_cliente",
    "total_otros_prestamos",
    "cuota_pactada",
    "puntaje_datacredito",
    "cant_creditosvigentes",
    "huella_consulta",
    "saldo_mora",
    "saldo_total",
    "saldo_principal",
    "creditos_sectorFinanciero",
    "creditos_sectorCooperativo",
    "creditos_sectorReal",
    "promedio_ingresos_datacredito"
]

CATEGORICAL_FEATURES = [
    "tipo_credito",
    "tipo_laboral",
    "tendencia_ingresos"
]

def build_preprocessor():
    """Construye el pipeline de preprocesamiento."""

    # Pipeline numérico
    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    # Pipeline categórico
    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False
        ))
    ])

    # Combinar pipelines
    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", numeric_transformer, NUMERIC_FEATURES),
            ("categorical", categorical_transformer, CATEGORICAL_FEATURES)
        ],
        remainder="drop"
    )

    return preprocessor

def prepare_data():
    """Carga, limpia y divide los datos en train y test."""

    df = cargarDatos()
    df = clean_data(df)

    # Separar variables predictoras y target
    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES].copy()
    y = df[TARGET].copy()

    # Dividir los datos
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y
    )

    return X_train, X_test, y_train, y_test

if __name__ == "__main__":

    X_train, X_test, y_train, y_test = prepare_data()

    preprocessor = build_preprocessor()

    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)

    print("Dimensiones antes del preprocesamiento:")
    print("X_train:", X_train.shape)
    print("X_test:", X_test.shape)

    print("\nDimensiones después del preprocesamiento:")
    print("X_train:", X_train_processed.shape)
    print("X_test:", X_test_processed.shape)

    print("\nDimensiones del target:")
    print("y_train:", y_train.shape)
    print("y_test:", y_test.shape)

    print("\nVariables resultantes:")
    print(preprocessor.get_feature_names_out())

    print("\nValores nulos después del preprocesamiento:")
    print("Train:", np.isnan(X_train_processed).sum())
    print("Test:", np.isnan(X_test_processed).sum())