
# PI5_AlvaroGonzalez

## Desarrollo, monitoreo y despliegue de un modelo de riesgo crediticio

Proyecto integrador del módulo 5 de Data Science — Henry.

**Autor:** Álvaro González

## 1. Contexto y caso de negocio

Una empresa del sector financiero busca fortalecer sus procesos de evaluación crediticia mediante el uso de técnicas de Machine Learning que permitan anticipar el comportamiento de pago de nuevos usuarios a partir de información histórica de créditos.

Desde el rol de Científico de Datos Junior Advanced, dentro del equipo de Datos y Analítica, se plantea el desarrollo de un modelo de clasificación supervisada capaz de predecir si un cliente realizará el pago de su crédito a tiempo.

Esta herramienta busca apoyar la toma de decisiones relacionadas con el otorgamiento de créditos, facilitar la identificación de clientes con mayor riesgo de incumplimiento y contribuir a la reducción de potenciales pérdidas financieras.

La empresa cuenta con una arquitectura de proyectos estandarizada, cuya estructura debe respetarse debido a que los procesos de validación y despliegue a producción se encuentran automatizados mediante pipelines de Jenkins.

Por lo tanto, el proyecto contempla no solamente el desarrollo y evaluación de un modelo predictivo, sino también la implementación de prácticas de MLOps orientadas a garantizar la reproducibilidad, trazabilidad, mantenibilidad y escalabilidad de la solución.

El desarrollo se gestiona mediante un repositorio público en GitHub, utilizando un flujo de trabajo basado en ramas, control de versiones y certificación de los diferentes avances.

## 2. Objetivos del proyecto

### 2.1. Objetivo general

Desarrollar una solución de Machine Learning para la predicción del comportamiento de pago de créditos, abarcando las etapas de comprensión de los datos, ingeniería de características, entrenamiento, evaluación, monitoreo y despliegue del modelo, bajo principios de MLOps.

### 2.2. Objetivos específicos

- Analizar los datos históricos de créditos para identificar patrones, relaciones y problemas de calidad.
- Implementar procesos de limpieza, transformación e ingeniería de características mediante pipelines reproducibles.
- Entrenar y comparar diferentes modelos de clasificación supervisada.
- Evaluar el rendimiento de los modelos mediante métricas de clasificación y seleccionar el de mejor desempeño.
- Automatizar la generación y el registro periódico de predicciones.
- Implementar mecanismos estadísticos para la detección de Data Drift.
- Identificar tendencias, cambios abruptos y persistencia del drift.
- Desarrollar una aplicación interactiva en Streamlit para visualizar los resultados del monitoreo y generar alertas y recomendaciones.
- Disponibilizar el modelo predictivo mediante una API desarrollada con FastAPI.
- Facilitar el despliegue de la solución mediante Docker.
- Garantizar la reproducibilidad del proyecto mediante la gestión de dependencias y entornos virtuales.
- Documentar y versionar el desarrollo del proyecto mediante Git y GitHub.

## 3. Descripción del dataset

El conjunto de datos utilizado corresponde a información histórica
de créditos otorgados por una entidad financiera y se encuentra
disponible en el archivo `Base_de_datos.xlsx`.

### 3.1. Variable objetivo

La variable objetivo del proyecto es `Pago_atiempo`.
El problema se aborda mediante clasificación binaria:

- Clase 0: el cliente no realiza el pago a tiempo.
- Clase 1: el cliente realiza el pago a tiempo.

Después del proceso de limpieza, la tasa de no pago
a tiempo observada durante el análisis exploratorio
fue del 4,71 %.

Esta distribución evidencia un desbalance significativo
entre las clases, lo que representa una consideración
importante durante el entrenamiento, evaluación y
selección de los modelos predictivos.

### 3.2. Variables explicativas

El dataset contiene información relacionada con:

- Características demográficas y laborales del cliente.
- Ingresos y capacidad financiera.
- Características del crédito solicitado.
- Historial y comportamiento crediticio.
- Nivel de endeudamiento.
- Puntajes de riesgo crediticio.

## 4. Análisis exploratorio de datos (EDA)

El análisis exploratorio se desarrolla en el notebook
`src/comprension_eda.ipynb`, con el objetivo de comprender
las características del conjunto de datos, identificar
problemas de calidad y analizar las relaciones entre
las variables explicativas y la variable objetivo.

### 4.1. Calidad de los datos

Durante la exploración inicial se identificaron
23 variables y diferentes problemas de calidad:

- Valores faltantes.
- Inconsistencias en los tipos de datos.
- Valores atípicos.
- Categorías con baja representación.
- Distribuciones con elevada asimetría.
- Posibles redundancias entre variables.

Entre las principales decisiones de limpieza se encuentran:

| Variable | Hallazgo | Tratamiento durante el EDA |
|---|---|---|
| tendencia_ingresos | 58 registros con valores numéricos inconsistentes | Conversión a valores nulos |
| edad_cliente | 150 registros con edades superiores a 100 años | Exclusión de registros inconsistentes |
| salario_cliente | Valores extremos y salarios iguales a cero | Revisión y tratamiento de inconsistencias |
| total_otros_prestamos | Elevada asimetría y valores extremos | Conservación de valores potencialmente válidos |
| puntaje_datacredito | Valores atípicos y faltantes | Exclusión de registros inconsistentes |
| plazo_meses | Un registro con plazo de 90 meses | Exclusión de la observación |
| tipo_credito | Categorías con una única observación | Exclusión de las categorías 7 y 68 |
| tipo_laboral | Categorías nominales | Conversión a tipo categórico |

Se priorizó la conservación de información cuando no
existía evidencia suficiente para considerar un valor
como incorrecto, evitando eliminar observaciones
únicamente por presentar valores extremos.

### 4.2. Análisis univariable

Se analizaron las distribuciones de las variables
numéricas y categóricas mediante estadísticos
descriptivos, histogramas, diagramas de caja y
tablas de frecuencias.

Los principales hallazgos fueron:

- Desbalance significativo de la variable objetivo,
  con una tasa de no pago a tiempo del 4,71 %.
- Elevada asimetría en las variables monetarias,
  especialmente salario_cliente y total_otros_prestamos.
- Concentración de valores iguales a cero en las
  variables relacionadas con saldos en mora.
- Concentración del 87,51 % de las observaciones
  en el valor máximo de la variable puntaje.
- Diferencias importantes en la representación de
  las categorías de los productos crediticios.

Estos resultados permitieron identificar oportunidades
de transformación y tratamiento de variables para
las etapas posteriores del proyecto.

### 4.3. Análisis bivariable

Se analizaron las relaciones entre las variables
explicativas y el cumplimiento oportuno de los pagos.

Los principales resultados se resumen a continuación:

| Variable o segmento | Tasa de no pago a tiempo |
|---|---:|
| Población general | 4,71 % |
| Trabajadores empleados | 4,23 % |
| Trabajadores independientes | 5,52 % |
| Tendencia de ingresos creciente | 3,91 % |
| Tendencia de ingresos decreciente | 6,28 % |
| Tendencia de ingresos sin información | 5,54 % |
| Clientes entre 18 y 29 años | 6,68 % |
| Clientes entre 40 y 49 años | 3,53 % |
| Préstamos a 24 meses | 8,19 % |
| Préstamos a 36 meses | 13,25 % |
| Clientes con saldo en mora | 37,04 % |
| Clientes sin saldo en mora | 4,55 % |

Adicionalmente, se identificaron los siguientes patrones:

- La huella de consulta presenta una relación creciente
  con la tasa de no pago a tiempo, pasando del 2,56 %
  al 10,09 % entre los intervalos extremos analizados.

- Los préstamos con plazos superiores a 12 meses
  representan el 10,90 % de las observaciones, pero
  concentran el 20,60 % de los casos de no pago a tiempo.

- Los clientes menores de 40 años representan el
  43,46 % de las observaciones y concentran el
  56,20 % de los casos de no pago a tiempo.

- La ausencia de información sobre la tendencia de
  ingresos podría aportar valor predictivo.

Los resultados corresponden a asociaciones observadas
en los datos y no implican necesariamente causalidad.

### 4.4. Análisis multivariable

Se utilizaron matrices de correlación de Pearson
y Spearman, gráficos de dispersión y tablas cruzadas
para identificar relaciones entre las variables
explicativas.

Las principales correlaciones identificadas fueron:

| Variables | Método | Correlación |
|---|---|---:|
| puntaje - Pago_atiempo | Pearson | 0,9230 |
| cant_creditosvigentes - creditos_sectorFinanciero | Pearson | 0,7878 |
| capital_prestado - cuota_pactada | Pearson | 0,7377 |
| saldo_total - saldo_principal | Pearson | 0,7361 |
| saldo_total - saldo_principal | Spearman | 0,95 |
| salario_cliente - total_otros_prestamos | Spearman | 0,70 |

La comparación entre los coeficientes de Pearson
y Spearman permitió identificar relaciones monotónicas
que no resultaban evidentes mediante el análisis
de correlación lineal.

También se identificaron posibles redundancias entre
variables y oportunidades de construcción de nuevas
características relacionadas con la capacidad de pago,
el endeudamiento y las condiciones de financiación.

### 4.5. Análisis temporal

Se analizó la evolución mensual de la cantidad de
créditos y de la tasa de no pago a tiempo.

Se identificaron variaciones en el volumen de préstamos
y en el comportamiento de pago durante los diferentes
periodos analizados.

La baja representación de algunos periodos limita
la generalización de estos resultados.

Se recomienda verificar la fecha de corte de los datos
y el periodo de seguimiento utilizado para determinar
el cumplimiento de pago, con el fin de identificar
posibles sesgos asociados a la maduración de los créditos.

### 4.6. Principales hallazgos

El análisis exploratorio permitió establecer las
siguientes consideraciones para el desarrollo del modelo:

- La variable objetivo presenta un desbalance significativo,
  por lo que la exactitud (accuracy) no debe utilizarse
  como único criterio de evaluación.

- La variable puntaje presenta una correlación
  excepcionalmente alta con la variable objetivo,
  generando una sospecha de fuga de información
  (Data Leakage).

- Las variables monetarias presentan distribuciones
  asimétricas que justifican evaluar transformaciones
  logarítmicas.

- Existen posibles redundancias entre variables
  relacionadas con saldos y cantidad de créditos.

- La combinación de características financieras,
  laborales y crediticias permite identificar segmentos
  con diferentes niveles de riesgo observado.

- Existe potencial para construir variables derivadas
  que representen la carga financiera y las condiciones
  de financiación de los clientes.

Estos hallazgos constituyen la base para las decisiones
adoptadas durante la ingeniería de características
y el entrenamiento de los modelos.


## 5. Ingeniería de características

El proceso de ingeniería de características se implementa
en el archivo `src/ft_engineering.py`, utilizando pandas,
NumPy y Scikit-learn.

Las decisiones adoptadas se fundamentan en los hallazgos
del análisis exploratorio, con el objetivo de mejorar
la calidad de los datos y establecer un proceso de
preprocesamiento reproducible.

### 5.1. Limpieza de datos

La función `clean_data()` centraliza las reglas de
limpieza aplicadas al conjunto de datos.

| Variable | Tratamiento aplicado |
|---|---|
| Valores nulos | Unificación de diferentes representaciones de valores faltantes mediante NaN. |
| tendencia_ingresos | Conservación de las categorías Creciente, Estable y Decreciente. Los demás valores se clasifican como Sin información. |
| edad_cliente | Exclusión de registros con edades superiores a 120 años o faltantes. |
| salario_cliente | Conversión de salarios iguales a cero en valores nulos. |
| puntaje_datacredito | Exclusión de registros con valores -7, 7 o faltantes. |
| plazo_meses | Exclusión de registros con plazos de 90 meses. |
| tipo_credito | Exclusión de las categorías 7 y 68. |

### 5.2. Imputación condicionada

Antes de aplicar técnicas de imputación estadística,
se implementaron reglas basadas en las relaciones
entre las variables financieras.

Se asigna un valor de cero a saldo_principal cuando
este presenta un valor faltante y se cumplen
simultáneamente las siguientes condiciones:

- El saldo total es igual a cero.
- El saldo en mora es igual a cero.
- La cantidad de créditos vigentes es igual a cero.

Adicionalmente, se imputan con cero los valores
faltantes de saldo_total, saldo_principal y saldo_mora
cuando el cliente no presenta créditos vigentes ni
créditos registrados en los sectores financiero,
cooperativo y real.

Este procedimiento busca aprovechar la información
disponible antes de recurrir a métodos de imputación
estadística.

### 5.3. Selección de variables

Se excluyeron tres variables del conjunto de
características utilizadas para el modelamiento:

| Variable | Justificación |
|---|---|
| saldo_mora_codeudor | Escasa variabilidad identificada durante el análisis exploratorio. |
| puntaje | Posible fuga de información debido a su elevada correlación con la variable objetivo. |
| fecha_prestamo | No se incorpora como predictor en la versión actual del modelo. |

El conjunto final está compuesto por 19 variables
predictoras, distribuidas en 16 variables numéricas
y 3 variables categóricas.

#### Variables numéricas

- capital_prestado
- plazo_meses
- edad_cliente
- salario_cliente
- total_otros_prestamos
- cuota_pactada
- puntaje_datacredito
- cant_creditosvigentes
- huella_consulta
- saldo_mora
- saldo_total
- saldo_principal
- creditos_sectorFinanciero
- creditos_sectorCooperativo
- creditos_sectorReal
- promedio_ingresos_datacredito

#### Variables categóricas

- tipo_credito
- tipo_laboral
- tendencia_ingresos

### 5.4. División del conjunto de datos

La función `prepare_data()` realiza la carga, limpieza
y separación de las variables predictoras y la
variable objetivo.

Posteriormente, se divide el conjunto de datos
mediante train_test_split de Scikit-learn.

| Parámetro | Configuración |
|---|---|
| Conjunto de entrenamiento | 80 % |
| Conjunto de prueba | 20 % |
| Semilla aleatoria | 42 |
| Estratificación | Variable objetivo |

La estratificación permite conservar aproximadamente
la proporción de ambas clases en los conjuntos de
entrenamiento y prueba, aspecto especialmente
relevante debido al desbalance identificado
durante el análisis exploratorio.

La utilización de una semilla fija permite reproducir
la partición de los datos en diferentes ejecuciones.

### 5.5. Pipeline de preprocesamiento

La función `build_preprocessor()` construye un
pipeline de preprocesamiento mediante ColumnTransformer
y Pipeline de Scikit-learn.

Se definen dos flujos de transformación independientes
según el tipo de variable.

#### Variables numéricas

1. Imputación de valores faltantes mediante
   SimpleImputer, utilizando la mediana.
2. Estandarización mediante StandardScaler.

La mediana se selecciona como medida de imputación
debido a su menor sensibilidad frente a valores
extremos en comparación con la media.

La estandarización permite trabajar con variables
que presentan diferentes escalas de medición.

#### Variables categóricas

1. Imputación de valores faltantes mediante
   SimpleImputer, utilizando la categoría más frecuente.
2. Codificación mediante OneHotEncoder.

El codificador se configura con handle_unknown="ignore"
para permitir la transformación de observaciones
que contengan categorías no identificadas durante
el entrenamiento.

Ambos flujos se integran mediante ColumnTransformer,
permitiendo aplicar las transformaciones correspondientes
a cada grupo de variables de forma automatizada.

### 5.6. Prevención de fuga de información

El ajuste de los parámetros del preprocesamiento
debe realizarse exclusivamente sobre los datos
de entrenamiento.

En la comprobación del preprocesador se utiliza
fit_transform() sobre el conjunto de entrenamiento
y transform() sobre el conjunto de prueba.

De esta manera, los parámetros de imputación,
estandarización y codificación se obtienen sin
utilizar información del conjunto de prueba.

### 5.7. Funciones implementadas

| Función | Responsabilidad |
|---|---|
| cargarDatos() | Cargar el archivo Excel original. |
| clean_data() | Aplicar las reglas de limpieza y la imputación condicionada. |
| build_preprocessor() | Construir el pipeline de preprocesamiento. |
| prepare_data() | Cargar, limpiar y dividir los datos en entrenamiento y prueba. |

La separación de responsabilidades facilita la
reutilización de estas funciones durante las etapas
de entrenamiento, evaluación y monitoreo del modelo.


## 6. Entrenamiento y evaluación de modelos

El proceso de entrenamiento y evaluación se implementa
en los archivos `src/model_training.py` y
`src/model_evaluation.py`, utilizando Scikit-learn.

Se realiza una comparación de diferentes algoritmos
de clasificación supervisada con el objetivo de
identificar el modelo con mayor capacidad de
discriminación entre clientes que realizan sus pagos
a tiempo y aquellos que no.

### 6.1. Modelos candidatos

Mediante la función `build_models()` se definen
cinco algoritmos de clasificación supervisada.

| Modelo | Familia | Configuración específica |
|---|---|---|
| Logistic Regression | Modelo lineal | max_iter=1000 |
| Decision Tree | Árbol de decisión | Parámetros por defecto |
| Random Forest | Ensamble - Bagging | Parámetros por defecto |
| Gradient Boosting | Ensamble - Boosting | Parámetros por defecto |
| AdaBoost | Ensamble - Boosting | Parámetros por defecto |

Todos los modelos utilizan una semilla aleatoria
de 42 para favorecer la reproducibilidad de los
resultados.

En esta etapa se realiza una comparación inicial
de algoritmos sin aplicar técnicas de optimización
de hiperparámetros.

### 6.2. Pipeline de entrenamiento

La función `build_model()` integra el preprocesador
definido en la etapa de ingeniería de características
con cada uno de los clasificadores candidatos.

El pipeline está compuesto por dos etapas:

1. Preprocesamiento de las variables predictoras.
2. Entrenamiento del algoritmo de clasificación.

Esta arquitectura permite ajustar las transformaciones
de los datos dentro de cada iteración de validación
cruzada, evitando que el preprocesador utilice
información del conjunto de validación.

También facilita la reutilización del modelo completo
durante las etapas de evaluación, monitoreo y
despliegue.

### 6.3. Validación cruzada

La comparación de modelos se realiza mediante
validación cruzada estratificada utilizando
StratifiedKFold y cross_validate de Scikit-learn.

| Parámetro | Configuración |
|---|---|
| Método | Stratified K-Fold |
| Número de folds | 10 |
| Mezcla de observaciones | True |
| Semilla aleatoria | 42 |
| Procesamiento paralelo | n_jobs=-1 |
| Datos utilizados | Conjunto de entrenamiento |

La estratificación permite mantener aproximadamente
la distribución de las clases en cada partición.

Cada modelo se entrena y evalúa diez veces,
utilizando diferentes subconjuntos de entrenamiento
y validación.

Los resultados obtenidos se consolidan mediante
el promedio de las métricas calculadas en cada fold.

Adicionalmente, se calcula la desviación estándar
del ROC-AUC como indicador de la variabilidad
del rendimiento entre las particiones.

### 6.4. Métricas de evaluación

Debido al desbalance de la variable objetivo,
se utilizan diferentes métricas para evaluar
el rendimiento de los clasificadores.

| Métrica | Interpretación |
|---|---|
| Accuracy | Proporción total de predicciones correctas. |
| Precision | Proporción de clientes identificados como incumplidos que efectivamente no pagan a tiempo. |
| Recall | Proporción de clientes que no pagan a tiempo y que son correctamente identificados por el modelo. |
| F1-Score | Media armónica entre Precision y Recall. |
| ROC-AUC | Capacidad del modelo para discriminar entre ambas clases a través de diferentes umbrales de clasificación. |
| ROC-AUC STD | Variabilidad del ROC-AUC entre los folds de validación cruzada. |

Las métricas Precision, Recall y F1-Score se
configuran utilizando pos_label=0, debido a que
la clase de mayor interés para el negocio corresponde
a los clientes que no realizan sus pagos a tiempo.

La función `summarize_classification()` centraliza
el cálculo de las principales métricas de clasificación
utilizadas durante la evaluación.

### 6.5. Tratamiento del desbalance de clases

El análisis exploratorio evidenció que la clase
minoritaria representa una pequeña proporción
del conjunto de datos.

Para considerar esta característica se implementaron
las siguientes medidas:

- División estratificada de entrenamiento y prueba.
- Validación cruzada estratificada.
- Evaluación de Precision, Recall y F1-Score
  enfocada en la clase minoritaria.
- Utilización de ROC-AUC como criterio principal
  de selección.

En la versión actual no se aplican técnicas de
oversampling, undersampling, SMOTE ni ponderación
de clases.

Estas técnicas podrán evaluarse en futuras
iteraciones del proyecto.

### 6.6. Comparación de modelos

La función `train_and_select_model()` ejecuta
el proceso de validación cruzada para cada uno
de los modelos candidatos.

Los resultados se almacenan en un DataFrame
que contiene:

- Nombre del modelo.
- Accuracy promedio.
- Precision promedio.
- Recall promedio.
- F1-Score promedio.
- ROC-AUC promedio.
- Desviación estándar del ROC-AUC.

La tabla resultante se ordena de forma descendente
según el ROC-AUC promedio.

### 6.7. Visualizaciones de evaluación

El archivo `model_evaluation.py` implementa
tres visualizaciones para facilitar la interpretación
de los resultados.

#### Comparación de modelos

Gráfico de barras agrupadas que permite comparar
las cinco métricas principales obtenidas durante
la validación cruzada.

#### Matriz de confusión

Representación de las predicciones realizadas
sobre el conjunto de prueba, permitiendo identificar
los aciertos y errores de clasificación.

Se presta especial atención a los clientes que
no realizan sus pagos a tiempo y que son clasificados
incorrectamente como clientes cumplidos.

#### Curva ROC

Representación de la capacidad de discriminación
del modelo seleccionado para diferentes umbrales
de clasificación.

La curva se construye utilizando la probabilidad
estimada de pertenecer a la clase 0, correspondiente
al incumplimiento del pago oportuno.

### 6.8. Funciones implementadas

| Archivo | Función | Responsabilidad |
|---|---|---|
| model_training.py | build_models() | Definir los modelos candidatos. |
| model_training.py | build_model() | Integrar el preprocesador y el clasificador. |
| model_training.py | summarize_classification() | Calcular las métricas de clasificación. |
| model_training.py | train_and_select_model() | Comparar, seleccionar y entrenar el mejor modelo. |
| model_evaluation.py | evaluate_model() | Evaluar el modelo sobre el conjunto de prueba. |
| model_evaluation.py | plot_model_comparison() | Visualizar la comparación de modelos. |
| model_evaluation.py | plot_confusion_matrix() | Generar la matriz de confusión. |
| model_evaluation.py | plot_roc_curve() | Generar la curva ROC. |
| model_evaluation.py | build_evaluation_summary() | Comparar los resultados de validación cruzada y prueba. |


## 7. Selección del modelo final

### 7.1. Criterio de selección

El modelo final se selecciona automáticamente
a partir del mayor ROC-AUC promedio obtenido
durante la validación cruzada.

Esta métrica permite evaluar la capacidad de
discriminación de los modelos sin depender de
un único umbral de clasificación.

Su utilización resulta especialmente relevante
en problemas con desbalance de clases, donde
un valor elevado de Accuracy no necesariamente
representa una adecuada capacidad de identificación
de la clase minoritaria.

La selección mediante ROC-AUC se complementa
con el análisis de Precision, Recall y F1-Score
para comprender las limitaciones del modelo
desde la perspectiva del negocio.

### 7.2. Resultados de validación cruzada

Los resultados obtenidos mediante validación
cruzada estratificada de 10 folds fueron:

| Modelo | Accuracy | Precision | Recall | F1 | ROC-AUC | ROC-AUC STD |
|---|---:|---:|---:|---:|---:|---:|
| Gradient Boosting | 0.9518 | 0.3405 | 0.0275 | 0.0493 | 0.6747 | 0.0470 |
| Random Forest | 0.9536 | 0.6000 | 0.0250 | 0.0468 | 0.6661 | 0.0465 |
| Logistic Regression | 0.9534 | 0.6333 | 0.0250 | 0.0475 | 0.6619 | 0.0432 |
| AdaBoost | 0.9525 | 0.4500 | 0.0200 | 0.0378 | 0.6479 | 0.0485 |
| Decision Tree | 0.9056 | 0.1045 | 0.1325 | 0.1165 | 0.5382 | 0.0286 |

Gradient Boosting obtuvo el mayor ROC-AUC promedio,
seguido por Random Forest y Logistic Regression.

Random Forest presentó el mayor Accuracy, mientras
que Logistic Regression obtuvo la mayor Precision
sobre la clase minoritaria.

Decision Tree presentó los mayores valores de Recall
y F1-Score, aunque obtuvo el menor ROC-AUC y una
Precision considerablemente inferior a la de los
demás modelos.

Las diferencias de ROC-AUC entre los tres primeros
modelos son reducidas en comparación con la
variabilidad observada entre los folds.

Por lo tanto, los resultados no permiten afirmar
que Gradient Boosting sea estadísticamente superior
a los demás modelos sin realizar análisis adicionales.

### 7.3. Modelo seleccionado

El modelo seleccionado fue Gradient Boosting,
con un ROC-AUC promedio de 0.6747 y una desviación
estándar de 0.0470.

La selección responde al criterio de evaluación
establecido previamente y a su capacidad para
discriminar entre clientes que realizan sus pagos
a tiempo y aquellos que no.

Una vez seleccionado, el pipeline completo se
entrena utilizando la totalidad del conjunto
de entrenamiento.

El pipeline integra tanto las transformaciones
de preprocesamiento como el algoritmo de
clasificación seleccionado.

### 7.4. Evaluación sobre el conjunto de prueba

El modelo seleccionado se evalúa sobre el 20 %
de los datos reservados inicialmente como conjunto
de prueba.

Estos datos no participan en el ajuste de los
parámetros del modelo ni en el proceso de selección
mediante validación cruzada.

Los resultados obtenidos fueron:

| Métrica | Validación cruzada | Testing | Diferencia |
|---|---:|---:|---:|
| Accuracy | 0.9518 | 0.9519 | +0.0001 |
| Precision | 0.3405 | 0.4000 | +0.0595 |
| Recall | 0.0275 | 0.0400 | +0.0125 |
| F1-Score | 0.0493 | 0.0727 | +0.0234 |
| ROC-AUC | 0.6747 | 0.7075 | +0.0327 |

El modelo obtuvo un ROC-AUC de 0.7075 sobre
el conjunto de prueba, evidenciando una capacidad
de discriminación superior a la de un clasificador
aleatorio, aunque todavía moderada.

La diferencia entre los resultados de validación
cruzada y prueba se calcula utilizando los valores
originales de las métricas antes de su redondeo.

### 7.5. Capacidad de generalización

Las métricas obtenidas sobre el conjunto de prueba
son superiores a los resultados promedio de
validación cruzada.

El Accuracy permanece prácticamente constante,
mientras que el ROC-AUC presenta un incremento
de aproximadamente 0.0327.

Estos resultados no muestran una degradación
del rendimiento sobre el conjunto de prueba.

Sin embargo, una única partición de prueba no
permite garantizar la estabilidad del modelo
sobre nuevas poblaciones o periodos temporales.

Adicionalmente, el desbalance de clases requiere
analizar el rendimiento más allá del Accuracy.

### 7.6. Interpretación desde la perspectiva del negocio

A pesar de obtener un Accuracy del 95.19 %,
el modelo presenta limitaciones importantes
en la identificación de clientes que no realizan
sus pagos a tiempo.

La Precision del 40 % indica que cuatro de cada
diez clientes clasificados como incumplidos
efectivamente pertenecen a esta categoría.

El Recall del 4 % indica que el modelo identifica
correctamente solo cuatro de cada cien clientes
que no realizan sus pagos a tiempo.

En consecuencia, aproximadamente el 96 % de los
casos de no pago a tiempo no son identificados
mediante el umbral de clasificación actual.

El F1-Score del 7.27 % refleja el bajo equilibrio
entre Precision y Recall para la clase minoritaria.

Por otra parte, el ROC-AUC de 0.7075 sugiere que
las probabilidades generadas por el modelo
contienen información útil para la clasificación
relativa del riesgo crediticio.

Esto plantea la posibilidad de mejorar la
identificación de clientes de mayor riesgo
mediante el análisis de diferentes umbrales
de clasificación.

El modelo constituye una primera aproximación
al problema de negocio y una línea base para
el desarrollo del pipeline de MLOps.

No obstante, su rendimiento actual no resulta
suficiente para utilizarlo como mecanismo
autónomo de aprobación o rechazo de créditos.

### 7.7. Limitaciones y oportunidades de mejora

A partir de los resultados obtenidos se identifican
las siguientes oportunidades de mejora:

- Evaluar diferentes umbrales de clasificación.
- Incorporar métricas como PR-AUC.
- Comparar el rendimiento frente a un clasificador
  de referencia mediante DummyClassifier.
- Evaluar técnicas de balanceo de clases.
- Incorporar ponderación de clases o de observaciones.
- Optimizar los hiperparámetros de los modelos.
- Construir nuevas variables relacionadas con
  la capacidad de pago y el endeudamiento.
- Evaluar la calibración de las probabilidades.
- Considerar los costos financieros asociados
  a los errores de clasificación.
- Evaluar el rendimiento mediante particiones
  temporales de los datos.

Estas oportunidades podrán considerarse en futuras
versiones del modelo sin modificar el alcance
establecido para la entrega actual.


## 8. Monitoreo y detección de Data Drift

El sistema de monitoreo se implementa en el archivo
`src/model_monitoring.py`, con el objetivo de identificar
cambios en las distribuciones de las variables predictoras
que puedan comprometer el rendimiento del modelo crediticio.

El sistema permite generar predicciones periódicas,
registrar observaciones, comparar poblaciones y detectar
cambios en el comportamiento de los datos a lo largo
del tiempo.

### 8.1. Poblaciones de referencia y monitoreo

Para simular un entorno de producción se utilizan
dos poblaciones:

| Población | Origen | Propósito |
|---|---|---|
| Referencia | Conjunto de entrenamiento | Representar la distribución original de los datos utilizados para entrenar el modelo. |
| Monitoreo | Conjunto de prueba | Simular la llegada de nuevas observaciones. |

La población de referencia permanece fija durante
el monitoreo, mientras que la población de monitoreo
se utiliza para generar diferentes lotes de observaciones.

Se monitorean las 19 variables predictoras definidas
durante la ingeniería de características, correspondientes
a 16 variables numéricas y 3 categóricas.

Las comparaciones se realizan sobre las variables
limpias, antes de aplicar las transformaciones del
pipeline de preprocesamiento.

### 8.2. Generación de predicciones

La función `sample_data()` selecciona aleatoriamente
un conjunto de observaciones de la población de
monitoreo, sin reemplazo dentro de cada lote.

El tamaño de muestra es configurable, con un valor
predeterminado de 200 observaciones.

Para cada observación, la función `get_predictions()`
genera:

- La clase predicha por el modelo.
- La probabilidad estimada de pertenecer a la clase 0,
  correspondiente al no pago a tiempo.

La generación de predicciones utiliza el pipeline
completo del modelo seleccionado, incluyendo las
transformaciones de preprocesamiento.

### 8.3. Registro de predicciones

La función `log_predictions()` almacena los resultados
de cada ciclo de monitoreo en el archivo
`monitoring_log.csv`, generado automáticamente
en la raíz del proyecto.

El registro contiene:

- Las 19 variables predictoras.
- prediction: clase predicha por el modelo.
- probability_default: probabilidad estimada de
  no pago a tiempo.
- timestamp: fecha y hora de generación del lote.

Los registros se incorporan de forma acumulativa,
permitiendo conservar el historial de monitoreo
entre diferentes ejecuciones de la aplicación.

El timestamp permite identificar y agrupar las
observaciones correspondientes a cada lote.

### 8.4. Escenarios de simulación

Con el objetivo de evaluar el funcionamiento del
sistema de detección de Data Drift, se implementan
tres escenarios mediante la función `simulate_drift()`.

| Variable | Sin drift | Drift moderado | Drift significativo |
|---|---:|---:|---:|
| salario_cliente | Sin cambios | -20 % | -50 % |
| capital_prestado | Sin cambios | +25 % | +100 % |
| edad_cliente | Sin cambios | +5 años | +15 años |

El escenario Sin drift utiliza las observaciones
originales sin modificaciones artificiales.

Los escenarios restantes introducen cambios
controlados en variables demográficas y financieras
para simular modificaciones en las características
de los nuevos solicitantes de crédito.

La denominación de cada escenario representa la
intensidad de las modificaciones introducidas y
no garantiza una clasificación estadística específica
del drift detectado.

### 8.5. Métodos de detección de Data Drift

Se implementan cuatro métodos complementarios
para comparar las distribuciones de referencia
y monitoreo.

| Método | Variables numéricas | Variables categóricas |
|---|:---:|:---:|
| Kolmogorov-Smirnov (KS) | Sí | No |
| Population Stability Index (PSI) | Sí | Sí |
| Jensen-Shannon Divergence (JSD) | Sí | Sí |
| Chi-cuadrado | No | Sí |

#### 8.5.1. Kolmogorov-Smirnov (KS)

La prueba Kolmogorov-Smirnov de dos muestras
permite comparar las distribuciones acumuladas
empíricas de dos poblaciones.

El estadístico KS representa la máxima diferencia
absoluta entre ambas distribuciones acumuladas.

Su valor se encuentra entre 0 y 1, donde valores
más elevados indican mayores diferencias entre
las distribuciones.

La implementación utiliza ks_2samp de SciPy y
calcula tanto el estadístico como su p-value.

La clasificación de severidad se realiza mediante
el valor del estadístico KS.

#### 8.5.2. Population Stability Index (PSI)

El Population Stability Index cuantifica los
cambios en las proporciones de observaciones
entre dos distribuciones.

Para su cálculo se utilizan las frecuencias
relativas de los intervalos o categorías de
las poblaciones comparadas.

Se incorpora un valor mínimo de 1e-6 para evitar
divisiones entre cero y logaritmos indefinidos.

Valores cercanos a cero indican distribuciones
similares, mientras que valores elevados indican
mayores diferencias entre las poblaciones.

#### 8.5.3. Jensen-Shannon Divergence (JSD)

La divergencia Jensen-Shannon mide las diferencias
entre dos distribuciones de probabilidad.

Se caracteriza por ser simétrica y acotada entre
0 y 1 cuando se utiliza un logaritmo en base 2.

La implementación utiliza la función jensenshannon
de SciPy, elevando al cuadrado la distancia obtenida
para calcular la divergencia.

Un valor de cero representa distribuciones
idénticas.

#### 8.5.4. Chi-cuadrado

La prueba Chi-cuadrado permite evaluar si existen
diferencias estadísticamente significativas entre
las distribuciones de frecuencias de variables
categóricas.

Se construye una tabla de contingencia utilizando
las frecuencias observadas de las poblaciones
de referencia y monitoreo.

La implementación utiliza chi2_contingency de
SciPy, sin corrección de continuidad.

Se establece un nivel de significancia de 0.05.

Cuando alguna frecuencia esperada es inferior
a 5, el p-value se considera no evaluable para
evitar interpretaciones poco confiables.

### 8.6. Construcción de distribuciones comparables

Para calcular PSI y JSD se implementa la función
`get_distributions()`.

En variables numéricas:

- Se excluyen los valores faltantes.
- Se construyen hasta diez intervalos mediante
  cuantiles de la población de referencia.
- Se eliminan los límites de intervalos duplicados.
- Se utilizan límites abiertos hacia infinito
  para incorporar observaciones fuera del rango
  original de referencia.
- Se aplican los mismos intervalos a ambas poblaciones.

En variables categóricas:

- Se convierten las observaciones a texto.
- Los valores faltantes se representan mediante
  la categoría Sin información.
- Se alinean las categorías presentes en ambas
  poblaciones.
- Se asigna frecuencia cero a las categorías
  ausentes en alguna población.

Finalmente, se calculan las frecuencias relativas
de cada intervalo o categoría.

Cuando alguna población carece completamente de
observaciones válidas, PSI y JSD se consideran
no evaluables.

### 8.7. Umbrales de detección

Los umbrales utilizados se centralizan en el
diccionario DRIFT_THRESHOLDS.

| Métrica | Estable | Moderado | Significativo |
|---|---|---|---|
| KS | KS < 0.15 | 0.15 <= KS <= 0.25 | KS > 0.25 |
| PSI | PSI < 0.10 | 0.10 <= PSI <= 0.25 | PSI > 0.25 |
| JSD | JSD < 0.10 | 0.10 <= JSD <= 0.30 | JSD > 0.30 |
| Chi-cuadrado | p-value > 0.05 | No aplica | p-value <= 0.05 |

Las métricas que no pueden calcularse correctamente
se clasifican como No evaluable.

Los umbrales de KS, PSI y JSD constituyen criterios
operativos definidos para esta implementación y
podrán ajustarse según las características de los
datos y las necesidades del negocio.

### 8.8. Clasificación general del drift

La función `calculate_drift()` calcula las métricas
correspondientes a cada variable predictora.

Posteriormente, la función `get_overall_status()`
determina el estado general de cada variable
siguiendo el siguiente orden de prioridad:

1. Significativo.
2. Moderado.
3. Estable.
4. No evaluable.

Si alguna de las métricas detecta drift significativo,
la variable se clasifica como Significativo.

Si ninguna detecta drift significativo, pero alguna
detecta drift moderado, se clasifica como Moderado.

Cuando no se detectan cambios relevantes mediante
las métricas evaluables, se clasifica como Estable.

Si ninguna métrica puede evaluarse, se clasifica
como No evaluable.

### 8.9. Análisis histórico del Data Drift

La función `calculate_drift_history()` agrupa las
observaciones registradas según el timestamp
de cada lote.

Para cada lote se calculan nuevamente las métricas
de drift utilizando la población de referencia.

El historial resultante contiene:

- Variable monitoreada.
- Tipo de variable.
- Métricas de drift.
- Estado general.
- Fecha y hora del monitoreo.
- Tamaño de muestra.

Este procedimiento permite analizar la evolución
de las distribuciones a través de diferentes
ciclos de monitoreo.

### 8.10. Análisis del comportamiento temporal

La función `analyze_drift_trend()` analiza la
evolución de las métricas KS, PSI y JSD.

Se implementan tres mecanismos complementarios
de detección temporal.

#### 8.10.1. Detección de tendencias

Se ajusta una regresión lineal simple sobre las
últimas cinco mediciones válidas de la métrica
seleccionada.

La pendiente obtenida permite clasificar el
comportamiento como:

- Creciente.
- Decreciente.
- Estable.
- Datos insuficientes.

El umbral de tendencia se calcula dividiendo
el umbral de cambio abrupto entre el número
de intervalos de la ventana de análisis.

| Métrica | Umbral de pendiente |
|---|---:|
| KS | 0.0250 |
| PSI | 0.0375 |
| JSD | 0.0250 |

Una pendiente positiva igual o superior al umbral
indica una tendencia creciente.

Una pendiente negativa igual o inferior al negativo
del umbral indica una tendencia decreciente.

Las pendientes comprendidas entre ambos límites
se clasifican como estables.

La pendiente representa la variación de la métrica
por lote de monitoreo y no por unidad de tiempo.

#### 8.10.2. Detección de cambios abruptos

Se calcula la diferencia entre las dos últimas
mediciones válidas de la métrica seleccionada.

Se considera que existe un cambio abrupto cuando
el valor absoluto de la diferencia es igual o
superior al umbral correspondiente.

| Métrica | Umbral de cambio abrupto |
|---|---:|
| KS | 0.10 |
| PSI | 0.15 |
| JSD | 0.10 |

El signo de la diferencia permite distinguir
entre incrementos y disminuciones abruptas.

Este mecanismo permite identificar modificaciones
repentinas en las distribuciones, incluso cuando
la tendencia general permanece estable.

#### 8.10.3. Detección de drift persistente

Se considera que existe drift significativo
persistente cuando las últimas tres mediciones
válidas superan el umbral de drift significativo
de la métrica evaluada.

Este mecanismo permite diferenciar cambios
puntuales de modificaciones sostenidas en las
distribuciones.

Cuando no existe un número suficiente de
mediciones válidas, el resultado se identifica
como Datos insuficientes.

El análisis automatizado de tendencias, cambios
abruptos y persistencia se limita a KS, PSI y JSD.

### 8.11. Alertas y recomendaciones

El sistema genera recomendaciones de acuerdo
con el estado general de cada variable.

| Estado | Recomendación |
|---|---|
| Estable | Continuar con el monitoreo periódico. |
| Moderado | Investigar los cambios en la distribución y aumentar la frecuencia de monitoreo. |
| Significativo | Investigar las causas, evaluar el desempeño del modelo y considerar su reentrenamiento. |
| No evaluable | Revisar la calidad de los datos o aumentar el tamaño de muestra. |

Adicionalmente, el análisis temporal genera
alertas ante tendencias crecientes, incrementos
abruptos y drift significativo persistente.

También se generan mensajes informativos cuando
se detectan tendencias decrecientes o disminuciones
abruptas de las métricas.

El sistema no realiza reentrenamientos automáticos
como respuesta a las alertas.

### 8.12. Limitaciones del sistema de monitoreo

El sistema implementado constituye una simulación
de monitoreo en un entorno de producción.

Entre sus principales limitaciones se encuentran:

- Las observaciones de monitoreo proceden del
  conjunto de prueba y no de una fuente externa
  de datos en tiempo real.
- Una misma observación puede aparecer en
  diferentes lotes de monitoreo.
- Los cambios simulados se concentran en tres
  variables numéricas.
- Los umbrales operativos requieren validación
  adicional en un entorno real.
- Los resultados de las pruebas estadísticas
  pueden verse afectados por el tamaño de muestra.
- No se aplica una corrección por comparaciones
  estadísticas múltiples.
- El monitoreo se realiza individualmente sobre
  las variables predictoras y no sobre sus
  distribuciones conjuntas.
- No se monitorea directamente la evolución
  del rendimiento predictivo del modelo.
- No se implementa la detección de Concept Drift.

La detección de Data Drift no implica necesariamente
una degradación del rendimiento del modelo.

Por lo tanto, las alertas deben considerarse
indicadores para iniciar procesos de investigación
y evaluación antes de tomar decisiones de
reentrenamiento.


## 9. Aplicación de Streamlit

Se desarrolla una aplicación interactiva mediante
Streamlit para facilitar el monitoreo del modelo
crediticio y la interpretación de las métricas
de Data Drift.

La aplicación integra los procesos de generación
de predicciones, almacenamiento de registros,
análisis estadístico y visualización de resultados
en una única interfaz.

Su implementación se encuentra en el archivo
`src/model_monitoring.py`.

### 9.1. Información general del modelo

La aplicación presenta los siguientes indicadores:

- Nombre del modelo seleccionado.
- Cantidad de observaciones de referencia.
- Cantidad de observaciones disponibles para monitoreo.
- Número de variables monitoreadas.

También se presenta la tabla comparativa de los
resultados obtenidos durante la validación cruzada
de los modelos candidatos.

### 9.2. Configuración del monitoreo

La barra lateral permite configurar los parámetros
de ejecución del sistema.

| Parámetro | Configuración |
|---|---|
| Tamaño de muestra | Entre 50 y 500 observaciones |
| Incremento del tamaño de muestra | 50 observaciones |
| Tamaño predeterminado | 200 observaciones |
| Escenario | Sin drift, Drift moderado, Drift significativo |
| Modo de ejecución | Manual o automático |
| Intervalos automáticos | 10 segundos, 30 segundos, 1 minuto y 5 minutos |
| Intervalo predeterminado | 30 segundos |

La aplicación inicia en modo de monitoreo manual.

### 9.3. Monitoreo manual y automático

El monitoreo manual permite generar un nuevo lote
de predicciones mediante el botón Generar nuevas
predicciones.

El monitoreo automático permite ejecutar ciclos
periódicos según el intervalo seleccionado por
el usuario.

La automatización se implementa mediante st.fragment
y su parámetro run_every.

Se utiliza st.session_state para almacenar:

- Fecha y hora de la última ejecución.
- Cantidad de observaciones procesadas en el
  último lote.

Después de cada ciclo de monitoreo se actualiza
la aplicación para incorporar los nuevos resultados.

El monitoreo automático puede activarse o
desactivarse desde la barra lateral.

La ejecución periódica depende de que la aplicación
mantenga una sesión activa.

### 9.4. Registro de monitoreo

La aplicación presenta el número total de
predicciones almacenadas en monitoring_log.csv.

Adicionalmente, se muestran las últimas diez
observaciones registradas, incluyendo sus
características, predicciones, probabilidades
y fecha de generación.

### 9.5. Panel de detección de Data Drift

El panel presenta un resumen del estado de las
variables correspondientes al último lote generado.

Los indicadores incluyen:

- Número de variables estables.
- Número de variables con drift moderado.
- Número de variables con drift significativo.
- Número de variables no evaluables.

Se presenta una tabla detallada con las métricas
calculadas para cada variable y su estado general.

Se utiliza una clasificación visual mediante colores
para facilitar la identificación de los resultados.

| Color | Estado |
|---|---|
| Verde | Estable |
| Amarillo | Moderado |
| Rojo | Significativo |
| Gris | No evaluable |

### 9.6. Comparación de distribuciones

La aplicación permite seleccionar individualmente
cada variable predictora para comparar su distribución
de referencia con la distribución del último lote.

Las visualizaciones se implementan mediante Plotly.

Para variables numéricas se utilizan histogramas
superpuestos con intervalos comunes y frecuencias
relativas.

Para variables categóricas se utilizan gráficos
de barras agrupadas que comparan las proporciones
de cada categoría.

Adicionalmente, se presentan las métricas de drift
correspondientes a la variable seleccionada.

En variables numéricas se incluye una opción
para limitar la visualización al rango comprendido
entre los percentiles 1 y 99 de la población
de referencia.

Esta opción modifica exclusivamente la visualización
y no afecta el cálculo de las métricas estadísticas.

Las frecuencias relativas del gráfico se normalizan
sobre las observaciones visibles.

### 9.7. Evolución temporal del Data Drift

La aplicación permite seleccionar una variable
predictora y una métrica de drift para visualizar
su comportamiento histórico.

Las métricas disponibles dependen del tipo
de variable:

| Tipo de variable | Métricas disponibles |
|---|---|
| Numérica | KS, PSI, JSD |
| Categórica | PSI, JSD, Chi-cuadrado p-value |

Los gráficos temporales incluyen:

- Fecha y hora de cada monitoreo.
- Valor de la métrica seleccionada.
- Tamaño de muestra del lote.
- Estado general de la variable.
- Líneas de referencia correspondientes a los
  umbrales de detección.

Esta visualización permite identificar modificaciones
puntuales y sostenidas en las distribuciones.

### 9.8. Panel de análisis temporal

Para las métricas KS, PSI y JSD se presentan
tres indicadores adicionales:

- Tendencia de las últimas cinco mediciones válidas.
- Variación respecto a la medición válida anterior.
- Presencia de drift significativo persistente.

El sistema genera mensajes de alerta e información
según los resultados del análisis.

Cuando no existe suficiente información histórica,
la aplicación informa al usuario sobre la cantidad
mínima de mediciones necesarias.

### 9.9. Alertas y recomendaciones

Las alertas se generan dinámicamente a partir
de los resultados estadísticos y temporales.

La interfaz utiliza diferentes niveles de mensajes
para comunicar:

- Cambios significativos.
- Cambios moderados.
- Resultados no evaluables.
- Incrementos abruptos.
- Disminuciones abruptas.
- Tendencias crecientes o decrecientes.
- Drift significativo persistente.

Las recomendaciones buscan facilitar la toma
de decisiones relacionadas con la investigación
de cambios en los datos, la frecuencia de
monitoreo y la evaluación del modelo.

### 9.10. Gestión de recursos

Para reducir la ejecución repetitiva de procesos
costosos se utilizan los mecanismos de caché
proporcionados por Streamlit.

| Decorador | Función |
|---|---|
| st.cache_data | Almacenar los conjuntos de datos preparados. |
| st.cache_resource | Almacenar el pipeline entrenado y los resultados de selección del modelo. |

El modelo se entrena y selecciona durante la
carga inicial cuando no existe un recurso
disponible en caché.

Esto permite reutilizar el modelo durante los
diferentes ciclos de monitoreo sin repetir
innecesariamente el entrenamiento.

### 9.11. Ejecución de la aplicación

Desde la raíz del repositorio y con el entorno
virtual activado, ejecutar:

```bash
python -m streamlit run src/model_monitoring.py
```

La aplicación estará disponible localmente en:

http://localhost:8501

Si no existen registros previos de monitoreo,
la aplicación solicitará generar un lote de
predicciones o activar el monitoreo automático
para comenzar el análisis.


## 10. Estructura del repositorio

El proyecto mantiene una estructura modular que
permite separar las diferentes etapas del ciclo
de vida del modelo de Machine Learning.

```text
PI5_AlvaroGonzalez/
│
├── src/
│   ├── cargar_datos.ipynb
│   ├── comprension_eda.ipynb
│   ├── ft_engineering.py
│   ├── model_training.py
│   ├── model_evaluation.py
│   └── model_monitoring.py
│
├── Base_de_datos.xlsx
├── requirements.txt
├── .gitignore
└── README.md
```

### 10.1. Descripción de archivos

| Archivo | Responsabilidad |
|---|---|
| cargar_datos.ipynb | Carga y exploración inicial del conjunto de datos. |
| comprension_eda.ipynb | Análisis exploratorio y evaluación de la calidad de los datos. |
| ft_engineering.py | Limpieza, selección de variables y construcción del preprocesador. |
| model_training.py | Entrenamiento, comparación y selección de modelos. |
| model_evaluation.py | Evaluación del modelo seleccionado y visualización de resultados. |
| model_monitoring.py | Generación de predicciones, detección de Data Drift y aplicación de Streamlit. |
| Base_de_datos.xlsx | Conjunto de datos original. |
| requirements.txt | Dependencias del proyecto. |
| .gitignore | Exclusión de archivos locales y generados durante la ejecución. |
| README.md | Documentación técnica y funcional del proyecto. |

### 10.2. Archivos generados durante la ejecución

Durante el funcionamiento de la aplicación de
monitoreo se genera automáticamente el archivo
`monitoring_log.csv` en la raíz del proyecto.

Este archivo almacena las observaciones y predicciones
generadas durante los ciclos de monitoreo.

El entorno virtual, los archivos temporales y los
registros de monitoreo no forman parte del código
fuente versionado.

### 10.3. Arquitectura modular

La separación de responsabilidades entre los
diferentes archivos facilita:

- La reutilización de funciones.
- El mantenimiento del código.
- La reproducibilidad de los procesos.
- La integración entre las etapas del proyecto.
- La incorporación de nuevas funcionalidades.
- La preparación para el despliegue del modelo.

La estructura se ampliará durante la etapa de
despliegue para incorporar la API y los elementos
necesarios para su contenerización.


## 11. Tecnologías utilizadas

El proyecto se desarrolla utilizando Python y
bibliotecas especializadas en análisis de datos,
Machine Learning, estadística y visualización.

### 11.1. Lenguaje de programación

- Python 3.14.5.

### 11.2. Bibliotecas principales

| Biblioteca | Versión | Aplicación |
|---|---|---|
| NumPy | 2.5.5 | Operaciones numéricas y estadísticas. |
| pandas | 3.1.1 | Manipulación y análisis de datos. |
| openpyxl | 3.1.5 | Lectura del conjunto de datos en formato Excel. |
| Scikit-learn | 1.9.1 | Ingeniería de características, entrenamiento y evaluación de modelos. |
| SciPy | 1.18.1 | Implementación de pruebas estadísticas de Data Drift. |
| Matplotlib | 3.11.2 | Visualización de resultados de evaluación. |
| Seaborn | 0.13.2 | Visualización y análisis exploratorio de datos. |
| Plotly | 7.2.0 | Visualizaciones interactivas del sistema de monitoreo. |
| Streamlit | 1.68.0 | Desarrollo de la aplicación de monitoreo. |
| ipykernel | 7.4.0 | Ejecución de notebooks de Jupyter. |

### 11.3. Herramientas de desarrollo

- Visual Studio Code.
- Jupyter Notebooks.
- Git.
- GitHub.
- Entornos virtuales de Python (venv).
- Gestor de paquetes pip.

### 11.4. Gestión de dependencias

Las dependencias directas del proyecto se
especifican en el archivo `requirements.txt`.

Se utilizan versiones explícitas de las bibliotecas
para reducir las diferencias entre entornos
de desarrollo y ejecución.

La instalación mediante un entorno virtual permite
aislar las dependencias del proyecto de otros
proyectos y aplicaciones del sistema.

### 11.5. Tecnologías previstas para el despliegue

Durante la etapa de despliegue se incorporarán:

- FastAPI: exposición del modelo mediante una API.
- Uvicorn: servidor ASGI para la ejecución de la API.
- Docker: contenerización de la solución.

Estas tecnologías corresponden al cuarto avance
del proyecto.


## 12. Instalación y ejecución

### 12.1. Requisitos previos

- Python 3.14.5, versión utilizada durante el desarrollo.
- Git.
- pip.
- Acceso a una terminal.

Para ejecutar los notebooks se recomienda utilizar
Visual Studio Code con las extensiones de Python
y Jupyter, o un entorno compatible con notebooks.

### 12.2. Clonar el repositorio

```bash
git clone https://github.com/Alvgonz/PI5_AlvaroGonzalez.git
cd PI5_AlvaroGonzalez
```

### 12.3. Crear un entorno virtual

```bash
python -m venv .venv
```

Activar el entorno virtual según el sistema operativo.

#### macOS y Linux

```bash
source .venv/bin/activate
```

#### Windows - PowerShell

```powershell
.venv\Scripts\Activate.ps1
```

### 12.4. Instalar las dependencias

Actualizar el gestor de paquetes:

```bash
python -m pip install --upgrade pip
```

Instalar las dependencias del proyecto:

```bash
python -m pip install -r requirements.txt
```

### 12.5. Ejecutar el análisis exploratorio

Abrir los siguientes notebooks utilizando un
entorno compatible con Jupyter:

```text
src/cargar_datos.ipynb
src/comprension_eda.ipynb
```

Seleccionar como kernel el intérprete de Python
correspondiente al entorno virtual del proyecto.

### 12.6. Ejecutar la ingeniería de características

Desde la raíz del repositorio:

```bash
python -m src.ft_engineering
```

Esta ejecución permite comprobar:

- Dimensiones de los conjuntos de entrenamiento y prueba.
- Dimensiones posteriores al preprocesamiento.
- Variables resultantes de las transformaciones.
- Cantidad de valores faltantes después del preprocesamiento.

### 12.7. Ejecutar el entrenamiento de modelos

```bash
python -m src.model_training
```

El script ejecuta:

- Preparación de los datos.
- Construcción de los pipelines.
- Validación cruzada de los modelos candidatos.
- Comparación de métricas.
- Selección y entrenamiento del mejor modelo.

### 12.8. Ejecutar la evaluación de modelos

```bash
python -m src.model_evaluation
```

El script presenta:

- Tabla comparativa de modelos.
- Modelo seleccionado.
- Métricas de validación cruzada y prueba.
- Gráfico comparativo de métricas.
- Matriz de confusión.
- Curva ROC.

### 12.9. Ejecutar la aplicación de monitoreo

```bash
python -m streamlit run src/model_monitoring.py
```

Una vez iniciada la aplicación, acceder desde
el navegador a:

http://localhost:8501

Para iniciar el monitoreo:

1. Seleccionar el tamaño de muestra.
2. Seleccionar un escenario de simulación.
3. Generar manualmente un lote de predicciones
   o activar el monitoreo automático.
4. Consultar las métricas y alertas de Data Drift.
5. Analizar las distribuciones y su evolución temporal.

### 12.10. Reiniciar el historial de monitoreo

El historial de monitoreo se almacena en el archivo
`monitoring_log.csv`.

Para iniciar una nueva simulación sin registros
anteriores, detener la aplicación y eliminar
manualmente este archivo.

Al generar un nuevo lote de predicciones, el
archivo se creará nuevamente de forma automática.

### 12.11. Finalizar la ejecución

Para detener la aplicación de Streamlit, utilizar
Ctrl+C desde la terminal.

Para desactivar el entorno virtual:

```bash
deactivate
```


## 13. Estrategia de versionamiento

El desarrollo del proyecto se gestiona mediante
Git y GitHub, utilizando una estrategia basada
en ramas de desarrollo, certificación y publicación
de versiones.

Esta metodología permite mantener la trazabilidad
de los cambios realizados durante las diferentes
etapas del ciclo de vida del modelo.

### 13.1. Estrategia de ramas

| Rama | Responsabilidad |
|---|---|
| developer | Desarrollo de funcionalidades, modificaciones y pruebas. |
| certification | Integración y validación de los avances desarrollados. |
| main | Consolidación de las versiones certificadas del proyecto. |

Las nuevas funcionalidades se implementan
inicialmente en la rama developer.

Una vez completado y validado un avance, los
cambios se integran en la rama certification.

Posteriormente, los cambios certificados se
incorporan a la rama main mediante Pull Requests.

### 13.2. Flujo de trabajo

El flujo de trabajo utilizado durante el
desarrollo del proyecto es:

1. Desarrollo de funcionalidades en developer.
2. Validación funcional de los cambios.
3. Registro de cambios mediante commits.
4. Creación de etiquetas de versionamiento.
5. Integración de developer en certification.
6. Integración de certification en main.
7. Creación de la etiqueta de versión certificada.

### 13.3. Convención de versionamiento

Se utiliza una nomenclatura de versiones basada
en tres componentes:

VMAJOR.MINOR.PATCH

- MAJOR: versión principal del proyecto.
- MINOR: incorporación de nuevas funcionalidades.
- PATCH: certificación o ajustes de una versión.

Esta convención se adapta a las etapas de
desarrollo y certificación establecidas para
el proyecto integrador.

### 13.4. Historial de versiones

| Versión | Descripción | Estado |
|---|---|---|
| V1.0.0 | Estructura inicial del proyecto. | Completado |
| V1.0.1 | Carga de datos y análisis exploratorio certificados. | Certificado |
| V1.1.0 | Implementación de ingeniería de características. | Completado |
| V1.2.0 | Entrenamiento, selección y evaluación de modelos. | Completado |
| V1.2.1 | Segundo avance certificado. | Certificado |
| V1.3.0 | Implementación del sistema de monitoreo y documentación. | En desarrollo |
| V1.3.1 | Tercer avance certificado. | Pendiente |
| V1.4.0 | Implementación de la API y contenerización. | Planificado |
| V1.4.1 | Cuarto avance certificado. | Planificado |

### 13.5. Trazabilidad y reproducibilidad

La utilización de commits, ramas y etiquetas
permite identificar el estado del código fuente
correspondiente a cada etapa del proyecto.

La reproducibilidad se complementa mediante:

- Definición explícita de dependencias.
- Utilización de entornos virtuales.
- Configuración de semillas aleatorias.
- Implementación de pipelines de preprocesamiento
  y entrenamiento.
- Documentación de los procedimientos de ejecución.
- Validación de la instalación en un entorno limpio.

La instalación de las dependencias fue validada
en un entorno virtual independiente utilizando
Python 3.14.5 sobre macOS con arquitectura ARM64.

La comprobación mediante pip check no identificó
conflictos entre las dependencias instaladas.

Adicionalmente, se verificó la ejecución de la
aplicación de monitoreo utilizando dicho entorno.

### 13.6. Repositorio

El código fuente y la documentación del proyecto
se encuentran disponibles en:

https://github.com/Alvgonz/PI5_AlvaroGonzalez


## 14. Conclusiones y recomendaciones

### 14.1. Comprensión de los datos

El análisis exploratorio permitió identificar
problemas de calidad, valores atípicos, relaciones
entre variables y un desbalance significativo
en la variable objetivo.

Se identificaron variables relacionadas con el
comportamiento de pago de los clientes, así como
variables que podrían introducir redundancia
o riesgos de fuga de información.

Estos hallazgos permitieron establecer los
criterios utilizados durante la etapa de
ingeniería de características.

### 14.2. Ingeniería de características

Se implementó un proceso reproducible de
limpieza, selección y transformación de datos
mediante Scikit-learn.

La integración del preprocesamiento dentro
de los pipelines de entrenamiento facilita
la reutilización de las transformaciones
durante las etapas de evaluación, monitoreo
y posterior despliegue.

### 14.3. Rendimiento del modelo

Se evaluaron cinco algoritmos de clasificación
supervisada mediante validación cruzada
estratificada de diez folds.

Gradient Boosting fue seleccionado como el
modelo con mayor ROC-AUC promedio.

| Indicador | Resultado |
|---|---:|
| ROC-AUC de validación cruzada | 0.6747 |
| ROC-AUC de prueba | 0.7075 |
| Accuracy de prueba | 95.19 % |
| Precision de prueba | 40.00 % |
| Recall de prueba | 4.00 % |
| F1-Score de prueba | 7.27 % |

Los resultados evidencian una capacidad
moderada de discriminación entre las clases.

Sin embargo, el elevado desbalance de la
variable objetivo y el bajo Recall limitan
la capacidad del modelo para identificar
clientes que no realizan sus pagos a tiempo.

El modelo constituye una línea base para
futuras iteraciones y no debe utilizarse
como mecanismo autónomo de aprobación
o rechazo de créditos.

### 14.4. Sistema de monitoreo

Se implementó un sistema de monitoreo que
permite identificar cambios en las distribuciones
de las variables predictoras mediante cuatro
métodos estadísticos:

- Kolmogorov-Smirnov.
- Population Stability Index.
- Jensen-Shannon Divergence.
- Chi-cuadrado.

El sistema permite analizar individualmente
las variables, clasificar la severidad de
los cambios y evaluar su comportamiento
a lo largo del tiempo.

La incorporación de escenarios de simulación
permite evaluar el comportamiento del sistema
ante diferentes intensidades de cambio
en las distribuciones.

### 14.5. Aplicación interactiva

La aplicación desarrollada mediante Streamlit
integra los procesos de generación de predicciones,
registro de observaciones, detección estadística
y visualización de resultados.

La aplicación permite identificar tendencias,
cambios abruptos y drift significativo persistente,
facilitando la interpretación de los cambios
observados en las poblaciones monitoreadas.

El sistema proporciona alertas y recomendaciones
orientadas a la investigación de cambios en
los datos y a la evaluación del modelo.

### 14.6. Prácticas de MLOps

Durante el desarrollo del proyecto se incorporaron
prácticas orientadas a mejorar la reproducibilidad,
trazabilidad y mantenibilidad de la solución.

Entre ellas se destacan:

- Arquitectura modular.
- Pipelines de preprocesamiento y entrenamiento.
- Control de versiones mediante Git.
- Gestión del repositorio mediante GitHub.
- Estrategia de ramas y certificación.
- Gestión explícita de dependencias.
- Validación en un entorno virtual independiente.
- Generación periódica de predicciones.
- Monitoreo estadístico de los datos.
- Documentación técnica y funcional.

### 14.7. Recomendaciones

Para futuras iteraciones del proyecto se
recomienda:

- Evaluar técnicas de balanceo de clases.
- Optimizar los hiperparámetros del modelo.
- Ajustar el umbral de clasificación según
  los objetivos y costos del negocio.
- Incorporar métricas adicionales como PR-AUC.
- Evaluar la calibración de las probabilidades.
- Validar el rendimiento sobre periodos
  temporales independientes.
- Incorporar datos reales de producción
  al sistema de monitoreo.
- Monitorear el rendimiento predictivo cuando
  se disponga de los resultados reales de pago.
- Evaluar mecanismos de detección de Concept Drift.
- Definir criterios de reentrenamiento y
  validación de nuevas versiones del modelo.

### 14.8. Próxima etapa

La siguiente etapa del proyecto contempla
la exposición del modelo mediante una API
desarrollada con FastAPI y la contenerización
de la solución utilizando Docker.

Esta etapa permitirá completar el ciclo
de desarrollo, evaluación, monitoreo y
despliegue del modelo de Machine Learning.
