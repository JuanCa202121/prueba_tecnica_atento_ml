# Prediccion de Venta a Clientes (Churn) - README

## Resumen del proyecto
Este repositorio contiene la solucion a la prueba tecnica de Machine Learning. El objetivo es estimar la probabilidad de que un registro corresponda a **Venta** (clase positiva) a partir de informacion demografica y transaccional de un call center. Se desarrollo un pipeline reproducible en Python que cubre:

- Exploracion de datos (EDA) con exportes a `artifacts/` para documentar tipologias, valores unicos, distribucion de clases y nulos.
- Ingenieria de variables: derivacion de antiguedades desde fechas, indicadores binarios, log-transform a recuentos e indicadores de completitud por fila.
- Entrenamiento y validacion cruzada estratificada (5 folds) de Regresion Logistica y XGBoost, con optimizacion automatica del umbral segun F1-score.
- Busqueda aleatoria de hiperparametros para XGBoost (`RandomizedSearchCV`, 25 iteraciones) y calculo de importancias por permutacion para interpretabilidad.
- Generacion de matriz de confusion, reporte de clasificacion y archivos de predicciones para su entrega.

Metricas out-of-fold (mejor modelo XGBoost):

| Modelo | Accuracy | Precision | Recall | F1 | ROC-AUC | Umbral |
| --- | --- | --- | --- | --- | --- | --- |
| XGB | 0.873 | 0.431 | 0.525 | 0.473 | 0.819 | 0.586 |
| LogReg | 0.735 | 0.230 | 0.611 | 0.334 | 0.721 | 0.586 |

## Requisitos y entorno
- Python 3.11 (probado)
- Dependencias clave: `pandas`, `numpy`, `scikit-learn==1.6.1`, `xgboost>=2.0`, `matplotlib`, `openpyxl`

Para replicar el entorno:
```bash
python -m venv .venv
. .venv/Scripts/Activate.ps1  # PowerShell en Windows
pip install -r requirements.txt
```

## Estructura relevante
```
artifacts/        <- resumenes EDA, metricas, reportes, matriz, importancias, predicciones de ejemplo
models/           <- pipelines serializados (`modelo_churn.pkl`, `threshold.json`)
data/             <- dataset entregado (`Base Prueba Tecnica ML.xlsx`)
prueba_tecnica_atento_ml.ipynb <- notebook principal con el flujo completo (Pasos 1-7)
```

## Flujo de trabajo
1. **EDA (Paso 1)**: ejecutar celdas del notebook para generar `eda_summary.csv`, `eda_value_counts.txt` y graficos.
2. **Ingenieria de variables (Paso 2)**: la funcion `engineer_features` estandariza tipos y produce la matriz lista para modelar.
3. **Validacion cruzada (Paso 3)**: `cross_validate_pipeline` calcula metricas y umbral optimo para cada modelo.
4. **Entrenamiento final (Paso 4)**: `train_and_evaluate` reentrena con todo el dataset, guarda `modelo_churn.pkl`, `threshold.json` y `metrics.json`.
5. **Interpretabilidad (Paso 5)**: `compute_feature_importance` genera `feature_importance.csv` mediante importancias por permutacion.
6. **Scoring de ejemplo (Paso 6)**: `predict_file` produce `predicciones_demo.xlsx` con `score_venta` y `pred_venta`.
7. **Matriz de confusion y reporte (Paso 7)**: guarda `confusion_matrix.png/csv` y `classification_report.txt`.

## Uso del script de inferencia
Para puntuar un archivo nuevo (por ejemplo `samples/sample_input.xlsx`) y guardar las predicciones:
```bash
python predict.py samples/sample_input.xlsx artifacts/predicciones_from_cli.xlsx
```
- Acepta archivos `.xlsx` y `.csv`. Si el Excel tiene varias hojas, anade `--sheet Nombre` o `--sheet 0`.
- Reutiliza el pipeline y el umbral entrenados (`models/modelo_churn.pkl`, `models/threshold.json`).
- El archivo de salida replica las columnas originales mas `score_venta` (probabilidad) y `pred_venta` (0/1).

## Decisiones clave
- **Clase positiva**: `Venta` (aprox. 11 % del dataset); la clase negativa es `No Venta`.
- **Umbral adaptativo**: se calcula con F1 para balancear precision y recall en la clase minoritaria.
- **Preprocesamiento**: mediana para numericas y modo + OneHot con imputacion "MISSING" para categoricas; tolera categorias nuevas.
- **Hiperparametros XGB**: busqueda aleatoria con `scale_pos_weight` y parametros como `max_depth`, `min_child_weight`, `gamma`, etc.

## Monitoreo y proximos pasos
- **Monitorizar** distribucion de las variables de entrada, recall y tasa de falsos positivos; alertar si el recall cae >10 %.
- **Reentrenar** mensualmente o cuando se detecte drift significativo; versionar datasets y modelos.
- **Mejoras**: incluir variables de interaccion, evaluar tecnicas de balanceo (SMOTE, focal loss) y calibracion (`CalibratedClassifierCV`).

## Como comunicar los resultados
- Destacar que el modelo identifica ~52 % de las ventas con 43 % de precision; ajustar el umbral segun la estrategia para balancear recall/precisión.
- Incluir la matriz de confusion (`artifacts/confusion_matrix.png`) y explicar aciertos/errores.
- Mencionar variables clave desde `feature_importance.csv` (ej. `fecha_nacimiento.1_month`, `cod_ciudad`, `fecha_apertura_quarter`).

---
Ultima actualizacion: 2025-09-16
