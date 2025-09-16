# Predicción de Venta a Clientes (Churn) — README

## Resumen del proyecto
Este repositorio contiene la solución a la prueba técnica de Machine Learning propuesta. El objetivo es estimar la probabilidad de que un registro corresponda a **Venta** (clase positiva) a partir de información demográfica y transaccional de un call center. Se desarrolló un pipeline reproducible en Python que cubre:

- Exploración de datos (EDA) con exportes a `artifacts/` para documentar tipologías, valores únicos, distribución de clases y nulos.
- Ingeniería de variables: derivación de antigüedades desde fechas, indicadores binarios, log-transform a recuentos e indicadores de completitud por fila.
- Entrenamiento y validación cruzada estratificada (5 folds) de dos modelos supervisados (Regresión Logística y XGBoost), con optimización automática del umbral según F1-score.
- Búsqueda aleatoria de hiperparámetros para XGBoost (`RandomizedSearchCV`, 25 iteraciones) y cálculo de importancias por permutación para interpretabilidad.
- Generación de matriz de confusión, reporte de clasificación y archivos de predicciones para su entrega.

El mejor desempeño se obtuvo con **XGBoost**, alcanzando (validación cruzada out-of-fold):

| Modelo | Accuracy | Precision | Recall | F1 | ROC-AUC | Umbral |
| --- | --- | --- | --- | --- | --- | --- |
| XGB | 0.873 | 0.431 | 0.525 | 0.473 | 0.819 | 0.586 |
| LogReg | 0.735 | 0.230 | 0.611 | 0.334 | 0.721 | 0.586 |

## Requisitos y entorno
- Python 3.11 (probado)
- Dependencias clave: `pandas`, `numpy`, `scikit-learn>=1.6.1`, `xgboost>=2.0`, `matplotlib`, `openpyxl`

Para replicar el entorno:
```bash
python -m venv .venv
. .venv/Scripts/Activate.ps1   # PowerShell en Windows
ypip install -r requirements.txt  # (crear según necesidades)
```
> Nota: genera un `requirements.txt` con `pip freeze` si quieres dejar el entorno cerrado.

## Estructura relevante
```
artifacts/        ← resúmenes EDA, métricas, reportes, matriz, importancias, predicciones de ejemplo
models/           ← pipelines serializados (`modelo_churn.pkl`, `threshold.json`)
data/             ← dataset entregado (`Base Prueba Técnica ML.xlsx`)
prueba_tecnica_atento_ml.ipynb ← notebook principal con el flujo completo (Pasos 1–7)
```

## Flujo de trabajo
1. **EDA (Paso 1)**: ejecutar celdas del notebook para generar `eda_summary.csv`, `eda_value_counts.txt` y gráficos al gusto.
2. **Ingeniería de variables (Paso 2)**: la función `engineer_features` estandariza tipos y produce la matriz lista para modelar.
3. **Validación cruzada (Paso 3)**: `cross_validate_pipeline` calcula métricas y umbral óptimo para cada modelo.
4. **Entrenamiento final (Paso 4)**: `train_and_evaluate` reentrena con todo el dataset, guarda `modelo_churn.pkl` y `threshold.json`, además de `metrics.json`.
5. **Interpretabilidad (Paso 5)**: `compute_feature_importance` genera `feature_importance.csv` mediante importancias por permutación.
6. **Scoring de ejemplo (Paso 6)**: `predict_file` produce `predicciones_demo.xlsx` con columnas `score_venta` y `pred_venta`.
7. **Matriz de confusión y reporte (Paso 7)**: muestra y guarda `confusion_matrix.png/csv` y `classification_report.txt`.

Todos los artefactos intermedios quedan en `artifacts/` para ser usados en la documentación y el informe ejecutivo.

## Script de inferencia pendiente
Aunque el notebook incluye la función `predict_file`, falta empaquetarla en un script CLI (`predict.py`) solicitado en la prueba. Sugerencia mínima:
```python
import argparse
from pathlib import Path
from pipeline import predict_file  # reutilizar la función actual

parser = argparse.ArgumentParser()
parser.add_argument('--input', required=True)
parser.add_argument('--output', required=True)
args = parser.parse_args()
predict_file(args.input, args.output)
```

## Decisiones clave
- **Clase positiva**: `Venta`, porque en la prueba se pide identificar quién concretó la venta (el dataset está desbalanceado con ~11% de ventas).
- **Umbral adaptativo**: se calcula con F1 para balancear precisión/recall ante la clase minoritaria.
- **Imputación y normalización**: mediana para numéricas y valor más frecuente + OneHot para categóricas, evitando errores por categorías nuevas.
- **Hiperparámetros XGB**: búsqueda aleatoria (25 iteraciones) con `scale_pos_weight` por desbalance y parámetros como `max_depth`, `min_child_weight`, `gamma`, etc.

## Monitoreo y próximos pasos
- **Monitorización**: registrar semanalmente distribución de entrada (drift), recall y tasa de falsos positivos. Alerta si el recall cae >10% o si la tasa de ventas baja respecto al histórico.
- **Retraining**: plan mensual o cuando se detecte drift significativo. Guardar los datasets usados para entrenar cada versión y mantener versionado del modelo.
- **Mejoras**: incluir variables de interacción (e.g., ratio productos/antigüedad), evaluar técnicas de balanceo (SMOTE, focal loss) y considerar calibración de probabilidades (`CalibratedClassifierCV`).

## Cómo citar resultados en el informe
- Para el público no técnico: destacar que el modelo identifica ~52% de las ventas con 43% de precisión, reduciendo ruido versus campañas masivas.
- Incluir la matriz de confusión (`artifacts/confusion_matrix.png`) para visualizar aciertos/errores.
- Resaltar variables más influyentes desde `feature_importance.csv` (ej. `estado_civil__DIVORCIADO`, `segmento__plus`, `cod_departamento`).

---> Última actualización: 2025-09-16
