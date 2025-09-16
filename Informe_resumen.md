# Informe para Cliente — Resumen Científico

## Portada
**Proyecto:** Predicción de probabilidad de venta en call center ficticio
**Consultor:** (Tu nombre aquí)
**Fecha:** (Actualizar fecha de entrega)

## Resumen Ejecutivo
- Se construyó un modelo predictivo para priorizar registros con alta probabilidad de concretar una venta.
- El mejor modelo (XGBoost) identifica ~52 % de las ventas con una precisión de 43 %, permitiendo focalizar esfuerzos comerciales con menos ruido que el abordaje masivo.
- Los principales impulsores detectados son el estado civil, el segmento de cliente y códigos geográficos, lo que permite diseñar mensajes personalizados.

## Metodología
1. **Exploración y limpieza**: análisis de estructura, valores nulos y duplicados; generación de antigüedades y señales de completitud.
2. **Ingeniería de variables**: derivación de indicadores desde fechas, log-transform de contadores y normalización de categóricas mediante one-hot encoding.
3. **Modelado**: validación cruzada estratificada (5 folds) probando Regresión Logística y XGBoost, con búsqueda de hiperparámetros aleatoria (25 iteraciones) y optimización del umbral vía F1-score.
4. **Evaluación**: métricas out-of-fold, matriz de confusión y reporte de clasificación para interpretar el comportamiento del modelo.
5. **Interpretabilidad**: importancia por permutación para destacar las características más influyentes.

## Resultados
- **Métricas clave (validación cruzada):** Accuracy 0.873, Precision 0.431, Recall 0.525, F1 0.473, ROC-AUC 0.819.
- **Matriz de confusión:** disponible en `artifacts/confusion_matrix.png`. Muestra 4 102 ventas correctamente identificadas vs. 3 717 ventas omitidas.
- **Variables más influyentes:** `estado_civil__DIVORCIADO`, `segmento__plus`, `cod_departamento`, `cod_ciudad`, `numero_hijos`.
- **Predicciones de ejemplo:** archivo `artifacts/predicciones_demo.xlsx` con puntaje y etiqueta final por registro.

## Conclusiones y Recomendaciones
- El modelo permite priorizar contactos con mayor probabilidad de venta, reduciendo esfuerzos en segmentos de baja conversión.
- Se recomienda aplicar acciones de retención/comercial específicas sobre los segmentos con mayor score y monitorear la ejecución.
- Implementar un piloto en producción controlando el volumen de falsos positivos antes de un despliegue masivo.

## Próximos Pasos
1. Integrar el modelo en un flujo automatizado de scoring diario/semanal.
2. Incorporar nuevas fuentes (historial de campañas, comportamiento digital) para mejorar precision.
3. Establecer métricas de monitoreo (recall, tasa de conversión real, drift de variables) y un calendario de reentrenamiento mensual.
4. Evaluar calibración de probabilidades y técnicas de balance para ajustar recall según las necesidades del negocio.

> Este resumen puede copiarse a Word/PDF y complementarse con gráficas exportadas desde `artifacts/`.
