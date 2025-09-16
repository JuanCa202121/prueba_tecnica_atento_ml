#!/usr/bin/env python
"""CLI para puntuar archivos nuevos con el modelo entrenado."""
from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd

# Configuración
TARGET_COL = "Tipificacion"
POSITIVE_LABEL = "Venta"
ID_COLS = ["documento"]
DUPLICATE_COLS = ["edad", "fecha_nacimiento"]
DATE_COLS_RAW_TO_PARSE = ["fecha_vinculacion", "fecha_apertura", "fecha_nacimiento.1"]
DROP_AFTER_PARSE = ["fecha_vinculacion", "fecha_apertura", "fecha_nacimiento.1"]
REF_DATE_STR = "2025-01-01"
MODEL_PATH = Path("models/modelo_churn.pkl")
THRESHOLD_PATH = Path("models/threshold.json")


def _load_model(model_path: Path, threshold_path: Path) -> tuple[Any, float]:
    with open(model_path, "rb") as f:
        pipe = pickle.load(f)
    with open(threshold_path, "r", encoding="utf-8") as f:
        info = json.load(f)
    thr = float(info.get("threshold", 0.5))
    return pipe, thr


def parse_date_series(s: pd.Series) -> pd.Series:
    """Convertir series con fechas mixtas (serial Excel, yyyymmdd, texto) a datetime."""
    if pd.api.types.is_numeric_dtype(s):
        non_na = s.dropna()
        if not non_na.empty:
            try:
                lengths = non_na.astype("Int64").astype(str).str.len().value_counts()
                if len(lengths) and lengths.index[0] == 8:
                    return pd.to_datetime(s.astype("Int64").astype(str), format="%Y%m%d", errors="coerce")
            except Exception:
                pass
        try:
            return pd.to_datetime("1899-12-30") + pd.to_timedelta(s, unit="D")
        except Exception:
            return pd.to_datetime(s, errors="coerce")
    return pd.to_datetime(s, errors="coerce")


def make_target(df: pd.DataFrame) -> pd.Series:
    """Crear target binaria 1=Venta, 0=No Venta."""
    return (
        df[TARGET_COL].astype(str).str.strip().str.upper() == POSITIVE_LABEL.upper()
    ).astype(int)


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Reproducir la ingeniería de variables usada durante el entrenamiento."""
    out = df.copy()
    if TARGET_COL in out.columns:
        out["target"] = make_target(out)
    else:
        out["target"] = np.nan

    drop_cols = list(set(ID_COLS + [TARGET_COL] + DUPLICATE_COLS))
    for col in drop_cols:
        if col in out.columns:
            out.drop(columns=col, inplace=True)

    for col in DATE_COLS_RAW_TO_PARSE:
        if col in out.columns:
            out[col] = parse_date_series(out[col])

    ref_date = pd.to_datetime(REF_DATE_STR)
    if "fecha_vinculacion" in out.columns:
        out["antig_vinc_dias"] = (ref_date - out["fecha_vinculacion"]).dt.days
    if "fecha_apertura" in out.columns:
        out["antig_cta_dias"] = (ref_date - out["fecha_apertura"]).dt.days
    if {"fecha_vinculacion", "fecha_apertura"}.issubset(out.columns):
        out["gap_vinc_apertura_dias"] = (out["fecha_vinculacion"] - out["fecha_apertura"]).dt.days

    for col in DATE_COLS_RAW_TO_PARSE:
        if col in out.columns:
            out[f"{col}_year"] = out[col].dt.year
            out[f"{col}_month"] = out[col].dt.month
            out[f"{col}_quarter"] = out[col].dt.quarter

    if "Edad" in out.columns and "edad_calc" not in out.columns:
        out["edad_calc"] = out["Edad"]
    if "numero_hijos" in out.columns:
        out["tiene_hijos"] = (out["numero_hijos"] > 0).astype(int)
        out["log_numero_hijos"] = np.log1p(out["numero_hijos"].clip(lower=0))

    out["row_missing_count"] = out.isna().sum(axis=1)
    out["row_missing_frac"] = out.isna().mean(axis=1)

    for col in DROP_AFTER_PARSE:
        if col in out.columns:
            out.drop(columns=col, inplace=True)

    for col in out.select_dtypes(include=["object"]).columns:
        out[col] = out[col].astype(str)

    return out


def load_input(path: Path, sheet: int | str | None) -> pd.DataFrame:
    if path.suffix.lower() == ".xlsx":
        return pd.read_excel(path, sheet_name=sheet if sheet is not None else 0)
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path)
    raise ValueError(f"Formato no soportado: {path.suffix}")


def write_output(df: pd.DataFrame, path: Path) -> None:
    if path.suffix.lower() == ".xlsx":
        df.to_excel(path, index=False)
    else:
        df.to_csv(path, index=False)


def predict_file(input_path: Path, output_path: Path, sheet: int | str | None) -> Path:
    if not MODEL_PATH.exists() or not THRESHOLD_PATH.exists():
        raise FileNotFoundError("Modelo u umbral no encontrados en la carpeta models/.")

    raw = load_input(input_path, sheet)
    feat = engineer_features(raw)
    X = feat.drop(columns=["target"], errors="ignore")

    pipe, thr = _load_model(MODEL_PATH, THRESHOLD_PATH)

    if hasattr(pipe.named_steps.get("clf"), "predict_proba"):
        scores = pipe.predict_proba(X)[:, 1]
    else:
        scores = pipe.decision_function(X)
    preds = (scores >= thr).astype(int)

    out = raw.copy()
    out["score_venta"] = scores
    out["pred_venta"] = preds

    write_output(out, output_path)
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Puntuar nuevos datos con el modelo de churn/venta")
    parser.add_argument("input", type=Path, help="Archivo de entrada (.xlsx o .csv)")
    parser.add_argument("output", type=Path, help="Ruta de salida para las predicciones")
    parser.add_argument("--sheet", help="Hoja a leer si el archivo es Excel", default=None)
    args = parser.parse_args()

    try:
        output_path = predict_file(args.input, args.output, args.sheet)
    except Exception as exc:
        raise SystemExit(f" Error durante la predicción: {exc}") from exc
    print(f"Predicciones guardadas en: {output_path}")


if __name__ == "__main__":
    main()
