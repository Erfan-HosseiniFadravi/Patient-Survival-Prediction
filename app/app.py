"""
FastAPI service for Model B (Logistic Regression + Tree-selected features + Youden J threshold)

Run:
    pip install -r requirements.txt
    uvicorn app:app --reload --port 8000

Then open the interactive docs at:
    http://127.0.0.1:8000/docs
"""

import os
import numpy as np
import pandas as pd
import joblib
from pathlib import Path
from fastapi import FastAPI, HTTPException

from fastapi.responses import HTMLResponse

from pydantic import BaseModel, Field
from typing import Optional
from contextlib import asynccontextmanager

# ==========================
# Load the saved pipeline
# ==========================

# ==========================
# Lifespan: load model at startup
# ==========================
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "outputs" / "model_b_pipeline.joblib"

# Global variable to hold all artifacts
artifact = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    global artifact
    if not os.path.exists(MODEL_PATH):
        raise RuntimeError(
            f"Model file not found at {MODEL_PATH}. "
            "Run the training notebook and save the model first."
        )
    artifact = joblib.load(MODEL_PATH)
    print("Model artifacts loaded successfully.")
    yield
    # Shutdown: nothing to clean up here
    print("Shutting down...")

# ==========================
# Create FastAPI app
# ==========================
app = FastAPI(
    title="Sepsis 28-day Mortality Predictor (Model B)",
    description="Logistic Regression + GBM-selected features + Youden J threshold",
    version="1.0.0",
    lifespan=lifespan,
)


# ==========================
# Constants required for feature engineering
# ==========================


def create_strong_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    The full training script computes ~25 engineered features (time-to-care
    deltas, shock index, saturation trajectory, triage score, sepsis flags,
    qSOFA composite, SOFA interactions, etc.). Model B's GBM feature
    selection only kept 4 of those as part of its final 15 tree_features:

        - SOFA_points_clean   -> intermediate, feeds age_sofa_interaction
        - age                 -> tree_feature itself, feeds age_sofa_interaction
        - age_sofa_interaction -> tree_feature
        - sat_amb             -> tree_feature (ambulance oxygen saturation)

    Every other engineered feature (delay_hours, lactate/lactate_high,
    shock_index_ed, triage_score, severe_sepsis_flag, qSOFA_clean,
    SOFA_squared, ...) gets computed during training but is then dropped
    before scoring because it never made the tree_features list — and at
    inference it would need raw inputs (F22 Lactate, F6G HR/min in ED,
    F7 RETTS triage, disease-onset/arrival timestamps, ...) this API
    never collects. Computing them here would be dead code: they'd end up
    as NaN and get silently imputed away regardless, so they're omitted.

    If you ever retrain and Model B's selected features change, re-check
    this function against the new select_top_features_tree() output.
    """
    df = df.copy()

    if "SOFA points" in df.columns:
        sofa_raw = pd.to_numeric(df["SOFA points"], errors="coerce")
        df["SOFA_points_clean"] = sofa_raw.fillna(sofa_raw.median())

    if "Age (yrs)" in df.columns:
        df["age"] = pd.to_numeric(df["Age (yrs)"], errors="coerce")
        if "SOFA_points_clean" in df.columns:
            df["age_sofa_interaction"] = df["age"] * df["SOFA_points_clean"]

    df["sat_amb"] = pd.to_numeric(df.get("F4D Sat% in ambulance"), errors="coerce")

    return df


def transform_with_fitted_pipeline(X_raw, numeric_cols, available_cat_cols, num_imputer, cat_pipe):
    """
    Apply the already-fitted numeric imputer and categorical encoder
    to a new (single-row) raw feature dataframe.
    """
    X_num = pd.DataFrame(
        num_imputer.transform(X_raw[numeric_cols]),
        columns=numeric_cols,
        index=X_raw.index,
    )
    if cat_pipe is not None and available_cat_cols:
        cat_feat_names = cat_pipe.get_feature_names_out(available_cat_cols)
        X_cat = pd.DataFrame(
            cat_pipe.transform(X_raw[available_cat_cols]),
            columns=cat_feat_names,
            index=X_raw.index,
        )
        return pd.concat([X_num, X_cat], axis=1)
    return X_num


# RAW_TEMPLATE lists exactly the raw columns Model B's tree_features
# depend on (directly, or via create_strong_features above). Nothing
# else needs to be collected from the user or placeholder-filled here —
# any other column the fitted pipeline expects (numeric_cols /
# available_cat_cols) is auto-filled as NaN/None further down in
# build_feature_vector() and then imputed with its training median /
# most-frequent value, exactly as if it had been collected and left blank.
RAW_TEMPLATE = {
    "Age (yrs)": np.nan,
    "SOFA points": np.nan,
    "F22 severe sepsis?": None,
    "F6H Temp in ED": np.nan,
    "F19I Venous lactate on arrival": np.nan,
    "F16A Most deviating systolic blood pressure in the ward during first 48 hours": np.nan,
    "F19D CRP on arrival": np.nan,
    "F19H Base excess on arival": np.nan,
    "F19A Hb on arrival": np.nan,
    "F19C Platelets on arrival": np.nan,
    "B-NEUTROphils on arrival": np.nan,
    "F4D Sat% in ambulance": np.nan,
    "BMI": np.nan,
    "F30 Days in hospital": np.nan,
    "F18A BW Kg": np.nan,
}


# ==========================
# User input schema (Pydantic)
# ==========================

class PatientInput(BaseModel):
    """
    Only the raw fields that actually feed one of Model B's 15
    tree-selected features (or the engineered features derived from them)
    are collected here. See select_top_features_tree() output in the
    training notebook for the exact list.
    """

    age: float = Field(..., description="Patient age in years — Age (yrs)")
    sofa_points: Optional[float] = Field(None, description="SOFA score — SOFA points")
    severe_sepsis: Optional[str] = Field(
        None, description="Is this severe sepsis? 'Yes' or 'No' — F22 severe sepsis?"
    )
    temp_ed: Optional[float] = Field(None, description="Body temperature in ED (°C) — F6H Temp in ED")
    lactate_arrival: Optional[float] = Field(None, description="Venous lactate on arrival (mmol/L) — F19I")
    sbp_ward_48h: Optional[float] = Field(
        None, description="Most deviating systolic BP in the ward during first 48h (mmHg) — F16A"
    )
    crp_arrival: Optional[float] = Field(None, description="CRP on arrival (mg/L) — F19D")
    base_excess_arrival: Optional[float] = Field(None, description="Base excess on arrival — F19H")
    hb_arrival: Optional[float] = Field(None, description="Hemoglobin on arrival (g/L) — F19A")
    platelets_arrival: Optional[float] = Field(None, description="Platelet count on arrival — F19C")
    neutrophils_arrival: Optional[float] = Field(None, description="B-Neutrophils on arrival — B-NEUTROphils on arrival")
    sat_ambulance: Optional[float] = Field(None, description="Oxygen saturation (%) in ambulance — F4D Sat% in ambulance")
    bmi: Optional[float] = Field(None, description="Body Mass Index — BMI")
    days_in_hospital: Optional[float] = Field(
        None,
        description=(
            "Days in hospital — F30. Note: this value is typically only known "
            "after discharge, so it is usually unavailable for real-time "
            "prediction at admission time."
        ),
    )
    bw_kg: Optional[float] = Field(None, description="Body weight in kg — F18A")


class PredictionOutput(BaseModel):
    probability_of_death_28d: float
    predicted_label: str
    threshold_used: float
    features_used: dict


# ==========================
# Build the feature vector for one patient
# ==========================

def build_feature_vector(payload: PatientInput) -> pd.DataFrame:
    raw = dict(RAW_TEMPLATE)  # copy

    raw["Age (yrs)"] = payload.age
    raw["SOFA points"] = payload.sofa_points
    raw["F22 severe sepsis?"] = payload.severe_sepsis
    raw["F6H Temp in ED"] = payload.temp_ed
    raw["F19I Venous lactate on arrival"] = payload.lactate_arrival
    raw["F16A Most deviating systolic blood pressure in the ward during first 48 hours"] = payload.sbp_ward_48h
    raw["F19D CRP on arrival"] = payload.crp_arrival
    raw["F19H Base excess on arival"] = payload.base_excess_arrival
    raw["F19A Hb on arrival"] = payload.hb_arrival
    raw["F19C Platelets on arrival"] = payload.platelets_arrival
    raw["B-NEUTROphils on arrival"] = payload.neutrophils_arrival
    raw["F4D Sat% in ambulance"] = payload.sat_ambulance
    raw["BMI"] = payload.bmi
    raw["F30 Days in hospital"] = payload.days_in_hospital
    raw["F18A BW Kg"] = payload.bw_kg

    df = pd.DataFrame([raw])
    df = create_strong_features(df)

    numeric_cols = artifact["numeric_cols"]
    available_cat_cols = artifact["available_cat_cols"]

    # Add any column the pipeline expects but is missing here, as NaN
    for col in numeric_cols:
        if col not in df.columns:
            df[col] = np.nan
    for col in available_cat_cols:
        if col not in df.columns:
            df[col] = None

    X_all = transform_with_fitted_pipeline(
        df, numeric_cols, available_cat_cols,
        artifact["num_imputer"], artifact["cat_pipe"],
    )

    # Align exactly with the column order the scaler was fitted on
    X_all = X_all.reindex(columns=artifact["scaled_columns"], fill_value=0.0)

    X_scaled = pd.DataFrame(
        artifact["scaler_all"].transform(X_all),
        columns=artifact["scaled_columns"],
        index=X_all.index,
    )

    tree_features = artifact["tree_features"]
    X_final = X_scaled[tree_features]
    return X_final


# ==========================
# Prediction endpoint
# ==========================


@app.get("/predict")
def predict():
    with open(BASE_DIR / "predict.html", "r", encoding="utf-8") as f:
        html_content = f.read()
    return HTMLResponse(content=html_content, status_code=200)



@app.post("/predict", response_model=PredictionOutput)
def predict(payload: PatientInput):
    if artifact is None:
        raise HTTPException(status_code=503, detail="Model is not loaded yet.")

    X_final = build_feature_vector(payload)

    model = artifact["model"]
    threshold = artifact["threshold"]

    proba_death = float(model.predict_proba(X_final)[:, 1][0])
    label = "Died within 28 days" if proba_death >= threshold else "Alive at 28 days"

    return PredictionOutput(
        probability_of_death_28d=round(proba_death, 4),
        predicted_label=label,
        threshold_used=threshold,
        features_used=X_final.iloc[0].round(4).to_dict(),
    )


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": artifact is not None}
