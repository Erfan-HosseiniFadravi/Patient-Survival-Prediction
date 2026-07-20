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
from datetime import datetime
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
# (exact copy from the training script to guarantee identical behavior)
# ==========================

TRIAGE_MAP = {"Blue": 0, "Green": 1, "Yellow": 2, "Orange": 3, "Red": 4, "Röd": 4}


def create_strong_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Re-create the same engineered features used during training:
    time-to-care metrics, lactate/SOFA interactions, shock index,
    saturation trajectory, age-related risk, sepsis flags, etc.
    """
    df = df.copy()

    onset = pd.to_datetime(df.get("F2 Disease onset"), errors="coerce")
    arrival = pd.to_datetime(df.get("F5 Arrival time in hospital"), errors="coerce")
    antibiotic = pd.to_datetime(df.get("F14 Antibiotic given"), errors="coerce")

    df["delay_hours"] = ((arrival - onset).dt.total_seconds() / 3600.0).clip(0, 336)
    df["arrival_to_antibiotic_hours"] = ((antibiotic - arrival).dt.total_seconds() / 3600.0).clip(-2, 48)

    if "F22 Lactate" in df.columns:
        lac = pd.to_numeric(df["F22 Lactate"], errors="coerce")
        df["lactate"] = lac.fillna(lac.median())
        df["lactate_high"] = (lac > 3.5).astype(int)

    if "SOFA points" in df.columns:
        sofa_raw = pd.to_numeric(df["SOFA points"], errors="coerce")
        df["SOFA_points_clean"] = sofa_raw.fillna(sofa_raw.median())
        if "lactate" in df.columns:
            df["SOFA_lactate"] = df["SOFA_points_clean"] * df["lactate"]

    hr_ed = pd.to_numeric(df.get("F6G HR/min in ED"), errors="coerce")
    sbp_ed = pd.to_numeric(df.get("F6A SBP in ED"), errors="coerce")
    df["shock_index_ed"] = hr_ed / sbp_ed.replace(0, np.nan)

    sbp_amb = pd.to_numeric(df.get("F4A SBP in ambulance"), errors="coerce")
    df["sbp_drop_ed_vs_amb"] = sbp_amb - sbp_ed

    sat_amb = pd.to_numeric(df.get("F4D Sat% in ambulance"), errors="coerce")
    sat_ed = pd.to_numeric(df.get("F9C Sat%"), errors="coerce")
    sat_ward = pd.to_numeric(df.get("F16C Most deviating saturation in the ward during first 48 hours"), errors="coerce")

    df["sat_amb"] = sat_amb
    df["sat_ed"] = sat_ed
    df["sat_ward_min"] = sat_ward
    df["sat_drop_amb_to_ed"] = sat_ed - sat_amb
    df["sat_drop_ed_to_ward"] = sat_ward - sat_ed

    if "Age (yrs)" in df.columns:
        raw_age = pd.to_numeric(df["Age (yrs)"], errors="coerce")
        df["age"] = raw_age
        df["age_risk"] = np.where(raw_age >= 80, 1.0,
                           np.where(raw_age >= 70, 0.7,
                           np.where(raw_age >= 60, 0.4, 0.0)))
        if "SOFA_points_clean" in df.columns:
            df["age_sofa_interaction"] = df["age"] * df["SOFA_points_clean"]

    if "qSOFA points" in df.columns:
        qsofa = pd.to_numeric(df["qSOFA points"], errors="coerce")
        df["qSOFA_clean"] = qsofa
        if "SOFA_points_clean" in df.columns:
            df["global_severity_score"] = df["SOFA_points_clean"] + df["qSOFA_clean"]

    if "F7 RETTS triage" in df.columns:
        df["triage_score"] = df["F7 RETTS triage"].map(TRIAGE_MAP).fillna(2)

    if "F22 severe sepsis?" in df.columns:
        df["severe_sepsis_flag"] = (df["F22 severe sepsis?"] == "Yes").astype(int)
    if "F22E Renal dysfunction?" in df.columns:
        df["renal_dysfunction_flag"] = (df["F22E Renal dysfunction?"] == "Yes").astype(int)
    if "F22G RLS?" in df.columns:
        df["rls_flag"] = (df["F22G RLS?"] == "Yes").astype(int)

    if "SOFA_points_clean" in df.columns:
        df["SOFA_squared"] = df["SOFA_points_clean"] ** 2
    if "shock_index_ed" in df.columns:
        df["shock_index_ed_squared"] = df["shock_index_ed"] ** 2

    if "SOFA points" in df.columns and "F4A SBP in ambulance" in df.columns:
        sbp_amb2 = pd.to_numeric(df["F4A SBP in ambulance"], errors="coerce")
        df["SOFA_hypotension"] = ((sbp_amb2 < 90).astype(int)) * df["SOFA_points_clean"]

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


# Every raw column referenced inside create_strong_features must exist
# in the input dataframe (even if NaN) so the function does not error out.
RAW_TEMPLATE = {
    "F2 Disease onset": pd.NaT,
    "F5 Arrival time in hospital": pd.NaT,
    "F14 Antibiotic given": pd.NaT,
    "F22 Lactate": np.nan,
    "SOFA points": np.nan,
    "F6G HR/min in ED": np.nan,
    "F6A SBP in ED": np.nan,
    "F4A SBP in ambulance": np.nan,
    "F4D Sat% in ambulance": np.nan,
    "F9C Sat%": np.nan,
    "F16C Most deviating saturation in the ward during first 48 hours": np.nan,
    "Age (yrs)": np.nan,
    "qSOFA points": np.nan,
    "F7 RETTS triage": None,
    "F22 severe sepsis?": None,
    "F22E Renal dysfunction?": None,
    "F22G RLS?": None,
    # Features used directly (without further engineering) by Model B
    "F6H Temp in ED": np.nan,
    "F19I Venous lactate on arrival": np.nan,
    "F4H Temp in ambulance": np.nan,
    "F16A Most deviating systolic blood pressure in the ward during first 48 hours": np.nan,
    "F19D CRP on arrival": np.nan,
    "F19G INR on arrival": np.nan,
    "F20B Most deviating wbc during the first 72 hours": np.nan,
    "F19H Base excess on arival": np.nan,
    "F19A Hb on arrival": np.nan,
    "F30 Days in hospital": np.nan,
    "F18A BW Kg": np.nan,
}


# ==========================
# User input schema (Pydantic)
# ==========================

class PatientInput(BaseModel):
    age: float = Field(..., description="Patient age in years (Age (yrs))")
    sofa_points: Optional[float] = Field(None, description="SOFA score")
    severe_sepsis: Optional[str] = Field(
        None, description="Is this severe sepsis? 'Yes' or 'No'"
    )
    temp_ed: Optional[float] = Field(None, description="Body temperature in ED (°C) — F6H Temp in ED")
    lactate_arrival: Optional[float] = Field(None, description="Venous lactate on arrival — F19I")
    temp_ambulance: Optional[float] = Field(None, description="Body temperature in ambulance — F4H")
    disease_onset: Optional[datetime] = Field(None, description="Disease onset time — F2")
    arrival_time: Optional[datetime] = Field(None, description="Hospital arrival time — F5")
    sbp_ward_48h: Optional[float] = Field(None, description="Most deviating SBP in the ward during first 48h — F16A")
    crp_arrival: Optional[float] = Field(None, description="CRP on arrival — F19D")
    inr_arrival: Optional[float] = Field(None, description="INR on arrival — F19G")
    wbc_72h: Optional[float] = Field(None, description="Most deviating WBC during first 72h — F20B")
    base_excess_arrival: Optional[float] = Field(None, description="Base excess on arrival — F19H")
    hb_arrival: Optional[float] = Field(None, description="Hemoglobin on arrival — F19A")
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
    raw["F4H Temp in ambulance"] = payload.temp_ambulance
    raw["F2 Disease onset"] = payload.disease_onset
    raw["F5 Arrival time in hospital"] = payload.arrival_time
    raw["F16A Most deviating systolic blood pressure in the ward during first 48 hours"] = payload.sbp_ward_48h
    raw["F19D CRP on arrival"] = payload.crp_arrival
    raw["F19G INR on arrival"] = payload.inr_arrival
    raw["F20B Most deviating wbc during the first 72 hours"] = payload.wbc_72h
    raw["F19H Base excess on arival"] = payload.base_excess_arrival
    raw["F19A Hb on arrival"] = payload.hb_arrival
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
