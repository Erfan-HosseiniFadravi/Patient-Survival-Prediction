"""
debug_pipeline.py

Run this next to app.py (same folder, so `outputs/model_b_pipeline.joblib`
is reachable) to sanity-check that Model B is behaving as expected --
without starting the FastAPI server at all.

For a handful of example patients it prints the dataframe at EVERY stage:

    1. Raw input values
    2. What create_strong_features() computed (age, SOFA_points_clean,
       age_sofa_interaction, sat_amb)
    3. What the fitted imputer + one-hot encoder produced (X_all) --
       this is exactly the stage where a category typo silently zeroes
       out a column, so it's printed explicitly
    4. What the fitted scaler produced, restricted to the final 15
       tree_features actually fed to the model
    5. The resulting probability + label

It also runs three automated checks, not just eyeballing:

    - Category check: before transforming, compares every categorical
      value you supply against the categories the encoder actually
      learned during training. Catches typos/wrong values BEFORE they
      silently become an all-zero one-hot row (this is the exact bug
      class behind the "unknown categories" warning from before).
    - Coefficient sign check: since Model B is a LogisticRegression,
      prints each tree_feature's coefficient so you can eyeball whether
      the direction makes clinical sense (higher lactate -> higher risk
      should be a positive coefficient, etc).
    - Sensitivity sweep: varies one feature at a time (e.g. lactate
      1 -> 15) holding everything else fixed, so you can see whether the
      predicted probability moves in a plausible direction.

Usage:
    python debug_pipeline.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import joblib

sys.path.insert(0, str(Path(__file__).resolve().parent))
import app as appmod  # noqa: E402  (import after sys.path tweak)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "outputs" / "model_b_pipeline.joblib"


def load_artifact():
    if not MODEL_PATH.exists():
        raise SystemExit(f"Model file not found at {MODEL_PATH}")
    return joblib.load(MODEL_PATH)


def find_onehot_categories(cat_pipe, available_cat_cols):
    """Find the fitted OneHotEncoder inside cat_pipe (whatever step name
    it has) and return {raw_column_name: [learned categories]}."""
    from sklearn.preprocessing import OneHotEncoder

    onehot = None
    for step in getattr(cat_pipe, "named_steps", {}).values():
        if isinstance(step, OneHotEncoder):
            onehot = step
            break
    if onehot is None:
        return {}
    return dict(zip(available_cat_cols, onehot.categories_))


def check_categorical_values(payload, artifact):
    """Flag any supplied categorical value the encoder has never seen."""
    learned = find_onehot_categories(artifact["cat_pipe"], artifact["available_cat_cols"])
    supplied = {"F22 severe sepsis?": payload.severe_sepsis}  # only field this API collects

    problems = []
    for col, value in supplied.items():
        if value is None:
            continue
        cats = learned.get(col)
        if cats is not None and value not in cats:
            problems.append(
                f"  '{col}' = {value!r} is NOT in the learned categories {list(cats)} "
                f"-> will be silently one-hot-encoded as all zeros"
            )
    return problems


def build_raw_dict(payload):
    raw = dict(appmod.RAW_TEMPLATE)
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
    return raw


def run_example(name, payload, artifact, verbose=True):
    print(f"\n{'=' * 70}\n{name}\n{'=' * 70}")

    problems = check_categorical_values(payload, artifact)
    if problems:
        print("CATEGORY MISMATCH WARNING:")
        for p in problems:
            print(p)
    else:
        print("Category check: OK (supplied categorical value(s) match training categories)")

    raw = build_raw_dict(payload)
    if verbose:
        print("\n[1] Raw input (non-null only):")
        for k, v in raw.items():
            if v is not None and not (isinstance(v, float) and np.isnan(v)):
                print(f"    {k}: {v}")

    df = pd.DataFrame([raw])
    df = appmod.create_strong_features(df)

    if verbose:
        print("\n[2] After create_strong_features (engineered columns):")
        for col in ["SOFA_points_clean", "age", "age_sofa_interaction", "sat_amb"]:
            print(f"    {col}: {df[col].iloc[0]}")

    numeric_cols = artifact["numeric_cols"]
    available_cat_cols = artifact["available_cat_cols"]
    missing_numeric = [c for c in numeric_cols if c not in df.columns]
    missing_cat = [c for c in available_cat_cols if c not in df.columns]
    if missing_numeric or missing_cat:
        fill = pd.DataFrame(
            {**{c: [np.nan] for c in missing_numeric}, **{c: [None] for c in missing_cat}},
            index=df.index,
        )
        df = pd.concat([df, fill], axis=1)

    X_all = appmod.transform_with_fitted_pipeline(
        df, numeric_cols, available_cat_cols,
        artifact["num_imputer"], artifact["cat_pipe"],
    )

    if verbose:
        print("\n[3] After impute + one-hot encode (X_all) - severe-sepsis column(s):")
        sepsis_cols = [c for c in X_all.columns if c.startswith("F22 severe sepsis?")]
        for c in sepsis_cols:
            print(f"    {c}: {X_all[c].iloc[0]}")

    X_all = X_all.reindex(columns=artifact["scaled_columns"], fill_value=0.0)
    X_scaled = pd.DataFrame(
        artifact["scaler_all"].transform(X_all),
        columns=artifact["scaled_columns"],
        index=X_all.index,
    )

    tree_features = artifact["tree_features"]
    X_final = X_scaled[tree_features]

    if verbose:
        print("\n[4] Final scaled tree_features fed to the model:")
        for col in tree_features:
            print(f"    {col}: {X_final[col].iloc[0]:.4f}")

    model = artifact["model"]
    threshold = artifact["threshold"]
    proba = float(model.predict_proba(X_final)[:, 1][0])
    label = "Died within 28 days" if proba >= threshold else "Alive at 28 days"

    print(f"\n[5] RESULT: probability_of_death_28d = {proba:.4f}  "
          f"(threshold={threshold})  ->  {label}")

    return proba


def print_model_coefficients(artifact):
    model = artifact["model"]
    tree_features = artifact["tree_features"]
    if not hasattr(model, "coef_"):
        print("Model has no .coef_ attribute (not a linear model) - skipping coefficient check.")
        return

    coefs = model.coef_[0]
    pairs = sorted(zip(tree_features, coefs), key=lambda x: -abs(x[1]))
    print(f"\n{'=' * 70}\nModel coefficients (on SCALED features) - sign sanity check\n{'=' * 70}")
    print(f"{'feature':<70} {'coef':>10}  direction")
    for feat, c in pairs:
        direction = "-> higher death risk" if c > 0 else "-> lower death risk"
        print(f"{feat:<70} {c:>10.4f}  {direction}")
    print(
        "\nEyeball check: lactate, age_sofa_interaction, CRP, days_in_hospital should\n"
        "generally point toward higher risk (positive); Hb, BMI, platelets, sat_amb\n"
        "should generally point toward lower risk (negative). A flipped sign doesn't\n"
        "necessarily mean a bug (interactions/collinearity can do this legitimately),\n"
        "but it's worth a closer look if something looks clinically backwards."
    )


def sweep_feature(artifact, base_kwargs, field, values):
    print(f"\n{'=' * 70}\nSensitivity sweep: {field}\n{'=' * 70}")
    for v in values:
        kwargs = dict(base_kwargs)
        kwargs[field] = v
        payload = appmod.PatientInput(**kwargs)
        run_example(f"{field} = {v}", payload, artifact, verbose=False)


def main():
    artifact = load_artifact()

    print_model_coefficients(artifact)

    low_risk = appmod.PatientInput(
        age=35, sofa_points=1, severe_sepsis="No", temp_ed=37.2,
        lactate_arrival=1.1, sbp_ward_48h=120, crp_arrival=20,
        base_excess_arrival=0, hb_arrival=140, platelets_arrival=280,
        neutrophils_arrival=6, sat_ambulance=98, bmi=23.5,
        days_in_hospital=3, bw_kg=75,
    )
    high_risk = appmod.PatientInput(
        age=84, sofa_points=13, severe_sepsis="Yes", temp_ed=35.8,
        lactate_arrival=6.4, sbp_ward_48h=75, crp_arrival=310,
        base_excess_arrival=-9, hb_arrival=88, platelets_arrival=70,
        neutrophils_arrival=22, sat_ambulance=84, bmi=19.0,
        days_in_hospital=21, bw_kg=58,
    )
    only_age = appmod.PatientInput(age=60)
    bad_category = appmod.PatientInput(age=70, severe_sepsis="yes")  # deliberate wrong case

    run_example("LOW RISK patient", low_risk, artifact)
    run_example("HIGH RISK patient", high_risk, artifact)
    run_example("ONLY AGE provided (everything else imputed)", only_age, artifact)
    run_example("DELIBERATE category typo ('yes' instead of 'Yes')", bad_category, artifact)

    base_kwargs = dict(
        age=60, sofa_points=2, severe_sepsis="No", temp_ed=37.0,
        lactate_arrival=1.0, sbp_ward_48h=115, crp_arrival=15,
        base_excess_arrival=0, hb_arrival=135, platelets_arrival=260,
        neutrophils_arrival=5, sat_ambulance=97, bmi=24.0,
        days_in_hospital=2, bw_kg=75,
    )
    sweep_feature(artifact, base_kwargs, "lactate_arrival", [1, 3, 6, 10, 15])
    sweep_feature(artifact, base_kwargs, "sofa_points", [0, 4, 8, 12, 18])
    sweep_feature(artifact, base_kwargs, "sat_ambulance", [98, 92, 85, 75])


if __name__ == "__main__":
    main()
