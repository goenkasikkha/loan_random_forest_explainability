"""
Score unscored applicants with the trained model and explain each one.
Usage:  python score_new_loans.py new_loans.csv
Needs loan_explainability_shap.py in the same folder and a trained model
(run `python loan_explainability_shap.py --row 0 --retrain` once first).
"""
import sys
import pandas as pd
import joblib

import loan_explainability_shap as m   # reuses your functions and paths

in_path = sys.argv[1] if len(sys.argv) > 1 else "new_loans.csv"
out_path = in_path.replace(".csv", "_scored.csv")

new_df = pd.read_csv(in_path)
missing = [c for c in m.NUMERIC_FEATURES if c not in new_df.columns]
if missing:
    sys.exit(f"Missing columns in {in_path}: {missing}")
if "name" not in new_df.columns:
    new_df["name"] = [f"Applicant {i}" for i in range(len(new_df))]
new_df[m.NUMERIC_FEATURES] = new_df[m.NUMERIC_FEATURES].astype(float)

pipe = joblib.load(m.PIPE_PATH)
explainer = m.load_explainer(pipe)

rows = []
for i in range(len(new_df)):
    rep = m.explain_applicant(pipe, explainer, new_df, i)
    sv = rep["shap_values"] or {}
    top = sorted(sv.items(), key=lambda kv: -abs(kv[1]))[:3]
    rows.append({
        "name": rep["name"],
        **rep["input"],
        "prediction": "APPROVED" if rep["prediction"] == 1 else "REJECTED",
        "probability": round(rep["probability"], 3),
        "top_shap_factors": "; ".join(f"{k} ({v:+.3f})" for k, v in top),
        "suggested_change": (rep["counterfactual"] or {}).get("suggested_changes"),
        "explanation": rep["natural_language"].replace("\n", " "),
    })

out = pd.DataFrame(rows)
out.to_csv(out_path, index=False)
print(out[["name", "prediction", "probability", "top_shap_factors"]].to_string(index=False))
print(f"\nSaved -> {out_path}")
