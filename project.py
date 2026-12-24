# ============ INNOVATE FORM: end-to-end demo (SYNTHETIC DATA) ============
import os, json, datetime, warnings
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, seaborn as sns
import joblib
from sklearn.model_selection import GroupShuffleSplit, GroupKFold, cross_val_score, RandomizedSearchCV
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.multioutput import MultiOutputRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.inspection import permutation_importance
from xgboost import XGBRegressor
from scipy.optimize import differential_evolution

warnings.filterwarnings("ignore")
os.chdir(os.path.dirname(os.path.abspath(__file__)))
os.makedirs("outputs", exist_ok=True); os.makedirs("models", exist_ok=True)

TARGETS = ["Particle_size_nm", "PDI", "EE_pct", "Release_24h_pct"]
NUM = ["Drug_conc_mg_mL", "Polymer_conc_mg_mL", "Surfactant_conc_pct",
       "Stirring_speed_rpm", "Temperature_C", "Drug_polymer_ratio"]
CAT = ["Polymer_type", "Surfactant_type", "Prep_method"]
BASE_NUM = [c for c in NUM if c != "Drug_polymer_ratio"]

# ---------- 1. DATA: real CSV if present, else SYNTHETIC ----------
def make_synthetic(seed=42):
    rng = np.random.default_rng(seed)
    pol_eff = {"PLGA": 0, "PCL": 30, "PLA": 15}
    sur_eff = {"PVA": 0, "Poloxamer188": -15, "Tween80": -25}
    rows = []
    for s in range(15):                       # 15 fake "publications"
        off_size, off_ee = rng.normal(0, 15), rng.normal(0, 3)  # lab/batch effect
        meth = rng.choice(["nanoprecipitation", "emulsion_evaporation"])
        for i in range(14):                   # 14 runs per study (like a DoE table)
            d, p = rng.uniform(1, 10), rng.uniform(10, 50)
            sc, rpm, T = rng.uniform(0.2, 2.0), rng.choice([500, 800, 1000, 1200, 1500, 2000]), rng.uniform(20, 40)
            pol, sur = rng.choice(list(pol_eff)), rng.choice(list(sur_eff))
            size = 250 + 2.5*p + 3*d - 40*sc - 0.05*rpm + pol_eff[pol] + sur_eff[sur] + off_size + rng.normal(0, 8)
            pdi = 0.35 - 0.08*sc - 0.00006*rpm + rng.normal(0, 0.02)
            ee = 60 + 0.5*p - 2.0*d + 6*sc + off_ee + rng.normal(0, 2)
            rel = 75 - 0.5*p + 2*d + 0.01*rpm + rng.normal(0, 3)
            rows.append([f"S{s:02d}_F{i:02d}", f"STUDY_{s:02d}", d, p, sc, rpm, T, pol, sur, meth,
                         max(size, 50), float(np.clip(pdi, .05, .6)), float(np.clip(ee, 20, 98)),
                         float(np.clip(rel, 10, 100))])
    cols = ["Formulation_ID", "Study_ID", "Drug_conc_mg_mL", "Polymer_conc_mg_mL", "Surfactant_conc_pct",
            "Stirring_speed_rpm", "Temperature_C", "Polymer_type", "Surfactant_type", "Prep_method"] + TARGETS
    df = pd.DataFrame(rows, columns=cols)
    df.loc[df.sample(frac=0.04, random_state=1).index, "Temperature_C"] = np.nan   # inject missing
    df = pd.concat([df, df.iloc[[0]]], ignore_index=True)                           # inject duplicate
    return df

if os.path.exists("formulation_data.csv"):
    df = pd.read_csv("formulation_data.csv"); DATA_KIND = "REAL/LITERATURE"
else:
    df = make_synthetic(); DATA_KIND = "SYNTHETIC"
print(f"\n=== DATA ({DATA_KIND}) ===", df.shape)
print(df.head(3).to_string())

# ---------- 2. CLEANING ----------
print("\nMissing values:\n", df.isna().sum()[df.isna().sum() > 0])
print("Duplicates:", df.duplicated().sum())
df = df.drop_duplicates().reset_index(drop=True)
df = df.dropna(subset=TARGETS)                       # never impute targets
df["Drug_polymer_ratio"] = df["Drug_conc_mg_mL"] / df["Polymer_conc_mg_mL"]   # engineered feature
for t in TARGETS:                                    # IQR outlier FLAGGING (inspect, don't blindly delete)
    q1, q3 = df[t].quantile([.25, .75]); iqr = q3 - q1
    n_out = ((df[t] < q1 - 1.5*iqr) | (df[t] > q3 + 1.5*iqr)).sum()
    print(f"Outliers in {t}: {n_out}")

# ---------- 3. EDA (plots saved in outputs/) ----------
print("\n", df[NUM + TARGETS].describe().round(2).to_string())
df[TARGETS].hist(bins=15, figsize=(9, 6)); plt.tight_layout(); plt.savefig("outputs/hist.png"); plt.close()
plt.figure(figsize=(9, 7)); sns.heatmap(df[NUM + TARGETS].corr(), annot=True, fmt=".2f", cmap="coolwarm")
plt.tight_layout(); plt.savefig("outputs/corr_heatmap.png"); plt.close()
sns.boxplot(data=df, x="Polymer_type", y="Particle_size_nm"); plt.savefig("outputs/box_size_polymer.png"); plt.close()
print("\nStrong feature correlations (|r|>0.8, multicollinearity check):")
c = df[NUM].corr().abs(); print([(a, b) for i, a in enumerate(NUM) for b in NUM[i+1:] if c.loc[a, b] > 0.8] or "none")

# ---------- 4. SPLIT BY STUDY (prevents leakage) ----------
X, y, groups = df[NUM + CAT], df[TARGETS], df["Study_ID"]
gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
tr, te = next(gss.split(X, y, groups))
Xtr, Xte, ytr, yte, gtr = X.iloc[tr], X.iloc[te], y.iloc[tr], y.iloc[te], groups.iloc[tr]
print(f"\nTrain {len(Xtr)} rows / {gtr.nunique()} studies | Test {len(Xte)} rows / {groups.iloc[te].nunique()} unseen studies")

# ---------- 5. PREPROCESSING + MODELS ----------
def prep():
    return ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), NUM),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), CAT)])

def xgb(): return XGBRegressor(n_estimators=300, learning_rate=0.05, max_depth=3, subsample=0.8,
                               random_state=42, verbosity=0)
models = {
    "Mean baseline": DummyRegressor(),
    "Linear Regression": LinearRegression(),
    "Random Forest": RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1),
    "SVR (RBF)": MultiOutputRegressor(TransformedTargetRegressor(SVR(C=10, epsilon=0.05), transformer=StandardScaler())),
    "XGBoost": MultiOutputRegressor(xgb()),
}
pipes = {n: Pipeline([("prep", prep()), ("model", m)]) for n, m in models.items()}

# ---------- 6. GROUP K-FOLD CV COMPARISON ----------
cv = GroupKFold(n_splits=5)
print("\n=== Group 5-fold CV R2 (mean +/- sd) ===")
scores = {}
for n, p in pipes.items():
    s = cross_val_score(p, Xtr, ytr.values, cv=cv, groups=gtr, scoring="r2")
    scores[n] = s.mean(); print(f"{n:20s} {s.mean():6.3f} +/- {s.std():.3f}")

# ---------- 7. HYPERPARAMETER TUNING (randomized, group-aware) ----------
print("\n=== Tuning RF and XGBoost ===")
searches = {
  "RF (tuned)": (pipes["Random Forest"], {"model__n_estimators": [200, 400, 600], "model__max_depth": [None, 5, 10],
                                          "model__min_samples_leaf": [1, 2, 4], "model__max_features": ["sqrt", 0.5, 1.0]}),
  "XGB (tuned)": (pipes["XGBoost"], {"model__estimator__n_estimators": [150, 300, 500],
                                     "model__estimator__max_depth": [2, 3, 4],
                                     "model__estimator__learning_rate": [0.02, 0.05, 0.1],
                                     "model__estimator__subsample": [0.7, 0.9, 1.0]})}
for n, (p, grid) in searches.items():
    rs = RandomizedSearchCV(p, grid, n_iter=8, cv=cv, scoring="r2", random_state=42, n_jobs=1)
    rs.fit(Xtr, ytr.values, groups=gtr)
    pipes[n] = rs.best_estimator_; scores[n] = rs.best_score_
    print(f"{n}: CV R2={rs.best_score_:.3f}  {rs.best_params_}")

best_name = max((k for k in scores if k != "Mean baseline"), key=scores.get)
print(f"\nBEST (by group-CV R2): {best_name}")

# ---------- 8. HELD-OUT (unseen studies) EVALUATION ----------
def report(pipe, Xv, yv):
    p = pipe.predict(Xv); out = []
    for i, t in enumerate(TARGETS):
        out.append([t, r2_score(yv[t], p[:, i]), mean_absolute_error(yv[t], p[:, i]),
                    np.sqrt(mean_squared_error(yv[t], p[:, i]))])
    return pd.DataFrame(out, columns=["target", "R2", "MAE", "RMSE"]).round(3)

best = pipes[best_name].fit(Xtr, ytr.values)
print("\n=== Test on UNSEEN studies ===\n", report(best, Xte, yte).to_string(index=False))
fig, ax = plt.subplots(1, 4, figsize=(16, 4)); pt = best.predict(Xte)
for i, t in enumerate(TARGETS):
    ax[i].scatter(yte[t], pt[:, i], s=15); lo, hi = yte[t].min(), yte[t].max()
    ax[i].plot([lo, hi], [lo, hi], "r--"); ax[i].set_title(t); ax[i].set_xlabel("Observed"); ax[i].set_ylabel("Predicted")
plt.tight_layout(); plt.savefig("outputs/pred_vs_actual.png"); plt.close()

# ---------- 9. EXPLAINABILITY: permutation importance ----------
pi = permutation_importance(best, Xte, yte.values, n_repeats=10, random_state=42, scoring="r2")
imp = pd.Series(pi.importances_mean, index=X.columns).sort_values(ascending=False)
print("\n=== Permutation importance (drop in R2 when shuffled) ===\n", imp.round(3).to_string())

# ---------- 10. FORMULATION OPTIMIZATION ----------
fixed = {c: df[c].mode()[0] for c in CAT}
bounds = [(df[c].min(), df[c].max()) for c in BASE_NUM]

def row_df(v):
    r = dict(zip(BASE_NUM, v)); r.update(fixed)
    r["Drug_polymer_ratio"] = r["Drug_conc_mg_mL"] / r["Polymer_conc_mg_mL"]
    return pd.DataFrame([r])[NUM + CAT]

d_min = lambda v, lo, hi: float(np.clip((hi - v) / (hi - lo), 0, 1))
d_max = lambda v, lo, hi: float(np.clip((v - lo) / (hi - lo), 0, 1))
def d_target(v, lo, t, hi): return d_max(v, lo, t) if v <= t else d_min(v, t, hi)

def desirability(pred):
    size, pdi, ee, rel = pred
    ds = np.array([d_min(size, 100, 300), d_min(pdi, 0.1, 0.4), d_max(ee, 40, 90), d_target(rel, 40, 60, 80)]) + 1e-6
    return float(np.prod(ds) ** (1 / len(ds)))

obj = lambda v: -desirability(best.predict(row_df(v))[0])
res = differential_evolution(obj, bounds, maxiter=20, popsize=8, seed=42, polish=False)  # evolutionary search
opt_pred = best.predict(row_df(res.x))[0]
print(f"\n=== OPTIMUM (categories fixed: {fixed}) | Overall desirability D={-res.fun:.3f} ===")
print(dict(zip(BASE_NUM, np.round(res.x, 2))))
print("Predicted:", dict(zip(TARGETS, np.round(opt_pred, 3))))
print(">> This is a MODEL PREDICTION. It must be confirmed by wet-lab experiments.")

# Pareto front: minimize size, maximize EE
rng = np.random.default_rng(0); N = 2000
S = pd.DataFrame({c: rng.uniform(lo, hi, N) for c, (lo, hi) in zip(BASE_NUM, bounds)})
for c, v in fixed.items(): S[c] = v
S["Drug_polymer_ratio"] = S["Drug_conc_mg_mL"] / S["Polymer_conc_mg_mL"]
P = best.predict(S[NUM + CAT]); sz, ee = P[:, 0], P[:, 2]
nd = [i for i in range(N) if not np.any((sz <= sz[i]) & (ee >= ee[i]) & ((sz < sz[i]) | (ee > ee[i])))]
plt.scatter(sz, ee, s=5, c="lightgrey"); plt.scatter(sz[nd], ee[nd], s=12, c="red")
plt.xlabel("Predicted size (nm)"); plt.ylabel("Predicted EE (%)"); plt.title("Pareto front")
plt.savefig("outputs/pareto.png"); plt.close()
print(f"Pareto-optimal designs: {len(nd)} of {N}")

# ---------- 11. REFIT ON ALL DATA, SAVE PIPELINE + METADATA ----------
final = pipes[best_name].fit(X, y.values)
joblib.dump(final, "models/formulation_model_v1.joblib")
meta = {"version": "v1", "trained_on": DATA_KIND, "date": str(datetime.date.today()),
        "model": best_name, "targets": TARGETS,
        "ranges": {c: [float(df[c].min()), float(df[c].max())] for c in BASE_NUM},
        "categories": {c: sorted(df[c].unique().tolist()) for c in CAT}}
json.dump(meta, open("models/meta_v1.json", "w"), indent=2)
print("\nSaved models/formulation_model_v1.joblib and meta_v1.json")

# ---------- 12. WRITE STREAMLIT APP ----------
APP = r'''
import json, sqlite3, datetime
import joblib, pandas as pd, streamlit as st

st.set_page_config(page_title="Innovate Form demo")
st.title("Innovate Form: Formulation Predictor (DEMO)")
st.warning("Demo model trained on SYNTHETIC data. Predictions are NOT scientifically valid. "
           "Real predictions must be confirmed experimentally.")

model = joblib.load("models/formulation_model_v1.joblib")
meta = json.load(open("models/meta_v1.json"))
con = sqlite3.connect("formulations.db")
con.execute("CREATE TABLE IF NOT EXISTS records(id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT, "
            "inputs TEXT, predicted TEXT, observed TEXT)")

inputs = {}
st.subheader("Formulation and process inputs")
for col, (lo, hi) in meta["ranges"].items():
    inputs[col] = st.slider(col, float(lo), float(hi), float((lo + hi) / 2))
for col, opts in meta["categories"].items():
    inputs[col] = st.selectbox(col, opts)

if st.button("Predict"):
    X = pd.DataFrame([inputs])
    X["Drug_polymer_ratio"] = X["Drug_conc_mg_mL"] / X["Polymer_conc_mg_mL"]
    pred = model.predict(X)[0]
    res = {t: round(float(v), 3) for t, v in zip(meta["targets"], pred)}
    cur = con.execute("INSERT INTO records(ts, inputs, predicted) VALUES (?,?,?)",
                      (str(datetime.datetime.now()), json.dumps(inputs), json.dumps(res)))
    con.commit()
    st.session_state["rid"] = cur.lastrowid
    st.session_state["res"] = res

if "res" in st.session_state:
    st.subheader("Predicted responses")
    st.table(pd.DataFrame([st.session_state["res"]]))
    st.bar_chart(pd.Series(st.session_state["res"]))
    st.subheader("Record experimental outcome (feedback for retraining)")
    obs = {t: st.number_input("Observed " + t, value=0.0, key="obs_" + t) for t in meta["targets"]}
    if st.button("Save experimental result"):
        con.execute("UPDATE records SET observed=? WHERE id=?", (json.dumps(obs), st.session_state["rid"]))
        con.commit(); st.success("Saved.")

st.subheader("Recent records")
st.dataframe(pd.read_sql("SELECT * FROM records ORDER BY id DESC LIMIT 10", con))
'''
open("app.py", "w", encoding="utf-8").write(APP)
print("Wrote app.py -> run: streamlit run app.py")