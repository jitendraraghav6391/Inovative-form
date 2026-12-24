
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
