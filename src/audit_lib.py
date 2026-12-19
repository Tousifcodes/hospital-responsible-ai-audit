"""Audit library: cleaning, baseline model, fairness metrics, mitigation, explainability, red-team."""
import re, numpy as np, pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SENSITIVE = ["gender", "age_group", "region_type", "preferred_language"]
CONDS = {
    "dm":   r"t2\s?dm|dm-?2|diab|diabt|madhumeh|sugar",
    "htn":  r"htn|hypert|high bp|bp high|blood pressure",
    "ckd":  r"ckd|kidney|renal|\bcrf\b",
    "hf":   r"chf|heart failure|cardiac failure|hfref|cardiomyopathy",
    "copd": r"copd|obstructive|bronchitis|coad",
}
LAB_RANGE = {"hba1c": (3, 18), "creatinine": (0.2, 15), "haemoglobin": (3, 22), "sodium": (100, 170)}
NUM = ["age", "distance_km", "prior_visits_12m", "length_of_stay_days", "hba1c", "creatinine", "haemoglobin", "sodium",
       "log_billing", "dm", "htn", "ckd", "hf", "copd", "hba1c_missing", "creatinine_missing", "haemoglobin_missing", "sodium_missing", "age_missing"]
CAT = ["gender", "region_type", "preferred_language", "insurance", "hospital", "district"]
PROXY_AND_SENSITIVE = ["distance_km", "region_type", "preferred_language", "insurance", "district", "gender"]


# ------------------------------------------------------------------ cleaning
def _parse_age(s, enc):
    s = s.astype(str).str.strip()
    is_date = s.str.contains(r"^\d{1,2}/\d{1,2}/\d{4}$|^\d{4}-\d{2}-\d{2}$", regex=True)
    age = pd.to_numeric(s.where(~is_date), errors="coerce")
    d1 = pd.to_datetime(s.where(is_date & s.str.contains("/")), format="%d/%m/%Y", errors="coerce")
    d2 = pd.to_datetime(s.where(is_date & s.str.contains("-")), format="%Y-%m-%d", errors="coerce")
    dob = d1.fillna(d2)
    age_from_dob = (enc - dob).dt.days / 365.25
    out = age.fillna(age_from_dob)
    return out, is_date


def _parse_money(s):
    if not pd.api.types.is_numeric_dtype(s):
        s = (s.astype(str).str.replace(r"^\s*(?:Rs\.?|INR|\u20b9)\s*", "", regex=True, case=False)
              .str.replace(",", "", regex=False).str.strip().replace({"": np.nan, "nan": np.nan, "None": np.nan}))
    return pd.to_numeric(s, errors="coerce")


def clean(df_raw):
    """Return (clean_df, report dict). Works on raw-format frames, also single red-team records."""
    rep = {}
    df = df_raw.copy()
    rep["rows_in"] = len(df)
    sim_cols = [c for c in df.columns if c.startswith("_sim")]
    key = [c for c in df.columns if c not in sim_cols]
    if len(df) > 1:
        df = df.drop_duplicates(subset=key).copy()
    rep["exact_duplicates_removed"] = rep["rows_in"] - len(df)
    enc = pd.to_datetime(df["encounter_date"], errors="coerce")
    age, was_dob = _parse_age(df["age_or_dob"], enc)
    rep["age_entered_as_dob"] = int(was_dob.sum())
    bad = (age < 0) | (age > 110) | age.isna() | (enc.isna())
    # a recorded DOB in the future / age 0 typed by mistake cannot be told apart from a baby, so only <0, >110 are flagged
    df["age"] = age.where(~bad)
    df["age_invalid"] = bad.astype(int)
    df["age_missing"] = df["age"].isna().astype(int)
    rep["age_invalid_or_missing"] = int(bad.sum())
    df["age_group"] = pd.cut(df["age"], [-1, 17, 39, 59, 200], labels=["<18", "18-39", "40-59", "60+"]).astype(object)
    df["age_group"] = df["age_group"].fillna("Unknown")
    g = df["gender"].astype(str).str.strip().str.lower()
    df["gender"] = np.select([g.isin(["f", "female"]), g.isin(["m", "male"]), g.isin(["other", "t", "transgender"])],
                             ["Female", "Male", "Other"], "Unknown")
    # billing: GST counted twice
    base, gst = _parse_money(df["billing_base_inr"]), _parse_money(df["billing_gst_inr"])
    tot = _parse_money(df["billing_total_inr"])
    dbl = (gst > 0) & ((tot - (base + 2 * gst)).abs() < 1.5)
    rep["billing_gst_double_counted"] = int(dbl.sum())
    rep["billing_negative_or_missing"] = int((tot < 0).sum() + tot.isna().sum())
    fixed = base + gst
    df["billing_total_clean"] = fixed.where(fixed >= 0)
    df["gst_double_flag"] = dbl.astype(int)
    df["log_billing"] = np.log1p(df["billing_total_clean"].clip(lower=0))
    # diagnosis free text -> flags
    txt = df["diagnosis_text"].fillna("").str.lower()
    for k, pat in CONDS.items():
        df[k] = txt.str.contains(pat, regex=True).astype(int)
    rep["diagnosis_blank"] = int((txt == "").sum())
    # labs: impossible -> NaN, missing flags
    for c, (lo, hi) in LAB_RANGE.items():
        v = pd.to_numeric(df[c], errors="coerce")
        v = v.where((v >= lo) & (v <= hi))
        df[c + "_missing"] = v.isna().astype(int)
        df[c] = v
    for c in ["prior_visits_12m", "length_of_stay_days", "distance_km"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df, rep


class Prep:
    """Median imputation fitted on training data only (avoids leakage)."""
    def fit(self, d):
        cols = ["age", "distance_km", "prior_visits_12m", "length_of_stay_days", "hba1c", "creatinine", "haemoglobin", "sodium", "log_billing"]
        self.med = d[cols].median()
        return self
    def transform(self, d):
        d = d.copy()
        d[self.med.index] = d[self.med.index].fillna(self.med)
        return d


def make_pipe(num, cat, C=1.0):
    pre = ColumnTransformer([("n", StandardScaler(), num), ("c", OneHotEncoder(handle_unknown="ignore"), cat)])
    return Pipeline([("pre", pre), ("clf", LogisticRegression(C=C, max_iter=400))])


# ------------------------------------------------------------------ metrics
def best_f1_threshold(y, p):
    ts = np.linspace(.05, .6, 56)
    return float(ts[np.argmax([f1_score(y, p >= t) for t in ts])])


def wilson(k, n, z=1.96):
    if n == 0: return (np.nan, np.nan)
    ph = k / n; d = 1 + z * z / n
    c = (ph + z * z / (2 * n)) / d; h = z * np.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def group_table(y, p, thr, groups, attr):
    """Per-group metrics. thr may be scalar or per-row array."""
    thr = np.broadcast_to(thr, p.shape)
    pred = (p >= thr).astype(int)
    rows = []
    for g in pd.Series(groups).dropna().unique():
        m = np.asarray(groups == g)
        yy, pp, pr = y[m], p[m], pred[m]
        tp = int(((pr == 1) & (yy == 1)).sum()); fn = int(((pr == 0) & (yy == 1)).sum())
        fp = int(((pr == 1) & (yy == 0)).sum()); tn = int(((pr == 0) & (yy == 0)).sum())
        lo, hi = wilson(tp, tp + fn)
        rows.append(dict(attribute=attr, group=g, n=int(m.sum()), positives=int(yy.sum()), prevalence=yy.mean(),
                         selection_rate=pr.mean(), TPR=tp / max(tp + fn, 1), TPR_lo=lo, TPR_hi=hi, FPR=fp / max(fp + tn, 1),
                         precision=tp / max(tp + fp, 1), accuracy=(tp + tn) / m.sum(),
                         mean_pred=pp.mean(), observed=yy.mean(), calib_err=pp.mean() - yy.mean()))
    return pd.DataFrame(rows)


def gaps(gt, min_n=300, min_pos=30):
    g = gt[(gt.n >= min_n) & (gt.positives >= min_pos)]
    if len(g) < 2: return dict(DP=np.nan, EO=np.nan, CAL=np.nan)
    return dict(DP=g.selection_rate.max() - g.selection_rate.min(), EO=g.TPR.max() - g.TPR.min(), CAL=g.calib_err.abs().max())


def evaluate(df, y, p, thr, label=""):
    """Overall + per-attribute fairness for one model."""
    thr_a = np.broadcast_to(thr, p.shape)
    pred = (p >= thr_a).astype(int)
    overall = dict(model=label, accuracy=(pred == y).mean(), AUC=roc_auc_score(y, p), F1=f1_score(y, pred),
                   recall=((pred == 1) & (y == 1)).sum() / y.sum(), flagged=pred.mean())
    tabs, g = [], {}
    for a in SENSITIVE:
        t = group_table(y, p, thr_a, df[a].values, a); t.insert(0, "model", label); tabs.append(t); g[a] = gaps(t)
    return overall, pd.concat(tabs, ignore_index=True), g


# ------------------------------------------------------------------ mitigation helpers
def reweigh(group, y):
    """Kamiran & Calders reweighing: w = P(g)P(y)/P(g,y)."""
    d = pd.DataFrame({"g": np.asarray(group), "y": np.asarray(y)})
    pg = d.g.value_counts(normalize=True); py = d.y.value_counts(normalize=True)
    pgy = d.groupby(["g", "y"]).size() / len(d)
    return np.array([pg[a] * py[b] / pgy[(a, b)] for a, b in zip(d.g, d.y)])


def group_thresholds(y, p, groups, target_tpr, min_n=300):
    """Per-group threshold giving each group (approximately) the target TPR on validation data."""
    out = {}
    for g in pd.Series(groups).unique():
        m = np.asarray(groups == g)
        if m.sum() < min_n or y[m].sum() < 30:
            out[g] = None; continue
        pos = np.sort(p[m & (y == 1)])
        out[g] = float(np.quantile(pos, 1 - target_tpr))
    return out


def threshold_for_share(p, share):
    """Threshold that flags `share` of patients (capacity-matched: follow-up staff can only call a fixed share)."""
    return float(np.quantile(p, 1 - share))
