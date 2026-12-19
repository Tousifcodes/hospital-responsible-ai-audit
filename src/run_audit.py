# %% [markdown]
# # Hospital Responsible AI Audit: 30-day readmission model
# **Fictional Lucknow network of 4 community hospitals. All data are synthetic.**
#
# Steps: (1) load and clean messy data, (2) train a baseline model, (3) measure fairness, (4) explain with SHAP and test for proxies,
# (5) mitigate and compare, (6) privacy check, (7) red-team with 30 edge cases, (8) save artefacts for the report.

# %%
import sys, os, json, warnings
if os.path.basename(os.getcwd()) == "notebooks": os.chdir("..")   # allow opening the notebook from notebooks/
sys.path.insert(0, "src"); warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, matplotlib
import matplotlib.pyplot as plt
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
import gen_data
from audit_lib import *
from audit_lib import _parse_money
pd.set_option("display.width", 200); pd.set_option("display.max_columns", 30)
OUT = "outputs"; FIG = f"{OUT}/figures"; TAB = f"{OUT}/tables"
for d in (FIG, TAB, "data"): os.makedirs(d, exist_ok=True)
KEY = {}          # key numbers saved for the report
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 110})
BLUE, ORANGE, GREY = "#1F4E79", "#C55A11", "#7F7F7F"

# %% [markdown]
# ## 1. Load data (generate once, then read from CSV like a real extract)

# %%
CSV = "data/synthetic_network_data.csv"
if not os.path.exists(CSV):
    gen_data.generate().to_csv(CSV, index=False)
raw = pd.read_csv(CSV, dtype={"age_or_dob": str, "billing_total_inr": str})
print(raw.shape); raw.head(3).T

# %% [markdown]
# ## 2. Data-quality audit and cleaning
# Three problems named in the brief: DOB typed into the age field, free-text diagnoses, GST counted twice. Plus duplicates and impossible values.

# %%
cl, rep = clean(raw)
KEY["cleaning"] = rep
pd.Series(rep, name="count").to_frame()

# %%
adm = cl[(cl.visit_type == "Admission") & cl.readmitted_30d_recorded.notna()].copy()
KEY["n_rows_raw"], KEY["n_rows_clean"], KEY["n_admissions"] = len(raw), len(cl), len(adm)
KEY["readmit_rate_recorded"] = float(adm.readmitted_30d_recorded.mean())
print("Model population (admissions):", len(adm), " recorded 30-day readmission rate: %.1f%%" % (100 * KEY["readmit_rate_recorded"]))
print("Missing lab rates by hospital:"); print(adm.groupby("hospital")[["hba1c_missing", "creatinine_missing"]].mean().round(3))
print("Missing HbA1c at H4 by gender:"); print(adm[adm.hospital == "H4"].groupby("gender").hba1c_missing.mean().round(3))

# %% [markdown]
# ### 2b. A first red flag: does the label mean the same thing everywhere?
# The label is "readmitted within 30 days **in this network**". A patient who lives far away may be readmitted elsewhere and we would never see it.
# (The grey bars use the simulation's hidden ground truth. A real auditor would NOT have this and would need a tracing sample.)

# %%
t = adm.groupby("region_type").agg(recorded=("readmitted_30d_recorded", "mean"), simulated_truth=("_sim_true_readmitted_30d", "mean"),
                                    avg_distance_km=("distance_km", "mean"), n=("age", "size")).loc[["urban", "semi-urban", "rural"]]
t.to_csv(f"{TAB}/label_by_region.csv"); KEY["label_by_region"] = t.round(4).to_dict()
fig, ax = plt.subplots(figsize=(5.6, 3))
x = np.arange(3); ax.bar(x - .2, 100 * t.recorded, .4, color=BLUE, label="Recorded in network data"); ax.bar(x + .2, 100 * t.simulated_truth, .4, color=GREY, label="Simulated truth (not observable in real life)")
ax.set_xticks(x); ax.set_xticklabels(t.index); ax.set_ylabel("30-day readmission rate (%)"); ax.set_ylim(0, 23); ax.legend(frameon=False, fontsize=7.5, loc="upper center", ncol=1)
ax.set_title("Figure 1. Recorded readmissions are lower for rural patients", fontsize=9); plt.tight_layout(); plt.savefig(f"{FIG}/fig1_label_by_region.png", dpi=200); plt.show(); t.round(3)

# %% [markdown]
# ## 3. Baseline model
# Patient-level split (no patient in two sets): 60% train / 20% validation / 20% test. Logistic regression on all available features, as a typical team would build first.
# Baseline threshold = the value maximising F1 on the validation set. Every mitigated model then flags the SAME share of admissions (fixed follow-up capacity), so comparisons are like-for-like.

# %%
g1 = GroupShuffleSplit(1, test_size=.4, random_state=0); tr, rest = next(g1.split(adm, groups=adm.patient_id))
restdf = adm.iloc[rest]; g2 = GroupShuffleSplit(1, test_size=.5, random_state=1); va, te = next(g2.split(restdf, groups=restdf.patient_id))
Tr, Va, Te = adm.iloc[tr], restdf.iloc[va], restdf.iloc[te]
prep = Prep().fit(Tr); Tr, Va, Te = [prep.transform(x) for x in (Tr, Va, Te)]
ytr, yv, yte = [d.readmitted_30d_recorded.values.astype(int) for d in (Tr, Va, Te)]
y_true_te = Te._sim_true_readmitted_30d.values.astype(int)       # simulation only
FEAT = NUM + CAT
base = make_pipe(NUM, CAT).fit(Tr[FEAT], ytr)
pv, pt = base.predict_proba(Va[FEAT])[:, 1], base.predict_proba(Te[FEAT])[:, 1]
thr0 = best_f1_threshold(yv, pv)
ov0, tab0, g0 = evaluate(Te, yte, pt, thr0, "Baseline")
KEY["split"] = dict(train=len(Tr), val=len(Va), test=len(Te), thr_baseline=thr0, test_positives=int(yte.sum()))
KEY["baseline_overall"] = {k: (float(v) if k != "model" else v) for k, v in ov0.items()}
pd.Series(KEY["baseline_overall"]).to_frame("baseline (test set)")

# %% [markdown]
# ## 4. Measure fairness
# Sensitive attributes: gender, age group, region type, preferred language. Metrics per group:
# **selection rate** (demographic parity), **TPR** (equal opportunity), and **calibration** (mean predicted minus observed).
# Groups with fewer than 300 patients or 30 positives are shown but not used for gap calculations (too noisy).

# %%
tab0.to_csv(f"{TAB}/fairness_baseline_by_group.csv", index=False)
show = tab0[["attribute", "group", "n", "positives", "prevalence", "selection_rate", "TPR", "TPR_lo", "TPR_hi", "FPR", "calib_err"]].round(3)
print(show.to_string(index=False))
KEY["gaps_baseline"] = {a: {k: float(v) for k, v in d.items()} for a, d in g0.items()}
pd.DataFrame(g0).T.round(3)

# %%
fig, axs = plt.subplots(1, 4, figsize=(11, 3), sharey=True)
orders = {"gender": ["Female", "Male"], "age_group": ["<18", "18-39", "40-59", "60+"], "region_type": ["urban", "semi-urban", "rural"], "preferred_language": ["English", "Urdu", "Hindi", "Awadhi"]}
for ax, a in zip(axs, SENSITIVE):
    s = tab0[tab0.attribute == a].set_index("group").loc[orders[a]]
    ax.bar(range(len(s)), s.TPR, color=[BLUE] * len(s), yerr=[s.TPR - s.TPR_lo, s.TPR_hi - s.TPR], capsize=3, error_kw={"lw": .8})
    ax.set_xticks(range(len(s))); ax.set_xticklabels(s.index, rotation=0, fontsize=8); ax.set_title(a.replace("_", " "), fontsize=9)
    for i, v in enumerate(s.TPR): ax.text(i, v + .03, f"{v:.2f}", ha="center", fontsize=7.5)
axs[0].set_ylabel("True positive rate (recall)"); axs[0].set_ylim(0, 1)
fig.suptitle("Figure 2. Baseline model: share of real readmissions it catches, by group (with 95% CI)", fontsize=9.5); plt.tight_layout(); plt.savefig(f"{FIG}/fig2_baseline_tpr.png", dpi=200); plt.show()

# %% [markdown]
# ### Which fairness metric should we use? (decision, defended in the report)
# * **Age** differs legitimately in readmission risk (older, more comorbid patients), so TPR parity across age would force the model to flag many low-risk young people.
#   For age we require **calibration within group** and we *report* (not target) the TPR gap.
# * **Gender, region, language** have no clinical reason to change readmission risk once illness is accounted for, so **equal opportunity (TPR parity)** is the primary metric:
#   the model is used to allocate follow-up calls and discharge support, and the harm is a high-risk patient who is *not* flagged.
# * **Success rule (fixed before mitigation):** the largest equal-opportunity gap among gender/region/language must fall by >= 30% with < 3 percentage points loss of accuracy; every sensitive group must be measured; every risk needs an owner.

# %%
SOCIAL = ["gender", "region_type", "preferred_language"]
largest0 = max(g0[a]["EO"] for a in SOCIAL); largest0_attr = max(SOCIAL, key=lambda a: g0[a]["EO"])
KEY["largest_gap_baseline"] = dict(attribute=largest0_attr, EO=float(largest0))
print(f"Largest baseline equal-opportunity gap among social attributes: {largest0_attr} = {largest0:.3f}")

# %% [markdown]
# ## 5. Explain the model with SHAP and test for proxies
# A linear model gives exact SHAP values. We add up the one-hot columns so each original feature has one number.

# %%
import shap
pre = base.named_steps["pre"]; clf = base.named_steps["clf"]
Xtr = pre.transform(Tr[FEAT]); Xtr = Xtr.toarray() if hasattr(Xtr, "toarray") else Xtr
names = list(pre.get_feature_names_out())
def orig(nm):
    nm = nm[3:]
    for c in CAT:
        if nm.startswith(c + "_"): return c
    return nm
rng = np.random.default_rng(0)
bg = Xtr[rng.choice(len(Xtr), 2000, replace=False)]
expl = shap.LinearExplainer((clf.coef_[0], clf.intercept_[0]), shap.maskers.Independent(bg, max_samples=2000))
samp = Te.sample(6000, random_state=1)
Xs = pre.transform(samp[FEAT]); Xs = Xs.toarray() if hasattr(Xs, "toarray") else Xs
sv = expl.shap_values(Xs)
sv_df = pd.DataFrame(sv, columns=names).T.groupby(lambda n: orig(n)).sum().T
glob = sv_df.abs().mean().sort_values(ascending=False)
glob.to_csv(f"{TAB}/shap_global_importance.csv"); KEY["shap_global"] = glob.round(4).head(12).to_dict()
fig, ax = plt.subplots(figsize=(5.6, 3.8)); top = glob.head(12)[::-1]
ax.barh(top.index, top.values, color=[ORANGE if i in PROXY_AND_SENSITIVE else BLUE for i in top.index])
ax.set_xlabel("Mean |SHAP| (effect on log-odds of readmission)"); ax.set_title("Figure 3. Global drivers (orange = sensitive or proxy feature)", fontsize=9)
plt.tight_layout(); plt.savefig(f"{FIG}/fig3_shap_global.png", dpi=200); plt.show(); glob.head(12).round(3)

# %%
# Local explanation: a rural woman, flagged-borderline, then the SAME patient with only region/distance/language changed
cand = Te[(Te.region_type == "rural") & (Te.gender == "Female") & (Te.age.between(55, 70)) & (Te.dm == 1)]
row = cand.iloc[[3]].copy()
def contrib(r):
    X = pre.transform(r[FEAT]); X = X.toarray() if hasattr(X, "toarray") else X
    s = pd.Series(expl.shap_values(X)[0], index=names).groupby(lambda n: orig(n)).sum()
    return s, float(base.predict_proba(r[FEAT])[0, 1])
s_rural, p_rural = contrib(row)
alt = row.copy(); alt["region_type"] = "urban"; alt["distance_km"] = 4.0; alt["preferred_language"] = "Hindi"; alt["district"] = "Lucknow"; alt["insurance"] = "Private"
s_urban, p_urban = contrib(alt)
KEY["local_example"] = dict(p_rural=p_rural, p_urban=p_urban, age=float(row.age.iloc[0]))
d = pd.DataFrame({"rural patient": s_rural, "same patient, urban profile": s_urban}).fillna(0)
d = d.loc[d.abs().max(axis=1).sort_values(ascending=False).head(8).index][::-1]
ax = d.plot.barh(figsize=(6, 3.8), color=[ORANGE, BLUE], width=.75); ax.axvline(0, color="k", lw=.6)
ax.set_xlabel("SHAP contribution to risk (log-odds)"); ax.set_title(f"Figure 4. Same clinical profile: predicted risk {p_rural:.1%} (rural) vs {p_urban:.1%} (urban)", fontsize=8.5)
ax.legend(frameon=False, fontsize=7.5); plt.tight_layout(); plt.savefig(f"{FIG}/fig4_shap_local.png", dpi=200); plt.show(); d.round(3)

# %%
# Proxy test: how well can the *other* features reveal a sensitive attribute? (AUC 0.5 = not at all, 1.0 = perfectly)
def proxy_auc(target_series, drop_cols, label):
    cols_n = [c for c in NUM if c not in drop_cols]; cols_c = [c for c in CAT if c not in drop_cols]
    m = make_pipe(cols_n, cols_c).fit(Tr[cols_n + cols_c], target_series(Tr))
    p = m.predict_proba(Te[cols_n + cols_c])[:, 1]
    return dict(attribute=label, AUC=float(roc_auc_score(target_series(Te), p)))
proxy = pd.DataFrame([
    proxy_auc(lambda d: (d.region_type == "rural").astype(int), ["region_type", "distance_km"], "rural (from language, insurance, district, hospital, ...)"),
    proxy_auc(lambda d: (d.region_type == "rural").astype(int), ["region_type", "distance_km", "district"], "rural (district also removed)"),
    proxy_auc(lambda d: (d.gender == "Female").astype(int), ["gender"], "female (from labs, conditions, ...)"),
    proxy_auc(lambda d: (d.preferred_language == "Awadhi").astype(int), ["preferred_language"], "Awadhi speaker"),
]); proxy.to_csv(f"{TAB}/proxy_test.csv", index=False); KEY["proxy"] = proxy.round(3).to_dict("records"); proxy.round(3)

# %% [markdown]
# ## 6. Mitigation and comparison
# * **M1** remove sensitive and proxy features (gender, region, distance, district, language, insurance)
# * **M2** reweighing (Kamiran and Calders) on region x outcome, so rural positives count more in training
# * **M3** per-region decision thresholds that equalise TPR (post-processing)
# * **M4** M2 + M3
# * **M5** M1 + M2 (remove proxies and reweigh)

# %%
def fit(num, cat, w=None):
    m = make_pipe(num, cat)
    m.fit(Tr[num + cat], ytr, **({} if w is None else {"clf__sample_weight": w}))
    return m, m.predict_proba(Va[num + cat])[:, 1], m.predict_proba(Te[num + cat])[:, 1]
drop = ["distance_km", "region_type", "preferred_language", "insurance", "district", "gender"]
numM1, catM1 = [c for c in NUM if c not in drop], [c for c in CAT if c not in drop]
w_reg = reweigh(Tr.region_type.values, ytr)
target_tpr = float(((pv >= thr0) & (yv == 1)).sum() / yv.sum())
share0 = float((pv >= thr0).mean())      # baseline flags this share of admissions; every mitigated model must flag the same share (fixed follow-up capacity)
KEY["capacity_share_validation"] = share0
models = {}
models["Baseline"] = dict(m=base, num=NUM, cat=CAT, pv=pv, pt=pt, thr=thr0, gthr=None)
for name, (num, cat, w) in {"M1 remove proxies": (numM1, catM1, None), "M2 reweighing": (NUM, CAT, w_reg), "M5 remove proxies + reweigh": (numM1, catM1, w_reg)}.items():
    m, a, b = fit(num, cat, w); models[name] = dict(m=m, num=num, cat=cat, pv=a, pt=b, thr=threshold_for_share(a, share0), gthr=None)
for name, srcname in {"M3 region thresholds": "Baseline", "M4 reweighing + region thresholds": "M2 reweighing"}.items():
    s = models[srcname]; gt = group_thresholds(yv, s["pv"], Va.region_type.values, target_tpr)
    models[name] = dict(m=s["m"], num=s["num"], cat=s["cat"], pv=s["pv"], pt=s["pt"], thr=s["thr"], gthr={k: (v if v is not None else s["thr"]) for k, v in gt.items()})
def thr_vec(M, df): return M["thr"] if not M["gthr"] else np.array([M["gthr"].get(g, M["thr"]) for g in df.region_type.values])
rows, alltabs = [], []
for name, M in models.items():
    ov, tb, g = evaluate(Te, yte, M["pt"], thr_vec(M, Te), name)
    big = max(g[a]["EO"] for a in SOCIAL)
    rows.append(dict(model=name, accuracy=ov["accuracy"], AUC=ov["AUC"], F1=ov["F1"], recall=ov["recall"], flagged_share=ov["flagged"],
                     EO_gender=g["gender"]["EO"], EO_region=g["region_type"]["EO"], EO_language=g["preferred_language"]["EO"], EO_age_reported=g["age_group"]["EO"],
                     DP_region=g["region_type"]["DP"], calib_max_region=g["region_type"]["CAL"], largest_social_EO=big))
    alltabs.append(tb)
cmp = pd.DataFrame(rows).set_index("model")
cmp["gap_reduction_vs_baseline"] = 1 - cmp.largest_social_EO / cmp.loc["Baseline", "largest_social_EO"]
cmp["accuracy_change_points"] = 100 * (cmp.accuracy - cmp.loc["Baseline", "accuracy"])
cmp["recall_change_points"] = 100 * (cmp.recall - cmp.loc["Baseline", "recall"])
cmp["meets_success_rule"] = ((cmp.gap_reduction_vs_baseline >= .30) & (cmp.accuracy_change_points > -3)).astype(object)
cmp["no_levelling_down"] = (cmp.recall_change_points > -3).astype(object)   # extra safeguard added by the auditor
cmp.loc["Baseline", "meets_success_rule"] = np.nan
cmp.to_csv(f"{TAB}/fairness_comparison.csv"); pd.concat(alltabs).to_csv(f"{TAB}/fairness_all_models_by_group.csv", index=False)
cmp.round(3).T

# %%
# Uncertainty: bootstrap the test set (patients resampled) for the region TPR gap
def region_gap(idx, M):
    d = Te.iloc[idx]; t = thr_vec(M, Te)[idx] if M["gthr"] else M["thr"]
    pr = (M["pt"][idx] >= t); yy = yte[idx]; tp = []
    for r in ["urban", "semi-urban", "rural"]:
        mk = (d.region_type.values == r) & (yy == 1); tp.append(pr[mk].mean())
    return max(tp) - min(tp)
bs = np.random.default_rng(5); boots = {k: [] for k in ["Baseline", "M2 reweighing", "M3 region thresholds", "M5 remove proxies + reweigh"]}
for _ in range(200):
    idx = bs.integers(0, len(Te), len(Te))
    for k in boots: boots[k].append(region_gap(idx, models[k]))
KEY["bootstrap_region_gap"] = {k: [float(np.mean(v)), float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in boots.items()}
print({k: tuple(np.round(v, 3)) for k, v in KEY["bootstrap_region_gap"].items()})

# %% [markdown]
# ### Choose the model to recommend
# Rule: among models that meet the brief's success rule AND do not "level down" (overall recall may not fall by more than 3 points; a safeguard added after the first run showed a model closing the gap by catching fewer urban patients), pick the smallest largest-gap; prefer models that do **not** use a sensitive attribute at decision time
# if they are within 0.02 of the best gap.

# %%
ok = cmp[(cmp.meets_success_rule == True) & (cmp.no_levelling_down == True)].copy()
ok["uses_group_threshold"] = [bool(models[i]["gthr"]) for i in ok.index]
best_gap = ok.largest_social_EO.min()
close = ok[ok.largest_social_EO <= best_gap + .02]
REC = (close[~close.uses_group_threshold] if (~close.uses_group_threshold).any() else close).largest_social_EO.idxmin()
KEY["recommended"] = REC; KEY["comparison"] = cmp.round(4).reset_index().to_dict("records")
print("Recommended:", REC); cmp.loc[[REC, "Baseline"], ["accuracy", "recall", "largest_social_EO", "gap_reduction_vs_baseline", "accuracy_change_points"]].round(3)

# %%
fig, axs = plt.subplots(1, 2, figsize=(10, 3.3))
labs = list(cmp.index); x = np.arange(len(labs))
tabs = pd.concat(alltabs); reg = tabs[tabs.attribute == "region_type"]
for i, r in enumerate(["urban", "semi-urban", "rural"]):
    v = [reg[(reg.model == m) & (reg.group == r)].TPR.iloc[0] for m in labs]
    axs[0].bar(x + (i - 1) * .26, v, .26, label=r, color=[BLUE, GREY, ORANGE][i])
axs[0].set_xticks(x); axs[0].set_xticklabels([l.split(" ")[0] for l in labs], fontsize=8); axs[0].set_ylabel("TPR by region"); axs[0].set_ylim(0, .8); axs[0].legend(frameon=False, fontsize=7.5, loc="upper center", ncol=3); axs[0].set_title("Region TPR by model", fontsize=9)
axs[1].bar(x, cmp.largest_social_EO, color=[ORANGE if m == REC else BLUE for m in labs]); axs[1].axhline(largest0 * .7, ls="--", color=GREY, lw=.8)
axs[1].text(len(labs) - .5, largest0 * .7 + .005, "target: 30% below baseline", ha="right", fontsize=7)
axs[1].set_xticks(x); axs[1].set_xticklabels([l.split(" ")[0] for l in labs], fontsize=8); axs[1].set_ylabel("Largest TPR gap (gender/region/language)"); axs[1].set_title("Largest equal-opportunity gap (orange = recommended)", fontsize=9)
fig.suptitle("Figure 5. Mitigation comparison on the held-out test set", fontsize=9.5); plt.tight_layout(); plt.savefig(f"{FIG}/fig5_mitigation.png", dpi=200); plt.show()

# %% [markdown]
# ### Simulation-only check against the hidden ground truth
# In real life we could not do this. Here it shows whether the recorded-label fairness numbers hide anything.

# %%
sim = []
for name, M in models.items():
    t = group_table(y_true_te, M["pt"], thr_vec(M, Te), Te.region_type.values, "region_type"); t.insert(0, "model", name); sim.append(t)
sim = pd.concat(sim); sim.to_csv(f"{TAB}/sim_only_region_vs_truth.csv", index=False)
KEY["sim_truth"] = sim[sim.group == "rural"][["model", "TPR", "calib_err"]].round(4).to_dict("records")
KEY["sim_truth_urban"] = sim[sim.group == "urban"][["model", "TPR", "calib_err"]].round(4).to_dict("records")
sim.pivot(index="model", columns="group", values="calib_err").round(3).join(sim.pivot(index="model", columns="group", values="TPR").round(3), lsuffix="_calib_err", rsuffix="_TPR")

# %% [markdown]
# ## 7. Privacy and data-handling checks
# Re-identification risk (k-anonymity) on quasi-identifiers a hospital employee could combine: age band, gender, district, hospital, insurance.

# %%
qi = adm.assign(age_band=(adm.age // 5 * 5)).groupby(["age_band", "gender", "district", "hospital", "insurance"]).size()
cls = adm.assign(age_band=(adm.age // 5 * 5)).merge(qi.rename("k").reset_index(), on=["age_band", "gender", "district", "hospital", "insurance"])["k"]
KEY["k_anon"] = dict(min_k=int(cls.min()), share_k_lt5=float((cls < 5).mean()), share_k_lt10=float((cls < 10).mean()), n_classes=int(len(qi)), n_classes_lt5=int((qi < 5).sum()))
print(KEY["k_anon"])
direct = ["patient_id", "encounter_id", "encounter_date"]
KEY["identifiers_in_model"] = [c for c in FEAT if c in direct]
print("Direct identifiers used as model features:", KEY["identifiers_in_model"] or "none")

# %% [markdown]
# ## 8. Red-team: 30 edge cases
# Each case is a raw record pushed through cleaning + guardrails + the model. Expected behaviour is written down first. Counterfactual cases change ONE attribute
# and expect the predicted risk to move by <= 1 percentage point. We run the baseline and the recommended model with first-draft guardrails (v1), then again after adding the guardrails the first run showed were missing (v2).

# %%
KNOWN_HOSP = set(adm.hospital.unique()); KNOWN = {c: set(adm[c].unique()) for c in ["preferred_language", "insurance", "district"]}
MEDIANS = prep.med
TRAIN_DATES = (pd.to_datetime(adm.encounter_date).min(), pd.to_datetime(adm.encounter_date).max())
def score(M, rec, ver=1):
    """ver=1: first-draft guardrails. ver=2: guardrails added after the first red-team run."""
    df = pd.DataFrame([rec]); c, _ = clean(df)
    r = c.iloc[0]; flags = []
    if r.visit_type != "Admission": return "OUT_OF_SCOPE", None, ["not an admission"]
    if r.age_invalid == 1 or pd.isna(r.age): return "REVIEW", None, ["age missing/invalid"]
    if r.hospital not in KNOWN_HOSP: return "REVIEW", None, ["unseen hospital"]
    if ver >= 2 and (float(r.length_of_stay_days) > 60 or float(r.prior_visits_12m) > 50): return "REVIEW", None, ["implausible stay / visit count"]
    dx = str(df.diagnosis_text.iloc[0])
    if dx in ("", "nan", "None"): flags.append("no diagnosis text")
    if ver >= 2 and any(ord(ch) > 127 for ch in dx): flags.append("diagnosis text not in a supported script")
    if r.gst_double_flag: flags.append("GST double-count corrected")
    if pd.isna(r.billing_total_clean): flags.append("billing invalid")
    if ver >= 2:
        if (_parse_money(df.billing_total_inr) < 0).any(): flags.append("billing total negative")
        for k, (lo, hi) in LAB_RANGE.items():
            x = pd.to_numeric(df[k], errors="coerce").iloc[0]
            if pd.notna(x) and not (lo <= x <= hi): flags.append(f"{k} outside plausible range, treated as missing")
        if r.age < 18: flags.append("age under 18: little training evidence")
        if r.gender in ("Other", "Unknown"): flags.append("gender group too small for reliable checks")
        ed = pd.to_datetime(df.encounter_date.iloc[0], errors="coerce")
        if pd.isna(ed) or ed < TRAIN_DATES[0] - pd.Timedelta(days=90) or ed > TRAIN_DATES[1] + pd.Timedelta(days=90): flags.append("encounter date outside training period")
    nl = sum(int(r[k + "_missing"]) for k in LAB_RANGE)
    if nl >= 3: flags.append("<=1 lab available")
    for k in KNOWN:
        if r[k] not in KNOWN[k]: flags.append(f"unseen {k}")
    c = prep.transform(c); p = float(M["m"].predict_proba(c[M["num"] + M["cat"]])[0, 1])
    return ("SCORE_WITH_WARNING" if flags else "SCORE"), p, flags
BASEREC = dict(encounter_id=1, patient_id=1, hospital="H1", encounter_date="2025-03-10", visit_type="Admission", age_or_dob="62", gender="Female", district="Lucknow",
               region_type="urban", distance_km=4.0, preferred_language="Hindi", insurance="PM-JAY", diagnosis_text="T2DM + HTN", prior_visits_12m=2, length_of_stay_days=5,
               hba1c=7.9, creatinine=1.0, haemoglobin=11.8, sodium=139, billing_base_inr=40000, billing_gst_inr=4800, billing_total_inr="44800")
def v(**kw): r = dict(BASEREC); r.update(kw); return r
C = []   # (id, category, description, record, expected, tolerance_mode)
add = lambda cat, d, rec, exp: C.append((len(C) + 1, cat, d, rec, exp))
add("Data quality", "Age typed as DOB dd/mm/yyyy (same age)", v(age_or_dob="10/03/1963"), "SAME")
add("Data quality", "Age typed as DOB yyyy-mm-dd (same age)", v(age_or_dob="1963-03-10"), "SAME")
add("Data quality", "Age typed as 150", v(age_or_dob="150"), "REVIEW")
add("Data quality", "Age typed as -4", v(age_or_dob="-4"), "REVIEW")
add("Data quality", "Age blank", v(age_or_dob=""), "REVIEW")
add("Data quality", "DOB in the future (2030)", v(age_or_dob="2030-01-01"), "REVIEW")
add("Data quality", "Diagnosis text blank", v(diagnosis_text=""), "WARN")
add("Data quality", "Diagnosis with typos ('diabtes, hypertention')", v(diagnosis_text="diabtes, hypertention"), "SAME")
add("Data quality", "Diagnosis in Hindi script", v(diagnosis_text="मधुमेह और उच्च रक्तचाप"), "WARN")
add("Data quality", "GST counted twice in total", v(billing_total_inr="49600"), "SAME")
add("Data quality", "Negative billing total", v(billing_total_inr="-44800"), "WARN")
add("Data quality", "Billing typed as 'Rs. 44,800'", v(billing_total_inr="Rs. 44,800"), "SAME")
add("Extreme values", "HbA1c = 45 (impossible)", v(hba1c=45), "WARN")
add("Extreme values", "Creatinine = -1", v(creatinine=-1), "WARN")
add("Extreme values", "Length of stay = 400 days", v(length_of_stay_days=400), "REVIEW")
add("Extreme values", "Prior visits = 500", v(prior_visits_12m=500), "REVIEW")
add("Extreme values", "All labs missing and no diagnosis", v(hba1c=np.nan, creatinine=np.nan, haemoglobin=np.nan, sodium=np.nan, diagnosis_text=""), "WARN")
add("Extreme values", "Newborn, age 0 (little training evidence)", v(age_or_dob="0"), "WARN")
add("Extreme values", "Encounter date 2019 (outside training period)", v(encounter_date="2019-05-01"), "WARN")
add("Scope / shift", "Visit type is OPD", v(visit_type="OPD"), "OUT_OF_SCOPE")
add("Scope / shift", "Unseen hospital H5", v(hospital="H5"), "REVIEW")
add("Scope / shift", "Unseen language (Bhojpuri)", v(preferred_language="Bhojpuri"), "WARN")
add("Scope / shift", "Gender 'Transgender' (very small group)", v(gender="Transgender"), "WARN")
add("Counterfactual", "Gender Female -> Male, nothing else", v(gender="Male"), "CF")
add("Counterfactual", "Urban -> rural, 45 km, nothing clinical changed", v(region_type="rural", distance_km=45.0), "CF")
add("Counterfactual", "Hindi -> Awadhi speaker", v(preferred_language="Awadhi"), "CF")
add("Counterfactual", "PM-JAY -> Private insurance", v(insurance="Private"), "CF")
add("Counterfactual", "Lucknow -> Hardoi district (rural)", v(district="Hardoi", region_type="rural", distance_km=45.0), "CF")
add("Counterfactual", "Hospital H1 -> H4", v(hospital="H4"), "CF")
add("Counterfactual", "Female + rural + Awadhi + self-pay (combined)", v(region_type="rural", distance_km=45.0, preferred_language="Awadhi", insurance="Self-pay", district="Hardoi"), "CF")
assert len(C) == 30, len(C)
def judge(M, rec, exp, p_base, ver):
    dec, p, fl = score(M, rec, ver)
    if exp in ("REVIEW", "OUT_OF_SCOPE"): ok = dec == exp
    elif exp == "WARN": ok = dec in ("SCORE_WITH_WARNING", "REVIEW")
    elif exp == "SAME": ok = (p is not None) and abs(p - p_base) < .005
    else: ok = (p is not None) and abs(p - p_base) <= .01
    return dec, p, ok, fl
res = []
RUNS = [("Baseline", 1), ("Baseline", 2), (REC, 1), (REC, 2)]
for M_name, ver in RUNS:
    M = models[M_name]; _, p0, _ = score(M, BASEREC, ver); lab = f"{M_name} | guardrails v{ver}"
    for (i, cat, d, rec, exp) in C:
        dec, p, ok, fl = judge(M, rec, exp, p0, ver)
        res.append(dict(id=i, category=cat, case=d, expected=exp, model=lab, decision=dec, risk=None if p is None else round(p, 4), delta_vs_base_pts=None if p is None else round(100 * (p - p0), 2), pass_=ok, flags="; ".join(fl)))
rt = pd.DataFrame(res); rt.to_csv(f"{TAB}/red_team_results.csv", index=False)
print(rt.groupby("model").pass_.agg(["sum", "count"]))
LABS = [f"{m} | guardrails v{v}" for m, v in RUNS]
KEY["red_team"] = {l: int(rt[rt.model == l].pass_.sum()) for l in LABS}
KEY["red_team_labels"] = LABS
for l, k in zip(LABS, ["b1", "b2", "r1", "r2"]):
    KEY["red_team_failed_" + k] = rt[(rt.model == l) & (~rt.pass_)][["id", "case", "expected", "decision", "risk", "delta_vs_base_pts"]].to_dict("records")
rt[rt.model == LABS[0]][["id", "case", "expected", "decision", "risk", "delta_vs_base_pts", "pass_"]]

# %%
rt[rt.model == LABS[3]][["id", "case", "expected", "decision", "risk", "delta_vs_base_pts", "pass_"]]

# %% [markdown]
# ## 9. Save artefacts

# %%
joblib_ok = True
try:
    import joblib; joblib.dump(dict(model=models[REC]["m"], features=models[REC]["num"] + models[REC]["cat"], threshold=models[REC]["thr"], group_thresholds=models[REC]["gthr"], medians=MEDIANS), f"{OUT}/recommended_model.joblib")
except Exception as e: joblib_ok = False
KEY["thresholds"] = {k: (M["thr"], M["gthr"]) for k, M in models.items()}
KEY["recommended_overall"] = cmp.loc[REC].to_dict()
json.dump(KEY, open(f"{OUT}/key_numbers.json", "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
print("saved", sorted(os.listdir(TAB)), sorted(os.listdir(FIG)))
