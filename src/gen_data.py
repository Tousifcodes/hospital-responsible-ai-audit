"""Synthetic data generator for the Hospital Responsible AI Audit (FICTIONAL data).

Creates ~500,000 rows for a fictional Lucknow network of 4 hospitals, with the data-quality
problems named in the project brief:
  * age entered as a date of birth in some rows
  * diagnosis written as free text instead of codes
  * billing amounts where GST was counted twice
plus a deliberately built-in *measurement bias*: readmissions of rural patients are
under-recorded (they often return to a different facility, so the network never sees it).
No real patient data is used anywhere.
"""
import numpy as np, pandas as pd

HOSPITALS = {"H1": "Gomti Teaching Hospital", "H2": "Aminabad Community Clinic",
             "H3": "Alambagh Community Clinic", "H4": "Malihabad Rural-link Clinic"}
GST_RATE = 0.12  # fictional flat rate used by the fictional billing system


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def generate(n_rows=500_000, seed=42):
    rng = np.random.default_rng(seed)
    n = int(n_rows / 1.012)  # leave room for ~1.2% exact duplicate rows added at the end
    hosp = rng.choice(list(HOSPITALS), n, p=[.35, .25, .20, .20])

    # --- region depends on hospital
    p_region = {"H1": [.80, .15, .05], "H2": [.60, .30, .10], "H3": [.55, .30, .15], "H4": [.15, .30, .55]}
    region = np.array([rng.choice(["urban", "semi-urban", "rural"], p=p_region[h]) for h in hosp[:0]])  # placeholder
    region = np.empty(n, dtype=object)
    for h in HOSPITALS:
        m = hosp == h
        region[m] = rng.choice(["urban", "semi-urban", "rural"], m.sum(), p=p_region[h])
    dist_scale = {"urban": 4, "semi-urban": 18, "rural": 45}
    distance_km = np.array([rng.gamma(2.0, dist_scale[r] / 2.0) for r in region]).round(1)
    district = np.empty(n, dtype=object)
    for r, opts, pr in [("urban", ["Lucknow"], [1.0]),
                        ("semi-urban", ["Lucknow", "Barabanki", "Unnao"], [.4, .3, .3]),
                        ("rural", ["Barabanki", "Unnao", "Sitapur", "Hardoi", "Raebareli"], [.2, .2, .2, .2, .2])]:
        m = region == r
        district[m] = rng.choice(opts, m.sum(), p=pr)

    gender_true = rng.choice(["Female", "Male", "Other"], n, p=[.505, .490, .005])
    age = np.clip(rng.gamma(4.2, 11.5, n), 0, 95).astype(int)
    lang = np.empty(n, dtype=object)
    for r, p in [("urban", [.55, .17, .22, .02, .04]), ("semi-urban", [.72, .10, .06, .08, .04]),
                 ("rural", [.70, .05, .01, .21, .03])]:
        m = region == r
        lang[m] = rng.choice(["Hindi", "Urdu", "English", "Awadhi", "Other"], m.sum(), p=p)
    ins = np.empty(n, dtype=object)
    for r, p in [("urban", [.22, .12, .36, .30]), ("semi-urban", [.38, .15, .14, .33]), ("rural", [.50, .12, .04, .34])]:
        m = region == r
        ins[m] = rng.choice(["PM-JAY", "State scheme", "Private", "Self-pay"], m.sum(), p=p)

    # --- conditions (latent truth)
    ag = (age - 40) / 20
    dm = rng.random(n) < sigmoid(-1.6 + 0.9 * ag)
    htn = rng.random(n) < sigmoid(-1.1 + 1.1 * ag)
    ckd = rng.random(n) < sigmoid(-3.0 + 0.8 * ag + 0.8 * dm + 0.5 * htn)
    hf = rng.random(n) < sigmoid(-3.4 + 0.9 * ag + 0.6 * htn)
    copd = rng.random(n) < sigmoid(-3.0 + 0.7 * ag)

    visit = rng.choice(["OPD", "Admission"], n, p=[.62, .38])
    prior = rng.poisson(np.where(visit == "Admission", 1.6, .8) + 0.4 * (dm + htn + ckd + hf + copd))
    los = np.where(visit == "Admission", np.clip(rng.gamma(2.0, 2.2, n) + 1.5 * (ckd + hf + copd), 1, 30).round(), np.nan)

    hba1c = np.clip(5.4 + 2.2 * dm + rng.normal(0, .7, n), 4, 14).round(1)
    creat = np.clip(.85 + 1.6 * ckd + rng.normal(0, .25, n), .3, 9).round(2)
    hb = np.clip(13.2 - 1.3 * (gender_true == "Female") - 1.0 * ckd + rng.normal(0, 1.2, n), 5, 18).round(1)
    sod = np.clip(139 - 3 * hf + rng.normal(0, 3, n), 115, 155).round(0)

    # --- TRUE readmission risk, then RECORDED label (measurement bias)
    z = (-3.15 + 0.35 * ag + 0.55 * dm + 0.35 * htn + 0.75 * ckd + 0.95 * hf + 0.55 * copd
         + 0.18 * prior + 0.07 * np.nan_to_num(los) + 0.25 * (hb < 10) + 0.2 * (sod < 133))
    true_readm = (rng.random(n) < sigmoid(z)).astype(int)
    observe_p = np.select([region == "rural", region == "semi-urban"], [.62, .86], .97)
    observe_p = observe_p * np.where(gender_true == "Female", .96, 1.0)  # women slightly less often traced
    observed = rng.random(n) < observe_p
    recorded = np.where(true_readm == 1, observed.astype(int), 0)
    readm_rec = np.where(visit == "Admission", recorded, np.nan)
    readm_true = np.where(visit == "Admission", true_readm, np.nan)

    # --- messy columns -----------------------------------------------------------------
    start = pd.Timestamp("2023-01-01")
    enc_date = start + pd.to_timedelta(rng.integers(0, 912, n), unit="D")
    # age_or_dob
    use_dob = rng.random(n) < np.where(hosp == "H3", .45, .12)
    dob = enc_date - pd.to_timedelta((age * 365.25 + rng.integers(0, 365, n)).astype(int), unit="D")
    fmt_a = rng.random(n) < .5
    dob_str = np.where(fmt_a, dob.strftime("%d/%m/%Y"), dob.strftime("%Y-%m-%d"))
    age_or_dob = np.where(use_dob, dob_str, age.astype(str)).astype(object)
    bad = rng.random(n) < .002  # impossible ages typed by mistake
    age_or_dob[bad] = rng.choice(["0", "150", "-4", "999"], bad.sum())

    # gender as typed
    g_map = {"Female": ["F", "Female", "female", "FEMALE", "f"], "Male": ["M", "Male", "male", "MALE", "m"], "Other": ["Other", "T", "Transgender"]}
    gender = np.array([rng.choice(g_map[g]) for g in gender_true], dtype=object)
    gender[rng.random(n) < .015] = None

    # free-text diagnosis
    phr = {"dm": ["T2DM", "type 2 diabetes", "DM-2", "diabetes mellitus", "sugar (diabetes)", "madhumeh", "t2 dm", "diabtes"],
           "htn": ["HTN", "hypertension", "high BP", "raised blood pressure", "hypertention", "BP high"],
           "ckd": ["CKD", "chronic kidney disease", "renal failure chronic", "kidney disease", "CRF"],
           "hf": ["CHF", "heart failure", "cardiac failure", "HFrEF", "dil cardiomyopathy w/ failure"],
           "copd": ["COPD", "chronic obstructive pulm dis", "chr. bronchitis/emphysema", "COAD"]}
    other = ["fever", "viral fever", "gastroenteritis", "fracture r. radius", "UTI", "pneumonia", "anaemia", "cellulitis", "back pain", "?"]
    flags = {"dm": dm, "htn": htn, "ckd": ckd, "hf": hf, "copd": copd}
    diag = []
    r1 = rng.random(n)
    for i in range(n):
        parts = [rng.choice(phr[k]) for k in flags if flags[k][i] and rng.random() < .93]
        if not parts or r1[i] < .35:
            parts.append(rng.choice(other))
        rng.shuffle(parts)
        t = rng.choice([", ", " + ", " w/ ", "; ", " & "]).join(parts)
        diag.append(t.upper() if r1[i] > .9 else t)
    diag = np.array(diag, dtype=object)
    diag[rng.random(n) < .03] = None

    # labs with missingness (worse at H4, worse for women at H4)
    miss_p = np.where(hosp == "H4", .35, .12) + np.where((hosp == "H4") & (gender_true == "Female"), .12, 0)
    for arr in (hba1c, creat, hb, sod):
        arr[rng.random(n) < miss_p] = np.nan
    hba1c, creat, hb, sod = [a.astype(float) for a in (hba1c, creat, hb, sod)]

    # billing with GST counted twice at H3's older billing system
    base = np.round(np.where(visit == "Admission", rng.gamma(3, 6000, n) * (1 + .12 * np.nan_to_num(los)), rng.gamma(2, 350, n)), 0)
    gst = np.round(base * GST_RATE, 0)
    total = base + gst
    dbl = (hosp == "H3") & (rng.random(n) < .30)
    total = np.where(dbl, base + 2 * gst, total)
    total_s = total.astype(object)
    s = rng.random(n) < .01
    total_s[s] = ["Rs. {:,.0f}".format(v) for v in total[s]]
    neg = rng.random(n) < .0008
    total_s[neg] = -np.abs(total[neg])

    df = pd.DataFrame({
        "encounter_id": np.arange(1, n + 1), "patient_id": rng.integers(1, int(n * .45), n),
        "hospital": hosp, "encounter_date": enc_date.strftime("%Y-%m-%d"), "visit_type": visit,
        "age_or_dob": age_or_dob, "gender": gender, "district": district, "region_type": region,
        "distance_km": distance_km, "preferred_language": lang, "insurance": ins,
        "diagnosis_text": diag, "prior_visits_12m": prior, "length_of_stay_days": los,
        "hba1c": hba1c, "creatinine": creat, "haemoglobin": hb, "sodium": sod,
        "billing_base_inr": base, "billing_gst_inr": gst, "billing_total_inr": total_s,
        "readmitted_30d_recorded": readm_rec,
        "_sim_true_readmitted_30d": readm_true,        # ground truth, exists ONLY because data is simulated
        "_sim_true_gender": gender_true,
    })
    dups = df.sample(n=n_rows - len(df), random_state=seed)
    df = pd.concat([df, dups], ignore_index=True).sample(frac=1, random_state=seed).reset_index(drop=True)
    return df


if __name__ == "__main__":
    import sys
    out = sys.argv[1] if len(sys.argv) > 1 else "synthetic_network_data.csv"
    d = generate()
    d.to_csv(out, index=False)
    print(d.shape, "->", out)
