"""Risk register for the readmission model audit (roles are fictional job titles in the fictional network)."""
import json, pandas as pd
from openpyxl import load_workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
K = json.load(open("outputs/key_numbers.json"))
R = [
 ("R1", "Fairness / data", "Readmissions of rural patients are under-recorded (patients return to other facilities), so the label means different things in different places. Recorded rural rate 10.8% vs simulated truth 17.5%.", "High", "High", "Run a phone-tracing sample of rural discharges each quarter to estimate the true rate; keep reweighing; report calibration against the tracing sample, not only recorded labels.", "Head of Quality and Patient Safety", "Open: tracing sample not yet started", "Q1 2027"),
 ("R2", "Fairness", "Proxy discrimination: language, district, insurance and distance reveal rural status (AUC 0.98). Baseline gave the same clinical profile 10.0% risk (rural) vs 19.9% (urban).", "High", "High", "Remove proxies from the model (done in M5); repeat proxy test and counterfactual tests as a release gate for every new model version.", "ML Lead", "Mitigated in M5; gate to be adopted", "Before pilot"),
 ("R3", "Fairness / clinical", "Very low detection in younger patients: only 7% of real readmissions caught at ages 18-39 and 2.5% under 18 (calibration is fine, so this is a base-rate effect, but young patients are effectively not served).", "High", "Medium", "Limit intended use to adults with a clinical review pathway for under-40s; investigate a separate paediatric/young-adult model; track recall by age monthly.", "Clinical Lead, Medicine", "Open: residual risk accepted for pilot only", "Before scale-up"),
 ("R4", "Fairness", "Groups with few patients (gender Other n=203, Unknown n=540) cannot be assessed reliably; the model may fail them unnoticed.", "Medium", "Medium", "Show warning on these records; pool review each quarter; improve gender capture at registration; do not claim fairness for these groups.", "Compliance Officer", "Open", "Q2 2027"),
 ("R5", "Data quality / equity", "Missing labs are far more common at the rural-link clinic (about 41% vs 12%) and most for women there (HbA1c missing 47.5% vs 34.9%).", "High", "Medium", "Fix lab-ordering workflow at H4; monitor missingness by hospital and gender; keep missing-indicators; do not impute silently.", "Clinic Manager, H4", "Open", "Q1 2027"),
 ("R6", "Data quality", "Dates of birth typed into the age field (18.4% of rows), diagnoses as free text, GST counted twice at H3 (about 30,000 rows), duplicate rows (5,929).", "High", "Medium", "Input validation at registration; coded diagnoses (ICD-10 pick-list); fix H3 billing logic; automated data-quality dashboard.", "Head of Health Information Management", "Partly mitigated (cleaning pipeline built)", "Q1 2027"),
 ("R7", "Privacy", "Re-identification: on five quasi-identifiers the smallest group has 1 person; 1.9% of rows sit in groups smaller than 5.", "Medium", "High", "Generalise age to 10-year bands and district to zones before any sharing; suppress cells under 10; pseudonymise patient ID with a keyed hash held by the DPO; no row-level export.", "Data Protection Officer", "Open", "Before data sharing"),
 ("R8", "Legal / privacy", "Compliance with the Digital Personal Data Protection Act 2023: notice and consent for this purpose, children's data (5.8% of admissions are under 18), retention, breach notification, grievance route.", "Medium", "High", "Legal review and data-protection impact assessment; parental-consent process for minors; retention schedule; breach playbook; patient grievance contact.", "Data Protection Officer and Legal Counsel", "Open", "Before pilot"),
 ("R9", "Safety", "Over-reliance (automation bias) or use outside the intended scope.", "Medium", "High", "Decision support only; mandatory clinician review before any action; training; log and review overrides.", "Medical Director", "Open", "Before pilot"),
 ("R10", "Technical", "Model drift or a new hospital/machine/population lowers performance.", "Medium", "High", "Monthly dashboard of accuracy and fairness by group; alarm limits (for example recall down by 5 points); unseen-hospital guardrail; scheduled retraining.", "ML Lead", "Guardrail built; dashboard open", "Pilot month 1"),
 ("R11", "Technical", "Impossible inputs produced extreme scores (stay of 400 days gave 100% risk) and silent scoring of bad data.", "High", "Medium", "Guardrails v2 (range checks, review routing, warnings) added and re-tested: red-team cases passed rose from 21/30 to 30/30.", "ML Engineer", "Mitigated and verified", "Done"),
 ("R12", "Ethics / legal", "Group-specific thresholds (M3/M4) use region at decision time, which may count as unequal treatment even if intended to equalise access.", "Low", "Medium", "Not adopted. Any future use needs ethics-committee approval and legal advice.", "Hospital Ethics Committee Chair", "Closed by design choice", "Done"),
 ("R13", "Fairness", "Levelling down: closing the region gap lowered urban recall (58.1% to 54.0%) while rural rose (37.9% to 52.7%).", "Medium", "Medium", "Keep follow-up capacity fixed and review per-group recall monthly; consider more capacity if urban recall matters.", "Clinical Lead, Medicine", "Accepted and monitored", "Ongoing"),
 ("R14", "Technical / equity", "Diagnoses written in Devanagari script are not read by the text parser, so chronic conditions can be missed.", "Medium", "Medium", "Warning added (v2); build a Hindi/Awadhi term list or move to coded diagnoses.", "Head of Health Information Management", "Warning in place; fix open", "Q2 2027"),
 ("R15", "Transparency", "Patients and staff may misread explanations or not know the tool exists.", "Medium", "Medium", "Plain-language notice in Hindi and English; staff training; model card published inside the hospital.", "Clinical Informatics Lead", "Open", "Before pilot"),
 ("R16", "Security", "Unauthorised access to training data, predictions or logs.", "Low", "High", "Encryption at rest and in transit, role-based access, audit logs, vendor contracts with security clauses, annual penetration test.", "IT Security Manager", "Open", "Before pilot"),
]
cols = ["ID", "Category", "Risk", "Likelihood", "Impact", "Control / action", "Owner (role)", "Status", "Target date"]
df = pd.DataFrame(R, columns=cols)
df.to_csv("outputs/tables/risk_register.csv", index=False)
json.dump(R, open("outputs/risk_register.json", "w"))
x = "outputs/Risk_Register.xlsx"; df.to_excel(x, index=False, sheet_name="Risk register")
wb = load_workbook(x); ws = wb.active
thin = Side(style="thin", color="BFBFBF")
for c in ws[1]:
    c.font = Font(bold=True, color="FFFFFF", name="Arial", size=10); c.fill = PatternFill("solid", fgColor="1F4E79"); c.alignment = Alignment(wrap_text=True, vertical="center")
for row in ws.iter_rows(min_row=2):
    for c in row:
        c.alignment = Alignment(wrap_text=True, vertical="top"); c.font = Font(name="Arial", size=9); c.border = Border(top=thin, bottom=thin, left=thin, right=thin)
    lv = {"High": "F8CBAD", "Medium": "FFE699", "Low": "C6E0B4"}
    for idx in (3, 4):
        row[idx].fill = PatternFill("solid", fgColor=lv[row[idx].value])
for col, w in zip("ABCDEFGHI", [6, 16, 60, 11, 9, 60, 28, 26, 14]): ws.column_dimensions[col].width = w
ws.freeze_panes = "A2"; wb.save(x); print(len(R), "risks; owners:", df["Owner (role)"].nunique())
