"""Item 1: is any Nov-Dec 2025 actual posted_rate available in the uploaded files?"""
import glob, os, re, pandas as pd
U = "/mnt/user-data/uploads/"; found = False
for f in sorted(glob.glob(U + "*.csv")):
    d = pd.read_csv(f); cols = list(d.columns); has = "posted_rate" in cols
    nd = 0
    if "date" in d: dt = pd.to_datetime(d["date"]); nd = int(((dt >= "2025-11-01") & (dt <= "2025-12-31")).sum())
    lab_nd = 0
    if has and "date" in d: lab_nd = int((((dt >= "2025-11-01") & (dt <= "2025-12-31")) & d.posted_rate.notna()).sum())
    print(f"{os.path.basename(f):38s} rows={len(d):6d} has_posted_rate={has!s:5s} Nov-Dec rows={nd:6d} Nov-Dec rows WITH posted_rate={lab_nd}")
    found |= lab_nd > 0
t = pd.read_csv(U + "validation-predictions-template.csv"); print("\ntemplate predicted_rate non-null:", t.predicted_rate.notna().sum(), "of", len(t), "(an empty prediction slot, not actuals)")
c = pd.read_csv(U + "december-chart-inputs.csv"); print("december-chart-inputs predicted_rate non-null:", c.predicted_rate.notna().sum(), "of", len(c), "| distinct values:", c.predicted_rate.nunique())
raw = open(U + "Microsoft_Services_Store.winmd", "rb").read(); print(f"\nMicrosoft_Services_Store.winmd: {len(raw)} bytes, starts with {raw[:2]!r} (Windows PE metadata stub), mentions of 'posted_rate': {raw.count(b'posted_rate')}")
print("\nCONCLUSION: Nov-Dec 2025 actual posted_rate available in uploads ->", "YES" if found else "NO")
