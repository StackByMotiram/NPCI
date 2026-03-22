"""
NPCI PS3 — AI-Powered Insider Threat Detection
Module: main.py
One-command runner.
Usage:
  python main.py              # requires cert_data/ with CERT files
  python main.py --demo       # generates synthetic CERT-schema demo data & runs
"""

import os, sys, time, argparse
import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

CERT_DIR = os.path.join(BASE_DIR, "cert_data")
DATA_DIR = os.path.join(BASE_DIR, "data")
os.makedirs(CERT_DIR, exist_ok=True)
os.makedirs(DATA_DIR,  exist_ok=True)


def sep(title=""):
    print("\n" + "═"*60)
    if title: print(f"  {title}")
    print("═"*60)


# ─────────────────────────────────────────────────────────────────────────────
# DEMO: generate synthetic data with EXACT CERT column schema
# ─────────────────────────────────────────────────────────────────────────────
def generate_demo_cert_files(n_users=200, n_days=90, threat_pct=0.05, seed=42):
    """
    Write logon.csv, device.csv, http.csv, email.csv, file.csv,
    psychometric.csv, insiders.csv  into cert_data/
    All column names match real CERT r4.2 schema.
    """
    import random, hashlib
    from datetime import datetime, timedelta

    random.seed(seed); np.random.seed(seed)
    print(f"[Demo] Generating synthetic CERT-schema data: {n_users} users × {n_days} days")

    # Users
    depts = ["Finance","Engineering","HR","IT","Legal","Sales","Operations","Executive"]
    roles = ["Analyst","Engineer","Manager","Director","Intern","Admin","Consultant"]
    users = [f"ACM{i:04d}@dtaa.com" for i in range(n_users)]
    threat_ids = set(random.sample(users, max(1, int(n_users * threat_pct))))

    base = datetime(2010, 1, 2)   # CERT r4.2 starts around 2010

    def ts(day_offset, is_threat):
        d = base + timedelta(days=day_offset)
        # threats more likely after hours
        if is_threat and random.random() < 0.4:
            h = random.choice([0,1,2,21,22,23])
        else:
            h = random.randint(8, 18)
        return d.replace(hour=h, minute=random.randint(0,59),
                         second=random.randint(0,59)).strftime("%m/%d/%Y %H:%M:%S")

    pcs = [f"PC-{i:04d}" for i in range(300)]

    logon_rows, device_rows, http_rows, email_rows, file_rows = [], [], [], [], []

    for u in users:
        it = u in threat_ids
        daily = random.randint(3,8)
        for day in range(n_days):
            # Threats ramp up in last 3 weeks
            n_events = daily if not it else (
                int(daily * random.uniform(2,4)) if day > n_days-21 else daily
            )
            pc = random.choice(pcs)

            # logon
            for _ in range(n_events):
                logon_rows.append({
                    "id": f"L{len(logon_rows):08d}",
                    "date": ts(day, it),
                    "user": u,
                    "pc": pc,
                    "activity": random.choice(["Logon","Logoff","Logon","Logon"]),
                })

            # device (USB) — threats insert more often
            if it and random.random() < 0.3:
                device_rows.append({
                    "id": f"D{len(device_rows):08d}",
                    "date": ts(day, it),
                    "user": u,
                    "pc": pc,
                    "file_tree": f"/media/USB_{random.randint(1,20)}",
                    "activity": random.choice(["Connect","Disconnect"]),
                })
            elif random.random() < 0.02:
                device_rows.append({
                    "id": f"D{len(device_rows):08d}",
                    "date": ts(day, it),
                    "user": u,
                    "pc": pc,
                    "file_tree": f"/media/USB_{random.randint(1,5)}",
                    "activity": "Connect",
                })

            # http
            for _ in range(random.randint(1, 5 if not it else 12)):
                if it and random.random() < 0.25:
                    url = random.choice([
                        "http://wikileaks.org/upload",
                        "http://www.dropbox.com/upload",
                        "http://www.linkedin.com/jobs",
                        "http://www.monster.com",
                        "http://mega.nz/upload",
                        "http://www.glassdoor.com/jobs",
                    ])
                else:
                    url = f"http://www.{random.choice(['google','github','stackoverflow','confluence','jira','slack'])}.com/page{random.randint(1,999)}"
                http_rows.append({
                    "id": f"H{len(http_rows):08d}",
                    "date": ts(day, it),
                    "user": u,
                    "pc": pc,
                    "url": url,
                    "bytes": random.randint(1000, 500000 if it else 50000),
                })

            # email
            for _ in range(random.randint(0, 3 if not it else 8)):
                to_addr = random.choice([f"colleague{random.randint(1,50)}@dtaa.com",
                                          f"external{random.randint(1,20)}@gmail.com"])
                email_rows.append({
                    "id": f"E{len(email_rows):08d}",
                    "date": ts(day, it),
                    "user": u,
                    "pc": pc,
                    "to": to_addr,
                    "from": u,
                    "size": random.randint(500, 5_000_000 if it else 100_000),
                    "attachments": random.randint(0, 5) if it else random.randint(0,1),
                    "activity": "Send",
                })

            # file ops
            for _ in range(random.randint(1, 4 if not it else 15)):
                if it and random.random() < 0.35:
                    act = random.choice(["copy","delete","zip","open","open"])
                    fname = f"/sensitive/finance_report_{random.randint(1,99)}.xlsx"
                else:
                    act = random.choice(["open","read","open","write"])
                    fname = f"/shared/doc_{random.randint(1,200)}.docx"
                file_rows.append({
                    "id": f"F{len(file_rows):08d}",
                    "date": ts(day, it),
                    "user": u,
                    "pc": pc,
                    "filename": fname,
                    "activity": act,
                })

    # psychometric
    psycho_rows = []
    for u in users:
        psycho_rows.append({
            "user_id": u,
            "openness": round(random.uniform(1,5),2),
            "conscientiousness": round(random.uniform(1,5),2),
            "extraversion": round(random.uniform(1,5),2),
            "agreeableness": round(random.uniform(1,5),2),
            "neuroticism": round(random.uniform(1,5),2),
        })

    # insiders ground truth
    insiders_rows = [{"user": u, "scenario": "data_theft"} for u in threat_ids]

    # save
    pd.DataFrame(logon_rows).to_csv(os.path.join(CERT_DIR,"logon.csv"),  index=False)
    pd.DataFrame(device_rows).to_csv(os.path.join(CERT_DIR,"device.csv"), index=False)
    pd.DataFrame(http_rows).to_csv(os.path.join(CERT_DIR,"http.csv"),   index=False)
    pd.DataFrame(email_rows).to_csv(os.path.join(CERT_DIR,"email.csv"),  index=False)
    pd.DataFrame(file_rows).to_csv(os.path.join(CERT_DIR,"file.csv"),   index=False)
    pd.DataFrame(psycho_rows).to_csv(os.path.join(CERT_DIR,"psychometric.csv"), index=False)
    pd.DataFrame(insiders_rows).to_csv(os.path.join(CERT_DIR,"insiders.csv"),   index=False)

    totals = dict(logon=len(logon_rows), device=len(device_rows), http=len(http_rows),
                  email=len(email_rows), file=len(file_rows))
    print(f"[Demo] Files written to cert_data/")
    for k,v in totals.items():
        print(f"       {k}.csv: {v:,} rows")
    print(f"[Demo] Threat users: {len(threat_ids)}")
    return threat_ids


# ─────────────────────────────────────────────────────────────────────────────
# MAIN RUNNER
# ─────────────────────────────────────────────────────────────────────────────
def run(demo=False):
    t0 = time.time()

    if demo:
        sep("DEMO MODE — Generating Synthetic CERT-Schema Data")
        generate_demo_cert_files()

    sep("STEP 1 — CERT Data Pipeline")
    from data_pipeline import run_pipeline
    features, unified = run_pipeline()
    print(f"  Users: {len(features)} | Events: {len(unified):,}")

    sep("STEP 2 — Train Ensemble Detector")
    from detection_engine import train_and_evaluate
    metrics = train_and_evaluate(features)

    sep("STEP 3 — Inference")
    from detection_engine import run_inference
    results = run_inference(features)

    # Save inference results
    results.to_csv(os.path.join(DATA_DIR, "inference_results.csv"), index=False)

    sep("RESULTS")
    print(f"  Precision : {metrics['precision']:.4f}")
    print(f"  Recall    : {metrics['recall']:.4f}")
    print(f"  F1 Score  : {metrics['f1_score']:.4f}")
    print(f"  ROC AUC   : {metrics['roc_auc']:.4f}")
    print(f"  Accuracy  : {metrics['accuracy']:.4f}")

    print("\n  Risk Level Breakdown:")
    for lv in ["CRITICAL","HIGH","MEDIUM","LOW","NORMAL"]:
        n = (results["risk_level"]==lv).sum()
        bar = "█" * n
        print(f"  {lv:10s}: {n:4d}  {bar}")

    print("\n  Top 10 Highest-Risk Users:")
    print(f"  {'Hash-ID':18s} {'Dept':12s} {'Score':10s} {'Level':10s} {'Insider'}")
    print("  " + "-"*60)
    for _, row in results.head(10).iterrows():
        uid   = str(row.get("user_id_hash","?"))[:12]+"..."
        dept  = str(row.get("department","?"))[:11]
        score = float(row.get("risk_score",0))
        level = str(row.get("risk_level","?"))
        ins   = "✅ YES" if row.get("is_threat",0) else "   no"
        print(f"  {uid:18s} {dept:12s} {score:10.4f} {level:10s} {ins}")

    sep(f"✅ Done in {time.time()-t0:.1f}s")
    print("\n  Launch dashboard:")
    print("    streamlit run dashboard.py\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--demo", action="store_true",
                        help="Generate synthetic CERT-schema data and run")
    args = parser.parse_args()
    run(demo=args.demo)
