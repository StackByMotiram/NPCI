"""
NPCI PS3 — AI-Powered Insider Threat Detection
Module: data_pipeline.py
Loads REAL CERT r4.2 Insider Threat Dataset and engineers features.

CERT Dataset files go in: ./cert_data/
  logon.csv, device.csv, http.csv, email.csv, file.csv,
  psychometric.csv, LDAP/*.csv, answers.tar.bz2 or answers.json
"""

import os, sys, json, hashlib, tarfile, glob, warnings
import pandas as pd
import numpy as np

warnings.filterwarnings("ignore")

BASE_DIR  = os.path.dirname(os.path.abspath(__file__))
CERT_DIR  = os.path.join(BASE_DIR, "cert_data")
DATA_DIR  = os.path.join(BASE_DIR, "data")
MODEL_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(DATA_DIR,  exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

WORK_START, WORK_END = 8, 18

def hash_uid(uid: str) -> str:
    return hashlib.sha256(str(uid).encode()).hexdigest()[:16]

# ─── Raw loaders ──────────────────────────────────────────────────────────────
def _read(fname):
    path = os.path.join(CERT_DIR, fname)
    if not os.path.exists(path):
        print(f"  [warn] {fname} not found")
        return pd.DataFrame()
    df = pd.read_csv(path, low_memory=False)
    df.columns = df.columns.str.strip().str.lower()
    print(f"  [load] {fname}: {len(df):,} rows")
    return df

def _parse_ts(df, col="date"):
    if col in df.columns:
        df[col] = pd.to_datetime(df[col], errors="coerce")
    return df

def _ucol(df):
    for c in ["user_id","user","userid"]:
        if c in df.columns: return c
    return None

def _hour_series(df):
    for c in ["date","timestamp","time"]:
        if c in df.columns:
            return pd.to_datetime(df[c], errors="coerce").dt.hour
    return pd.Series(0, index=df.index)

def load_logon():   return _parse_ts(_read("logon.csv"))
def load_device():  return _parse_ts(_read("device.csv"))
def load_http():    return _parse_ts(_read("http.csv"))
def load_email():   return _parse_ts(_read("email.csv"))
def load_file():    return _parse_ts(_read("file.csv"))
def load_psycho():  return _read("psychometric.csv")

def load_ldap():
    frames = []
    for pattern in [os.path.join(CERT_DIR,"LDAP","*.csv"),
                    os.path.join(CERT_DIR,"ldap","*.csv"),
                    os.path.join(CERT_DIR,"*.csv")]:
        for p in glob.glob(pattern):
            bn = os.path.basename(p).lower()
            if bn in {"logon.csv","device.csv","http.csv","email.csv",
                      "file.csv","psychometric.csv"}:
                continue
            try:
                tmp = pd.read_csv(p, low_memory=False)
                tmp.columns = tmp.columns.str.strip().str.lower()
                if _ucol(tmp):
                    frames.append(tmp)
            except Exception:
                pass
    if frames:
        out = pd.concat(frames, ignore_index=True)
        print(f"  [load] LDAP combined: {len(out):,} rows")
        return out
    return pd.DataFrame()

def load_answers() -> set:
    # JSON form
    for jf in ["answers.json","insider_list.json"]:
        p = os.path.join(CERT_DIR, jf)
        if os.path.exists(p):
            with open(p) as f: data = json.load(f)
            users = set()
            items = data if isinstance(data, list) else list(data.values())
            for it in items:
                if isinstance(it, dict) and "user" in it:
                    users.add(str(it["user"]))
            print(f"  [load] {jf}: {len(users)} insiders")
            return users
    # tar.bz2
    tp = os.path.join(CERT_DIR, "answers.tar.bz2")
    if os.path.exists(tp):
        with tarfile.open(tp, "r:bz2") as tar:
            for m in tar.getmembers():
                if m.name.endswith(".csv"):
                    f = tar.extractfile(m)
                    if f:
                        adf = pd.read_csv(f, low_memory=False)
                        adf.columns = adf.columns.str.strip().str.lower()
                        uc = next((c for c in ["user","user_id","userid"] if c in adf.columns), None)
                        if uc:
                            uids = set(adf[uc].dropna().astype(str).tolist())
                            print(f"  [load] answers.tar.bz2: {len(uids)} insiders")
                            return uids
    # insiders.csv
    ip = os.path.join(CERT_DIR, "insiders.csv")
    if os.path.exists(ip):
        adf = pd.read_csv(ip)
        adf.columns = adf.columns.str.strip().str.lower()
        uc = next((c for c in ["user","user_id","userid"] if c in adf.columns), None)
        if uc:
            uids = set(adf[uc].dropna().astype(str).tolist())
            print(f"  [load] insiders.csv: {len(uids)} insiders")
            return uids
    print("  [warn] No answers file found — unsupervised mode only.")
    return set()

# ─── Per-source feature aggregation ──────────────────────────────────────────
def feat_logon(df):
    if df.empty: return pd.DataFrame()
    uc = _ucol(df)
    if not uc: return pd.DataFrame()
    df = df.copy()
    df["hour"] = _hour_series(df)
    df["ah"] = ((df["hour"] < WORK_START) | (df["hour"] > WORK_END)).astype(int)
    agg = df.groupby(uc).agg(
        logon_total    = (uc, "count"),
        logon_ah       = ("ah", "sum"),
        logon_pcs      = ("pc", "nunique") if "pc" in df.columns else (uc, lambda x: 0),
    ).reset_index().rename(columns={uc: "user_id"})
    return agg

def feat_device(df):
    if df.empty: return pd.DataFrame()
    uc = _ucol(df)
    if not uc: return pd.DataFrame()
    df = df.copy()
    df["hour"] = _hour_series(df)
    df["ah"] = ((df["hour"] < WORK_START) | (df["hour"] > WORK_END)).astype(int)
    dev_col = next((c for c in ["device_id","device"] if c in df.columns), uc)
    agg = df.groupby(uc).agg(
        usb_total    = (uc, "count"),
        usb_ah       = ("ah", "sum"),
        usb_devices  = (dev_col, "nunique"),
    ).reset_index().rename(columns={uc: "user_id"})
    return agg

def feat_http(df):
    if df.empty: return pd.DataFrame()
    uc = _ucol(df)
    if not uc: return pd.DataFrame()
    df = df.copy()
    df["hour"] = _hour_series(df)
    df["ah"] = ((df["hour"] < WORK_START) | (df["hour"] > WORK_END)).astype(int)
    if "url" in df.columns:
        url = df["url"].astype(str).str.lower()
        df["jobsite"]    = url.str.contains(
            r"linkedin|monster|indeed|glassdoor|careerbuilder|dice|simplyhired",
            regex=True, na=False).astype(int)
        df["uploadsite"] = url.str.contains(
            r"wikileaks|dropbox|mega|wetransfer|pastebin|filemail|sendspace",
            regex=True, na=False).astype(int)
    else:
        df["jobsite"] = df["uploadsite"] = 0

    agg_kw = dict(
        http_total       = (uc, "count"),
        http_ah          = ("ah", "sum"),
        http_jobsite     = ("jobsite", "sum"),
        http_uploadsite  = ("uploadsite", "sum"),
    )
    if "url"   in df.columns: agg_kw["http_urls"]  = ("url",   "nunique")
    if "bytes" in df.columns: agg_kw["http_bytes"] = ("bytes", "sum")
    agg = df.groupby(uc).agg(**agg_kw).reset_index().rename(columns={uc: "user_id"})
    return agg

def feat_email(df):
    if df.empty: return pd.DataFrame()
    uc = _ucol(df)
    if not uc: return pd.DataFrame()
    df = df.copy()
    df["hour"] = _hour_series(df)
    df["ah"] = ((df["hour"] < WORK_START) | (df["hour"] > WORK_END)).astype(int)
    agg_kw = dict(
        email_total = (uc, "count"),
        email_ah    = ("ah", "sum"),
    )
    if "attachments" in df.columns:
        agg_kw["email_attachments"] = ("attachments", lambda x: (x.astype(str).str.strip() != "0").sum())
    if "size" in df.columns:
        agg_kw["email_size_total"] = ("size", "sum")
    if "to" in df.columns:
        agg_kw["email_unique_recipients"] = ("to", "nunique")
    agg = df.groupby(uc).agg(**agg_kw).reset_index().rename(columns={uc: "user_id"})
    return agg

def feat_file(df):
    if df.empty: return pd.DataFrame()
    uc = _ucol(df)
    if not uc: return pd.DataFrame()
    df = df.copy()
    df["hour"] = _hour_series(df)
    df["ah"] = ((df["hour"] < WORK_START) | (df["hour"] > WORK_END)).astype(int)
    agg = df.groupby(uc).agg(
        file_total = (uc, "count"),
        file_ah    = ("ah", "sum"),
    ).reset_index().rename(columns={uc: "user_id"})
    act_col = next((c for c in ["activity","action","filename"] if c in df.columns), None)
    if act_col:
        for op in ["copy","delete","write","read","open","exe","zip"]:
            mask = df[act_col].astype(str).str.lower().str.contains(op, na=False)
            sub  = df[mask].groupby(uc).size().reset_index(name=f"file_{op}")
            sub.rename(columns={uc: "user_id"}, inplace=True)
            agg = agg.merge(sub, on="user_id", how="left")
    return agg

def feat_psycho(df):
    if df.empty: return pd.DataFrame()
    uc = _ucol(df)
    if not uc: return pd.DataFrame()
    df = df.copy().rename(columns={uc: "user_id"})
    df["user_id"] = df["user_id"].astype(str)
    big5 = [c for c in df.columns if c != "user_id" and any(
        t in c.lower() for t in ["open","consci","extra","agree","neuro"])]
    cols = ["user_id"] + big5
    return df[[c for c in cols if c in df.columns]].drop_duplicates("user_id")

# ─── Master feature matrix ────────────────────────────────────────────────────
def build_features(logon, device, http, email, file_df, psycho,
                   ldap, threat_users: set) -> pd.DataFrame:
    # collect all users
    all_users = set()
    for df in [logon, device, http, email, file_df]:
        if df.empty: continue
        uc = _ucol(df)
        if uc: all_users.update(df[uc].dropna().astype(str).tolist())
    if not all_users:
        raise RuntimeError("No users found — ensure cert_data/ has CERT CSV files.")

    master = pd.DataFrame({"user_id": sorted(all_users)})
    for fdf in [feat_logon(logon), feat_device(device), feat_http(http),
                feat_email(email), feat_file(file_df), feat_psycho(psycho)]:
        if fdf.empty or "user_id" not in fdf.columns: continue
        fdf["user_id"] = fdf["user_id"].astype(str)
        master = master.merge(fdf, on="user_id", how="left")

    # LDAP join
    if not ldap.empty:
        uc = _ucol(ldap)
        if uc:
            ld = ldap.rename(columns={uc: "user_id"}).copy()
            ld["user_id"] = ld["user_id"].astype(str)
            if "date" in ld.columns:
                ld = ld.sort_values("date", ascending=False)
            ld = ld.drop_duplicates("user_id", keep="first")
            keep = ["user_id"] + [c for c in ld.columns if c in
                    ["department","role","functional_unit","team","supervisor"] and c != "user_id"]
            master = master.merge(ld[keep], on="user_id", how="left")

    master["is_threat"]    = master["user_id"].isin(threat_users).astype(int)
    master["user_id_hash"] = master["user_id"].apply(hash_uid)

    num = master.select_dtypes(include=[np.number]).columns
    master[num] = master[num].fillna(0)

    # Ratio features
    pairs = [("logon_ah","logon_total"), ("usb_total","logon_total"),
             ("http_jobsite","http_total"), ("http_uploadsite","http_total"),
             ("email_ah","email_total"), ("file_ah","file_total")]
    for num_col, den_col in pairs:
        if num_col in master.columns and den_col in master.columns:
            master[f"{num_col}_ratio"] = master[num_col] / (master[den_col] + 1)

    # Composite risk score (heuristic feature)
    components = []
    weights = {
        "logon_ah_ratio":       1.5,
        "usb_total_ratio":      3.0,
        "http_uploadsite_ratio":3.0,
        "http_jobsite_ratio":   2.0,
        "email_ah_ratio":       1.0,
        "file_copy":            1.5,
        "file_delete":          1.0,
        "file_zip":             1.5,
        "file_exe":             2.0,
    }
    for col, w in weights.items():
        if col in master.columns:
            n = master[col] / (master[col].max() + 1e-9)
            components.append(n * w)
    master["risk_score_raw"] = sum(components) if components else 0.0

    print(f"\n[Pipeline] Feature matrix: {master.shape[0]} users × {master.shape[1]} cols")
    print(f"[Pipeline] Confirmed threat users: {master['is_threat'].sum()}")
    return master

# ─── Unified log table ─────────────────────────────────────────────────────────
def build_unified_logs(logon, device, http, email, file_df,
                        threat_users: set, max_rows=300_000) -> pd.DataFrame:
    frames = []
    def _add(df, src, action_col=None):
        if df.empty: return
        uc = _ucol(df)
        if not uc: return
        ts = next((c for c in ["date","timestamp","time"] if c in df.columns), None)
        tmp = pd.DataFrame()
        tmp["user_id"]  = df[uc].astype(str)
        tmp["source"]   = src
        tmp["timestamp"] = pd.to_datetime(df[ts], errors="coerce") if ts else pd.NaT
        tmp["action"]   = df[action_col].astype(str) if (action_col and action_col in df.columns) else src
        frames.append(tmp)
    _add(logon,   "logon",  "activity")
    _add(device,  "device", "activity")
    _add(http,    "http",   "url")
    _add(email,   "email",  "to")
    _add(file_df, "file",   "filename")
    if not frames: return pd.DataFrame()
    unified = pd.concat(frames, ignore_index=True)
    unified["is_threat"] = unified["user_id"].isin(threat_users).astype(int)
    unified["hour"]      = unified["timestamp"].dt.hour
    unified = unified.dropna(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
    if len(unified) > max_rows:
        unified = unified.sample(max_rows, random_state=42).sort_values("timestamp")
    print(f"[Pipeline] Unified log: {len(unified):,} events (sampled)")
    return unified

# ─── Save / Load ───────────────────────────────────────────────────────────────
def save_datasets(features, unified):
    features.to_csv(os.path.join(DATA_DIR, "features.csv"), index=False)
    unified.to_csv(os.path.join(DATA_DIR, "activity_logs.csv"), index=False)
    print(f"[Pipeline] ✅ Saved features ({len(features)}) + logs ({len(unified):,})")

def load_features():
    p = os.path.join(DATA_DIR, "features.csv")
    return pd.read_csv(p) if os.path.exists(p) else pd.DataFrame()

def load_logs():
    p = os.path.join(DATA_DIR, "activity_logs.csv")
    return pd.read_csv(p, parse_dates=["timestamp"]) if os.path.exists(p) else pd.DataFrame()

# ─── Main ──────────────────────────────────────────────────────────────────────
def run_pipeline():
    print(f"\n[Pipeline] Loading CERT files from: {CERT_DIR}")
    logon   = load_logon()
    device  = load_device()
    http    = load_http()
    email   = load_email()
    file_df = load_file()
    psycho  = load_psycho()
    ldap    = load_ldap()
    threat_users = load_answers()
    features = build_features(logon, device, http, email, file_df,
                               psycho, ldap, threat_users)
    unified  = build_unified_logs(logon, device, http, email, file_df, threat_users)
    save_datasets(features, unified)
    return features, unified

if __name__ == "__main__":
    run_pipeline()
