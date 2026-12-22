import tkinter as tk
from tkinter import ttk, messagebox
import urllib.request, json, threading, queue, csv, os, re, time, hashlib
from datetime import datetime
import numpy as np
import joblib
import pandas as pd

# ================= INTEGRATED DUAL-IMU GAIT MODEL =================
# Uses the calibrated values supplied by the user's updated ESP32 code.
# Python does NOT re-calibrate the incoming IMU data.
INTEGRATED_GAIT_MODEL = r"OA_IMU_Integrated/oa_risk_model_locked_knee_prototype.pkl"
INTEGRATED_GAIT_FEATURES = [
    'Stride_Time_ms', 'Cadence_SPM', 'Load_Flexion_deg', 'Load_Varus_deg',
    'Total_ROM_deg', 'Transmissibility_Tr', 'Rise_Time_ms',
    'Load_Lat_Force_ms2', 'Wobble_Velocity_degs', 'Swing_Peak_Vel_degs',
    'Flexion_Std_Dev', 'Stride_Time_Std_Dev'
]

try:
    import requests
except Exception:
    requests = None

# ============================================================
# AI KNEE OA - PERSONAL GAIT SCREENING DASHBOARD
# ESP32 .ino is unchanged.
# ============================================================

ESP32_IP = "192.168.4.1"
WINDOW = 100
STEP = 20

FEATURES = [
    "thigh_acc_mag_mean","thigh_acc_mag_std","thigh_acc_mag_rms",
    "thigh_acc_mag_min","thigh_acc_mag_max","thigh_acc_mag_range","thigh_acc_mag_var",
    "thigh_gyro_mag_mean","thigh_gyro_mag_std","thigh_gyro_mag_rms",
    "thigh_gyro_mag_min","thigh_gyro_mag_max","thigh_gyro_mag_range","thigh_gyro_mag_var",
    "shin_acc_mag_mean","shin_acc_mag_std","shin_acc_mag_rms",
    "shin_acc_mag_min","shin_acc_mag_max","shin_acc_mag_range","shin_acc_mag_var",
    "shin_gyro_mag_mean","shin_gyro_mag_std","shin_gyro_mag_rms",
    "shin_gyro_mag_min","shin_gyro_mag_max","shin_gyro_mag_range","shin_gyro_mag_var",
    "acc_mag_mean_ratio_thigh_shin","gyro_mag_mean_ratio_thigh_shin",
    "acc_mag_corr_thigh_shin"
]

# The legacy 31-feature model file was not included with the project.
# Live predictions use the embedded 12-feature integrated gait model below.
MODEL = None


def mag(x, y, z):
    return np.sqrt(x*x + y*y + z*z)


def extract_features(a):
    ta = mag(a[:,0], a[:,1], a[:,2])
    tg = mag(a[:,3], a[:,4], a[:,5])
    sa = mag(a[:,6], a[:,7], a[:,8])
    sg = mag(a[:,9], a[:,10], a[:,11])

    out = []
    for v in (ta, tg, sa, sg):
        out += [
            np.mean(v), np.std(v), np.sqrt(np.mean(v*v)),
            np.min(v), np.max(v), np.ptp(v), np.var(v)
        ]

    out += [
        np.mean(ta/(sa+1e-8)),
        np.mean(tg)/(np.mean(sg)+1e-8),
        np.corrcoef(ta, sa)[0,1]
        if np.std(ta) > 0 and np.std(sa) > 0 else 0
    ]
    return np.asarray(out, dtype=float)


# ============================================================
# AI MODEL ENHANCEMENT
# ============================================================
# IMPORTANT:
# The internet is NOT used to diagnose a patient or to silently
# replace/retrain the deployed model. The local trained model
# analyzes the ACTUAL live ESP32 gait data. Internet is used only
# for current research context and synchronization.
#
# The model now also performs:
# 1) window-level predictions from the live test
# 2) temporal aggregation (median + mean)
# 3) stability/confidence from window agreement
# 4) patient-specific longitudinal trend
# 5) cached online evidence context
# ============================================================

MODEL_NAME = "OA_IMU_prototype_random_forest"
MODEL_THRESHOLD = 0.40
EVIDENCE_CACHE = "oa_research_cache.json"

# Persistent offline email queue + SMTP settings
EMAIL_QUEUE_DIR = "pending_email_reports"
SMTP_EMAIL = os.getenv("OA_SMTP_EMAIL", "")
SMTP_PASSWORD = os.getenv("OA_SMTP_PASSWORD", "")
SMTP_SERVER = os.getenv("OA_SMTP_SERVER", "smtp.gmail.com")
SMTP_PORT = int(os.getenv("OA_SMTP_PORT", "587"))

def model_predict_windows(scores):
    """Robustly aggregate live window predictions."""
    if not scores:
        return None
    x = np.asarray(scores, dtype=float)
    # Median reduces the influence of an abnormal single window.
    median_score = float(np.median(x))
    mean_score = float(np.mean(x))
    agreement = float(1.0 - min(1.0, np.std(x) / 0.25))
    agreement = max(0.0, agreement)
    # Final screening score uses 70% median + 30% mean.
    final_score = 0.70 * median_score + 0.30 * mean_score
    return {
        "score": float(final_score),
        "mean": mean_score,
        "median": median_score,
        "agreement": agreement,
        "windows": len(x)
    }

def internet_available():
    if requests is None:
        return False
    try:
        requests.get("https://eutils.ncbi.nlm.nih.gov", timeout=3)
        return True
    except Exception:
        return False

def fetch_current_research():
    """
    Get current PubMed evidence about knee OA + gait + inertial sensors.
    If offline, return the last cached evidence.
    """
    cache = {}
    try:
        if os.path.exists(EVIDENCE_CACHE):
            with open(EVIDENCE_CACHE, "r", encoding="utf-8") as f:
                cache = json.load(f)
    except Exception:
        cache = {}

    if requests is not None:
        try:
            r = requests.get(
                "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi",
                params={
                    "db":"pubmed",
                    "term":'("knee osteoarthritis"[Title/Abstract]) AND '
                           '(gait OR walking) AND '
                           '(inertial sensor OR IMU OR wearable)',
                    "retmode":"json",
                    "retmax":5,
                    "sort":"date"
                },
                timeout=6
            )
            ids = r.json().get("esearchresult",{}).get("idlist",[])
            items=[]
            if ids:
                z=requests.get(
                    "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi",
                    params={"db":"pubmed","id":",".join(ids),"retmode":"json"},
                    timeout=6
                ).json().get("result",{})
                for uid in ids:
                    item=z.get(uid,{})
                    items.append({
                        "title":item.get("title",""),
                        "date":item.get("pubdate",""),
                        "pmid":uid
                    })
            if items:
                payload={"updated":datetime.now().isoformat(),"items":items}
                with open(EVIDENCE_CACHE,"w",encoding="utf-8") as f:
                    json.dump(payload,f,indent=2)
                return items, True
        except Exception:
            pass

    return cache.get("items",[]), False

def build_trend(patient_tests, current_score):
    previous=[float(x["score"]) for x in patient_tests if "score" in x]
    if not previous:
        return {
            "direction":"baseline",
            "delta":0.0,
            "text":"Baseline test — no previous patient test available."
        }
    prev=previous[-1]
    delta=float(current_score-prev)
    if delta > 0.03:
        direction="increased"
    elif delta < -0.03:
        direction="decreased"
    else:
        direction="stable"
    return {
        "direction":direction,
        "delta":delta,
        "text":f"Previous {prev*100:.1f}% → Latest {current_score*100:.1f}% ({direction})."
    }

def evidence_context(evidence):
    if not evidence:
        return "No online research record available; local cached/model analysis used."
    return ("Current PubMed context refreshed when internet was available. "
            "Research is informational and does not alter the AI diagnosis/screening score.")


def next_patient_id():
    ids = []
    for item in os.listdir("."):
        if os.path.isdir(item):
            m = re.match(r"profile_P(\d+)_", item)
            if m:
                ids.append(int(m.group(1)))
    return f"P{max(ids, default=0)+1:03d}"


# ------------------------------------------------------------
# UI translations
# ------------------------------------------------------------

LANG = {
"English": {
"title":"AI KNEE OA GAIT SCREENING",
"subtitle":"Wearable gait analysis • Personal screening profile",
"profile":"PATIENT PROFILE",
"patient_id":"Patient ID",
"name":"Name",
"age":"Age",
"sex":"Sex",
"select":"Select",
"male":"Male","female":"Female","other":"Other",
"connect":"CONNECT",
"start":"▶  START TEST",
"end":"■  END TEST",
"new":"NEW PROFILE",
"risk":"AVERAGE OA RISK",
"screen":"SCREENING RESULT",
"duration":"TEST DURATION",
"samples":"WALKING SAMPLES",
"summary":"GAIT TEST SUMMARY",
"windows":"AI Windows",
"steps":"Detected Steps",
"cadence":"Cadence",
"thigh":"Thigh Acc RMS",
"shin":"Shin Acc RMS",
"ratio":"Thigh / Shin Ratio",
"signal":"LIVE GAIT SIGNAL",
"thigh_leg":"━ THIGH ACC",
"shin_leg":"━ SHIN ACC",
"start_walk":"Start the test and begin walking",
"note":"Prototype screening only\nNot a clinical diagnosis",
"ready":"READY FOR TEST",
"disconnected":"● DISCONNECTED",
"connected":"● CONNECTED",
"checking":"Checking ESP32...",
"new_ready":"New patient profile ready",
"saved":"Test complete • Profile saved",
"dark":"Dark Mode",
"light":"Light Mode",
"language":"Language"
},
"Hindi": {
"title":"एआई घुटना OA चाल स्क्रीनिंग",
"subtitle":"वियरेबल चाल विश्लेषण • व्यक्तिगत स्क्रीनिंग प्रोफाइल",
"profile":"रोगी प्रोफाइल",
"patient_id":"रोगी आईडी","name":"नाम","age":"उम्र","sex":"लिंग",
"select":"चुनें","male":"पुरुष","female":"महिला","other":"अन्य",
"connect":"कनेक्ट","start":"▶  टेस्ट शुरू करें","end":"■  टेस्ट समाप्त करें",
"new":"नई प्रोफाइल","risk":"औसत OA जोखिम","screen":"स्क्रीनिंग परिणाम",
"duration":"टेस्ट अवधि","samples":"चलने के सैंपल","summary":"चाल टेस्ट सारांश",
"windows":"AI विंडो","steps":"चरण","cadence":"कैडेंस","thigh":"जांघ Acc RMS",
"shin":"पिंडली Acc RMS","ratio":"जांघ / पिंडली अनुपात","signal":"लाइव चाल सिग्नल",
"thigh_leg":"━ जांघ Acc","shin_leg":"━ पिंडली Acc",
"start_walk":"टेस्ट शुरू करें और चलना शुरू करें",
"note":"केवल प्रोटोटाइप स्क्रीनिंग\nक्लिनिकल निदान नहीं",
"ready":"टेस्ट के लिए तैयार","disconnected":"● डिस्कनेक्टेड","connected":"● कनेक्टेड",
"checking":"ESP32 जांच रहा है...","new_ready":"नई रोगी प्रोफाइल तैयार",
"saved":"टेस्ट पूरा • प्रोफाइल सेव",
"dark":"डार्क मोड","light":"लाइट मोड","language":"भाषा"
},
"Assamese": {
"title":"AI হাঁটুৰ OA গেইট স্ক্ৰীনিং",
"subtitle":"Wearable gait analysis • ব্যক্তিগত screening profile",
"profile":"ৰোগীৰ প্ৰফাইল",
"patient_id":"ৰোগী ID","name":"নাম","age":"বয়স","sex":"লিংগ",
"select":"নিৰ্বাচন","male":"পুৰুষ","female":"মহিলা","other":"অন্যান্য",
"connect":"সংযোগ","start":"▶  পৰীক্ষা আৰম্ভ","end":"■  পৰীক্ষা শেষ",
"new":"নতুন প্ৰফাইল","risk":"গড় OA ঝুঁকি","screen":"স্ক্ৰীনিং ফলাফল",
"duration":"পৰীক্ষাৰ সময়","samples":"খোজৰ নমুনা","summary":"গেইট পৰীক্ষাৰ সাৰাংশ",
"windows":"AI উইণ্ডো","steps":"খোজ","cadence":"কেডেন্স","thigh":"Thigh Acc RMS",
"shin":"Shin Acc RMS","ratio":"Thigh / Shin অনুপাত","signal":"লাইভ গেইট সংকেত",
"thigh_leg":"━ THIGH ACC","shin_leg":"━ SHIN ACC",
"start_walk":"পৰীক্ষা আৰম্ভ কৰি খোজ কাঢ়ক",
"note":"কেৱল প্ৰট'টাইপ স্ক্ৰীনিং\nক্লিনিকেল নিৰ্ণয় নহয়",
"ready":"পৰীক্ষাৰ বাবে সাজু","disconnected":"● সংযোগ বিচ্ছিন্ন","connected":"● সংযুক্ত",
"checking":"ESP32 পৰীক্ষা কৰি আছে...","new_ready":"নতুন ৰোগীৰ প্ৰফাইল সাজু",
"saved":"পৰীক্ষা সম্পূৰ্ণ • প্ৰফাইল সংৰক্ষিত",
"dark":"ডাৰ্ক মোড","light":"লাইট মোড","language":"ভাষা"
},
"Bengali": {
"title":"AI হাঁটু OA গেইট স্ক্রিনিং",
"subtitle":"Wearable gait analysis • ব্যক্তিগত screening profile",
"profile":"রোগীর প্রোফাইল",
"patient_id":"রোগী ID","name":"নাম","age":"বয়স","sex":"লিঙ্গ",
"select":"নির্বাচন","male":"পুরুষ","female":"মহিলা","other":"অন্যান্য",
"connect":"সংযোগ","start":"▶  পরীক্ষা শুরু","end":"■  পরীক্ষা শেষ",
"new":"নতুন প্রোফাইল","risk":"গড় OA ঝুঁকি","screen":"স্ক্রিনিং ফলাফল",
"duration":"পরীক্ষার সময়","samples":"হাঁটার স্যাম্পল","summary":"গেইট পরীক্ষার সারাংশ",
"windows":"AI উইন্ডো","steps":"ধাপ","cadence":"ক্যাডেন্স","thigh":"Thigh Acc RMS",
"shin":"Shin Acc RMS","ratio":"Thigh / Shin অনুপাত","signal":"লাইভ গেইট সিগন্যাল",
"thigh_leg":"━ THIGH ACC","shin_leg":"━ SHIN ACC",
"start_walk":"পরীক্ষা শুরু করুন এবং হাঁটা শুরু করুন",
"note":"শুধুমাত্র প্রোটোটাইপ স্ক্রিনিং\nক্লিনিক্যাল রোগ নির্ণয় নয়",
"ready":"পরীক্ষার জন্য প্রস্তুত","disconnected":"● সংযোগ বিচ্ছিন্ন","connected":"● সংযুক্ত",
"checking":"ESP32 পরীক্ষা হচ্ছে...","new_ready":"নতুন রোগীর প্রোফাইল প্রস্তুত",
"saved":"পরীক্ষা সম্পূর্ণ • প্রোফাইল সংরক্ষিত",
"dark":"ডার্ক মোড","light":"লাইট মোড","language":"ভাষা"
},
"Manipuri": {
"title":"AI KNEE OA GAIT SCREENING",
"subtitle":"Wearable gait analysis • Personal screening profile",
"profile":"PATIENT PROFILE",
"patient_id":"Patient ID","name":"Name","age":"Age","sex":"Sex",
"select":"Select","male":"Male","female":"Female","other":"Other",
"connect":"CONNECT","start":"▶  START TEST","end":"■  END TEST",
"new":"NEW PROFILE","risk":"AVERAGE OA RISK","screen":"SCREENING RESULT",
"duration":"TEST DURATION","samples":"WALKING SAMPLES","summary":"GAIT TEST SUMMARY",
"windows":"AI Windows","steps":"Detected Steps","cadence":"Cadence",
"thigh":"Thigh Acc RMS","shin":"Shin Acc RMS","ratio":"Thigh / Shin Ratio",
"signal":"LIVE GAIT SIGNAL","thigh_leg":"━ THIGH ACC","shin_leg":"━ SHIN ACC",
"start_walk":"Start the test and begin walking",
"note":"Prototype screening only\nNot a clinical diagnosis",
"ready":"READY FOR TEST","disconnected":"● DISCONNECTED",
"connected":"● CONNECTED","checking":"Checking ESP32...",
"new_ready":"New patient profile ready","saved":"Test complete • Profile saved",
"dark":"Dark Mode","light":"Light Mode","language":"Language"
}
}



def _dashboard_nav_patient(self):
    try:
        self.stop_test()
    except Exception:
        pass
    PatientDetailsPage(self.root, getattr(self, "registered_email", ""))

def _dashboard_nav_login(self):
    try:
        self.stop_test()
    except Exception:
        pass
    LoginPage(self.root)


# ================= GAIT FEATURE EXTRACTION FOR LIVE ESP32 DATA =================
def extract_integrated_gait_features(samples, nominal_fs=25.0):
    """
    Extract the same 12 gait features used to train the supplied prototype model.

    `samples` is a list of dictionaries/rows containing:
      t + 12 calibrated IMU channels from the user's ESP32 /data endpoint.

    The ESP32 already performs calibration, so no second calibration is applied.
    """
    import pandas as pd
    import numpy as np
    import math
    from scipy.signal import butter, filtfilt, find_peaks

    if len(samples) < 30:
        return pd.DataFrame()

    rows = []
    for s in samples:
        if isinstance(s, dict):
            rows.append({
                "Timestamp_ms": s.get("t", s.get("Timestamp_ms")),
                "Thigh_Acc_X": s.get("tax", s.get("Thigh_Acc_X")),
                "Thigh_Acc_Y": s.get("tay", s.get("Thigh_Acc_Y")),
                "Thigh_Acc_Z": s.get("taz", s.get("Thigh_Acc_Z")),
                "Thigh_Gyr_X": s.get("tgx", s.get("Thigh_Gyr_X")),
                "Thigh_Gyr_Y": s.get("tgy", s.get("Thigh_Gyr_Y")),
                "Thigh_Gyr_Z": s.get("tgz", s.get("Thigh_Gyr_Z")),
                "Shin_Acc_X": s.get("sax", s.get("Shin_Acc_X")),
                "Shin_Acc_Y": s.get("say", s.get("Shin_Acc_Y")),
                "Shin_Acc_Z": s.get("saz", s.get("Shin_Acc_Z")),
                "Shin_Gyr_X": s.get("sgx", s.get("Shin_Gyr_X")),
                "Shin_Gyr_Y": s.get("sgy", s.get("Shin_Gyr_Y")),
                "Shin_Gyr_Z": s.get("sgz", s.get("Shin_Gyr_Z")),
            })
        else:
            # Live Dashboard samples are stored as:
            # [timestamp, tax,tay,taz,tgx,tgy,tgz,sax,say,saz,sgx,sgy,sgz]
            # Give them the exact CSV column names used during training.
            try:
                vals = list(s)
                if len(vals) == 13:
                    rows.append({
                        "Timestamp_ms": vals[0],
                        "Thigh_Acc_X": vals[1],
                        "Thigh_Acc_Y": vals[2],
                        "Thigh_Acc_Z": vals[3],
                        "Thigh_Gyr_X": vals[4],
                        "Thigh_Gyr_Y": vals[5],
                        "Thigh_Gyr_Z": vals[6],
                        "Shin_Acc_X": vals[7],
                        "Shin_Acc_Y": vals[8],
                        "Shin_Acc_Z": vals[9],
                        "Shin_Gyr_X": vals[10],
                        "Shin_Gyr_Y": vals[11],
                        "Shin_Gyr_Z": vals[12],
                    })
            except Exception:
                pass

    df = pd.DataFrame(rows)
    required = [
        "Timestamp_ms","Thigh_Acc_X","Thigh_Acc_Y","Thigh_Acc_Z",
        "Thigh_Gyr_X","Thigh_Gyr_Y","Thigh_Gyr_Z",
        "Shin_Acc_X","Shin_Acc_Y","Shin_Acc_Z",
        "Shin_Gyr_X","Shin_Gyr_Y","Shin_Gyr_Z"
    ]
    if any(c not in df.columns for c in required):
        return pd.DataFrame()

    df = df.dropna(subset=required).reset_index(drop=True)
    if len(df) < 30:
        return pd.DataFrame()

    dt = df["Timestamp_ms"].diff().div(1000.0)
    dt.iloc[0] = 1.0 / nominal_fs
    dt = dt.where((dt > 0) & (dt <= 1.0), 1.0 / nominal_fs)
    df["dt"] = dt

    def lowpass(x, cutoff=5.0, fs=25.0):
        x = np.asarray(x, dtype=float)
        if len(x) < 30:
            return x
        b, a = butter(4, cutoff/(0.5*fs), btype="low")
        return filtfilt(b, a, x)

    sensor_cols = [
        "Shin_Acc_X","Shin_Acc_Y","Shin_Acc_Z",
        "Thigh_Acc_X","Thigh_Acc_Y","Thigh_Acc_Z",
        "Shin_Gyr_X","Shin_Gyr_Z","Thigh_Gyr_X","Thigh_Gyr_Z"
    ]
    for col in sensor_cols:
        df[col + "_filt"] = lowpass(df[col])

    n = len(df)
    shin_pitch = np.zeros(n); thigh_pitch = np.zeros(n)
    shin_roll = np.zeros(n); thigh_roll = np.zeros(n)
    tau = 0.4

    for i in range(1, n):
        dti = float(df["dt"].iloc[i])
        alpha = tau/(tau+dti)

        sy = df["Shin_Acc_Y_filt"].iloc[i]
        ty = df["Thigh_Acc_Y_filt"].iloc[i]
        sx = df["Shin_Acc_X_filt"].iloc[i]
        tx = df["Thigh_Acc_X_filt"].iloc[i]

        acc_pitch_shin = math.degrees(math.atan2(
            df["Shin_Acc_Z_filt"].iloc[i], -sy)) if sy != 0 else 0
        acc_pitch_thigh = math.degrees(math.atan2(
            df["Thigh_Acc_Z_filt"].iloc[i], -ty)) if ty != 0 else 0
        acc_roll_shin = math.degrees(math.atan2(sx, -sy)) if sy != 0 else 0
        acc_roll_thigh = math.degrees(math.atan2(tx, -ty)) if ty != 0 else 0

        shin_pitch[i] = alpha * (
            shin_pitch[i-1] + df["Shin_Gyr_X_filt"].iloc[i] * dti
        ) + (1-alpha) * acc_pitch_shin
        thigh_pitch[i] = alpha * (
            thigh_pitch[i-1] + df["Thigh_Gyr_X_filt"].iloc[i] * dti
        ) + (1-alpha) * acc_pitch_thigh
        shin_roll[i] = alpha * (
            shin_roll[i-1] + df["Shin_Gyr_Z_filt"].iloc[i] * dti
        ) + (1-alpha) * acc_roll_shin
        thigh_roll[i] = alpha * (
            thigh_roll[i-1] + df["Thigh_Gyr_Z_filt"].iloc[i] * dti
        ) + (1-alpha) * acc_roll_thigh

    df["Knee_Flexion"] = np.abs(thigh_pitch-shin_pitch)
    df["Knee_Flexion"] = np.where(
        df["Knee_Flexion"] > 180,
        360-df["Knee_Flexion"],
        df["Knee_Flexion"]
    )
    df["Varus_Deviation"] = np.abs(thigh_roll-shin_roll)

    impact_signal = -df["Shin_Acc_Y"].to_numpy()
    peaks, _ = find_peaks(
        impact_signal,
        height=10.0,
        distance=max(1, int(nominal_fs*0.6))
    )

    features = []
    for i in range(len(peaks)-1):
        s, e = int(peaks[i]), int(peaks[i+1])
        stride_ms = float(
            df["Timestamp_ms"].iloc[e] - df["Timestamp_ms"].iloc[s]
        )
        loading_frames = max(4, int((e-s)*0.20))
        loading = df.iloc[s:min(s+loading_frames,e)]
        full = df.iloc[s:e]
        if loading.empty or full.empty:
            continue

        p2p = df.iloc[max(0,s-3):min(n,s+4)]
        shin_range = float(
            p2p["Shin_Acc_Y"].max()-p2p["Shin_Acc_Y"].min()
        )
        thigh_range = float(
            p2p["Thigh_Acc_Y"].max()-p2p["Thigh_Acc_Y"].min()
        )

        peak_idx = int(loading["Shin_Acc_Y"].idxmin())
        features.append({
            "Stride_Time_ms": stride_ms,
            "Cadence_SPM": 60.0/(stride_ms/1000.0) if stride_ms > 0 else 0,
            "Load_Flexion_deg": float(loading["Knee_Flexion"].max()),
            "Load_Varus_deg": float(loading["Varus_Deviation"].max()),
            "Total_ROM_deg": float(
                full["Knee_Flexion"].max()-full["Knee_Flexion"].min()
            ),
            "Transmissibility_Tr": (
                thigh_range/shin_range if shin_range > 0 else 0
            ),
            "Rise_Time_ms": float(
                df["Timestamp_ms"].iloc[peak_idx] -
                df["Timestamp_ms"].iloc[s]
            ),
            "Load_Lat_Force_ms2": float(loading["Shin_Acc_X"].abs().max()),
            "Wobble_Velocity_degs": float(
                loading["Shin_Gyr_Z_filt"].abs().max()
            ),
            "Swing_Peak_Vel_degs": float(
                full["Thigh_Gyr_X_filt"].abs().max()
            )
        })

    f = pd.DataFrame(features)
    if f.empty:
        return f
    f["Flexion_Std_Dev"] = (
        f["Load_Flexion_deg"].rolling(3, min_periods=1).std().fillna(0)
    )
    f["Stride_Time_Std_Dev"] = (
        f["Stride_Time_ms"].rolling(3, min_periods=1).std().fillna(0)
    )
    return f


def load_integrated_gait_model():
    """Load the integrated gait model bundled inside this application."""
    import base64, io
    try:
        model_bytes = base64.b64decode(INTEGRATED_GAIT_MODEL_B64.encode("ascii"))
        obj = joblib.load(io.BytesIO(model_bytes))
        if isinstance(obj, dict) and "model" in obj:
            return obj["model"], obj.get("feature_cols", INTEGRATED_GAIT_FEATURES)
        return obj, INTEGRATED_GAIT_FEATURES
    except Exception as e:
        print("Integrated gait model load error:", e)
        return None, INTEGRATED_GAIT_FEATURES

INTEGRATED_GAIT_MODEL_B64 = "gASVaQMAAAAAAAB9lCiMBW1vZGVslIwYc2tsZWFybi5lbnNlbWJsZS5fZm9yZXN0lIwWUmFuZG9tRm9yZXN0Q2xhc3NpZmllcpSTlCmBlH2UKIwJZXN0aW1hdG9ylIwVc2tsZWFybi50cmVlLl9jbGFzc2VzlIwWRGVjaXNpb25UcmVlQ2xhc3NpZmllcpSTlCmBlH2UKIwJY3JpdGVyaW9ulIwEZ2luaZSMCHNwbGl0dGVylIwEYmVzdJSMCW1heF9kZXB0aJROjBFtaW5fc2FtcGxlc19zcGxpdJRLAowQbWluX3NhbXBsZXNfbGVhZpRLAYwYbWluX3dlaWdodF9mcmFjdGlvbl9sZWFmlEcAAAAAAAAAAIwMbWF4X2ZlYXR1cmVzlE6MDm1heF9sZWFmX25vZGVzlE6MDHJhbmRvbV9zdGF0ZZROjBVtaW5faW1wdXJpdHlfZGVjcmVhc2WURwAAAAAAAAAAjAxjbGFzc193ZWlnaHSUTowJY2NwX2FscGhhlEcAAAAAAAAAAIwNbW9ub3RvbmljX2NzdJROjBBfc2tsZWFybl92ZXJzaW9ulIwFMS44LjCUdWKMDG5fZXN0aW1hdG9yc5RLZIwQZXN0aW1hdG9yX3BhcmFtc5QoaA1oEWgSaBNoFGgVaBZoGGgXaBpoG3SUjAlib290c3RyYXCUiIwJb29iX3Njb3JllImMBm5fam9ic5ROaBdLKowHdmVyYm9zZZRLAIwKd2FybV9zdGFydJSJaBlOjAttYXhfc2FtcGxlc5ROaA1oDmgRSwpoEksCaBNLAWgURwAAAAAAAAAAaBWMBHNxcnSUaBZOaBhHAAAAAAAAAABoG05oGkcAAAAAAAAAAIwRZmVhdHVyZV9uYW1lc19pbl+UjBNqb2JsaWIubnVtcHlfcGlja2xllIwRTnVtcHlBcnJheVdyYXBwZXKUk5QpgZR9lCiMCHN1YmNsYXNzlIwFbnVtcHmUjAduZGFycmF5lJOUjAVzaGFwZZRLDIWUjAVvcmRlcpSMAUOUjAVkdHlwZZRoL4wFZHR5cGWUk5SMAk84lImIh5RSlChLA4wBfJROTk5K/////0r/////Sz90lGKMCmFsbG93X21tYXCUiYwbbnVtcHlfYXJyYXlfYWxpZ25tZW50X2J5dGVzlEsQdWKABZVsAQAAAAAAAIwWbnVtcHkuX2NvcmUubXVsdGlhcnJheZSMDF9yZWNvbnN0cnVjdJSTlIwFbnVtcHmUjAduZGFycmF5lJOUSwCFlEMBYpSHlFKUKEsBSwyFlGgDjAVkdHlwZZSTlIwCTziUiYiHlFKUKEsDjAF8lE5OTkr/////Sv////9LP3SUYoldlCiMDlN0cmlkZV9UaW1lX21zlIwLQ2FkZW5jZV9TUE2UjBBMb2FkX0ZsZXhpb25fZGVnlIwOTG9hZF9WYXJ1c19kZWeUjA1Ub3RhbF9ST01fZGVnlIwTVHJhbnNtaXNzaWJpbGl0eV9UcpSMDFJpc2VfVGltZV9tc5SMEkxvYWRfTGF0X0ZvcmNlX21zMpSMFFdvYmJsZV9WZWxvY2l0eV9kZWdzlIwTU3dpbmdfUGVha19WZWxfZGVnc5SMD0ZsZXhpb25fU3RkX0RldpSME1N0cmlkZV9UaW1lX1N0ZF9EZXaUZXSUYi6VgwAAAAAAAACMDm5fZmVhdHVyZXNfaW5flEsMjApfbl9zYW1wbGVzlEvrjApuX291dHB1dHNflEsBjAhjbGFzc2VzX5RoKymBlH2UKGguaDFoMksChZRoNGg1aDZoOIwCaTiUiYiHlFKUKEsDjAE8lE5OTkr/////Sv////9LAHSUYmg+iGg/SxB1Ygj//////////wAAAAAAAAAAAQAAAAAAAACV6AAAAAAAAACMCm5fY2xhc3Nlc1+USwKMFF9uX3NhbXBsZXNfYm9vdHN0cmFwlEvrjAplc3RpbWF0b3JflGgLjAtlc3RpbWF0b3JzX5RdlChoCimBlH2UKGgNaA5oD2gQaBFLCmgSSwJoE0sBaBRHAAAAAAAAAABoFWgnaBZOaBdKZtzhX2gYRwAAAAAAAAAAaBlOaBpHAAAAAAAAAABoG05oQEsMaEJLAWhDaCspgZR9lChoLmgxaDJLAoWUaDRoNWg2aDiMAmY4lImIh5RSlChLA2hKTk5OSv////9K/////0sAdJRiaD6IaD9LEHViDv//////////////////AAAAAAAAAAAAAAAAAADwP5WUAAAAAAAAAGhMjBZudW1weS5fY29yZS5tdWx0aWFycmF5lIwGc2NhbGFylJOUaElDCAIAAAAAAAAAlIaUUpSMDW1heF9mZWF0dXJlc1+USwOMBXRyZWVflIwSc2tsZWFybi50cmVlLl90cmVllIwEVHJlZZSTlEsMaCspgZR9lChoLmgxaDJLAYWUaDRoNWg2aEloPohoP0sQdWIC//8CAAAAAAAAAJVpAQAAAAAAAEsBh5RSlH2UKGgRSwKMCm5vZGVfY291bnSUSweMBW5vZGVzlGgrKYGUfZQoaC5oMWgySweFlGg0aDVoNmg4jANWNjSUiYiHlFKUKEsDaDxOKIwKbGVmdF9jaGlsZJSMC3JpZ2h0X2NoaWxklIwHZmVhdHVyZZSMCXRocmVzaG9sZJSMCGltcHVyaXR5lIwObl9ub2RlX3NhbXBsZXOUjBd3ZWlnaHRlZF9uX25vZGVfc2FtcGxlc5SMEm1pc3NpbmdfZ29fdG9fbGVmdJR0lH2UKGhzaDiMAmk4lImIh5RSlChLA2hKTk5OSv////9K/////0sAdJRiSwCGlGh0aH9LCIaUaHVof0sQhpRodmhYSxiGlGh3aFhLIIaUaHhof0sohpRoeWhYSzCGlGh6aDiMAnUxlImIh5RSlChLA2g8Tk5OSv////9K/////0sAdJRiSziGlHVLQEsBSxB0lGJoPohoP0sQdWIF//////8BAAAAAAAAAAQAAAAAAAAAAgAAAAAAAAAAAAAQ1bM1QOZSzVNycd8/mAAAAAAAAAAAAAAAAGBtQAEAAAAAAAAAAgAAAAAAAAADAAAAAAAAAAQAAAAAAAAAAAAAsH4VPkDAXD1sZhyeP1YAAAAAAAAAAAAAAADAYEABAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAABUAAAAAAAAAAAAAAAAgGBAAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAAgAAAAAAAAAAAAAAAAAAQAAAAAAAAAAABQAAAAAAAAAGAAAAAAAAAAgAAAAAAAAAAAAAUOKG1T/g3M4VkxOUP0IAAAAAAAAAAAAAAABAWUAAAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAABAAAAAAAAAAAAAAAAAPA/AAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAQQAAAAAAAAAAAAAAAABZQAAAAAAAAAAAlTAAAAAAAAAAjAZ2YWx1ZXOUaCspgZR9lChoLmgxaDJLB0sBSwKHlGg0aDVoNmhYaD6IaD9LEHViBv///////wnowWpax9s//AufylIc4j9nt/CrMZGOPyI9UDm7he8/AAAAAAAAAAAAAAAAAADwPwAAAAAAAPA/AAAAAAAAAACYdGoe5K7vP/vZYmX4RoQ/AAAAAAAAAAAAAAAAAADwPwAAAAAAAPA/AAAAAAAAAACVhgAAAAAAAAB1YmgcaB11YmgKKYGUfZQoaA1oDmgPaBBoEUsKaBJLAmgTSwFoFEcAAAAAAAAAAGgVaCdoFk5oF0qzPepLaBhHAAAAAAAAAABoGU5oGkcAAAAAAAAAAGgbTmhASwxoQksBaENoKymBlH2UKGguaDFoMksChZRoNGg1aDZoWGg+iGg/SxB1YhD/////////////////////AAAAAAAAAAAAAAAAAADwP5VCAAAAAAAAAGhMaFxoSUMIAgAAAAAAAACUhpRSlGhgSwNoYWhkSwxoKymBlH2UKGguaDFoMksBhZRoNGg1aDZoSWg+iGg/SxB1YgT/////AgAAAAAAAACVNgAAAAAAAABLAYeUUpR9lChoEUsEaGtLDWhsaCspgZR9lChoLmgxaDJLDYWUaDRoNWg2aHJoPohoP0sQdWII//////////8BAAAAAAAAAAgAAAAAAAAAAgAAAAAAAAAAAABgrQQ0QDAWNWSHsd8/lQAAAAAAAAAAAAAAAGBtQAEAAAAAAAAAAgAAAAAAAAADAAAAAAAAAAIAAAAAAAAAAAAAQIiiKkAAcVCTmEKnP1MAAAAAAAAAAAAAAAAgYEABAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAABFAAAAAAAAAAAAAAAAwFlAAAAAAAAAAAAEAAAAAAAAAAUAAAAAAAAACgAAAAAAAAAAAABglPbxP8i1SFBTIco/DgAAAAAAAAAAAAAAAAA6QAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAEAAAAAAAAAAAAAAAAAAEAAAAAAAAAAAAYAAAAAAAAABwAAAAAAAAAJAAAAAAAAAAAAADAdywhAIMdxHMdxtD8NAAAAAAAAAAAAAAAAADhAAQAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAADAAAAAAAAAAAAAAAAAA3QAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAEAAAAAAAAAAAAAAAAA8D8AAAAAAAAAAAkAAAAAAAAADAAAAAAAAAADAAAAAAAAAAAAAGjIlxBAEBmVfDEprD9CAAAAAAAAAAAAAAAAgFpAAAAAAAAAAAAKAAAAAAAAAAsAAAAAAAAACQAAAAAAAAAAAADgRcQCQAAAAAAAANg/AgAAAAAAAAAAAAAAAAAQQAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAEAAAAAAAAAAAAAAAAACEAAAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAABAAAAAAAAAAAAAAAAAPA/AAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAQAAAAAAAAAAAAAAAAIBZQAAAAAAAAAAAlSkAAAAAAAAAaI5oKymBlH2UKGguaDFoMksNSwFLAoeUaDRoNWg2aFhoPohoP0sQdWIN/////////////////0APVtM63tw/YPhUluKQ4T/0BX1BX9CXP9AX9AV9Qe8/AAAAAAAAAAAAAAAAAADwP57YiZ3Yib0/7MRO7MRO7D8AAAAAAADwPwAAAAAAAAAAVVVVVVVVpT+rqqqqqqruPwAAAAAAAAAAAAAAAAAA8D8AAAAAAADwPwAAAAAAAAAAV/Y5pCYY7z8iNcF4K/ucPwAAAAAAANA/AAAAAAAA6D8AAAAAAAAAAAAAAAAAAPA/AAAAAAAA8D8AAAAAAAAAAAAAAAAAAPA/AAAAAAAAAACVhgAAAAAAAAB1YmgcaB11YmgKKYGUfZQoaA1oDmgPaBBoEUsKaBJLAmgTSwFoFEcAAAAAAAAAAGgVaCdoFk5oF0pcA2JzaBhHAAAAAAAAAABoGU5oGkcAAAAAAAAAAGgbTmhASwxoQksBaENoKymBlH2UKGguaDFoMksChZRoNGg1aDZoWGg+iGg/SxB1YhD/////////////////////AAAAAAAAAAAAAAAAAADwP5VCAAAAAAAAAGhMaFxoSUMIAgAAAAAAAACUhpRSlGhgSwNoYWhkSwxoKymBlH2UKGguaDFoMksBhZRoNGg1aDZoSWg+iGg/SxB1YgT/////AgAAAAAAAACVNgAAAAAAAABLAYeUUpR9lChoEUsDaGtLC2hsaCspgZR9lChoLmgxaDJLC4WUaDRoNWg2aHJoPohoP0sQdWII//////////8BAAAAAAAAAAYAAAAAAAAAAgAAAAAAAAAAAAAQ1bM1QOZSzVNycd8/kAAAAAAAAAAAAAAAAGBtQAEAAAAAAAAAAgAAAAAAAAAFAAAAAAAAAAEAAAAAAAAAAAAAABk7QkCArboleVWeP1QAAAAAAAAAAAAAAACgYEAAAAAAAAAAAAMAAAAAAAAABAAAAAAAAAAEAAAAAAAAAAAAAHh8mjhAuB6F61G43j8DAAAAAAAAAAAAAAAAABRAAQAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAAgAAAAAAAAAAAAAAAAAIQAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAEAAAAAAAAAAAAAAAAAAEAAAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAABRAAAAAAAAAAAAAAAAAGBAAAAAAAAAAAAHAAAAAAAAAAoAAAAAAAAABwAAAAAAAAAAAAAQYQMMQMAdguZKr6M/PAAAAAAAAAAAAAAAAIBZQAAAAAAAAAAACAAAAAAAAAAJAAAAAAAAAAAAAAAAAAAAAAAAAABskUDscvuDDJXNPwgAAAAAAAAAAAAAAAAALkABAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAAHAAAAAAAAAAAAAAAAACpAAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAAQAAAAAAAAAAAAAAAAAAQAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAADQAAAAAAAAAAAAAAADAVUAAAAAAAAAAAJUpAAAAAAAAAGiOaCspgZR9lChoLmgxaDJLC0sBSwKHlGg0aDVoNmhYaD6IaD9LEHViDf////////////////8J6MFqWsfbP/wLn8pSHOI/wOwBswfMjj9N+DPhz4TvP5qZmZmZmdk/MzMzMzMz4z8AAAAAAAAAAAAAAAAAAPA/AAAAAAAA8D8AAAAAAAAAAAAAAAAAAAAAAAAAAAAA8D9fX19fX1/vPxQUFBQUFJQ/vLu7u7u76z8RERERERHBPwAAAAAAAPA/AAAAAAAAAAAAAAAAAAAAAAAAAAAAAPA/AAAAAAAA8D8AAAAAAAAAAJWGAAAAAAAAAHViaBxoHXViaAopgZR9lChoDWgOaA9oEGgRSwpoEksCaBNLAWgURwAAAAAAAAAAaBVoJ2gWTmgXSg6V9S5oGEcAAAAAAAAAAGgZTmgaRwAAAAAAAAAAaBtOaEBLDGhCSwFoQ2grKYGUfZQoaC5oMWgySwKFlGg0aDVoNmhYaD6IaD9LEHViEP////////////////////8AAAAAAAAAAAAAAAAAAPA/lUIAAAAAAAAAaExoXGhJQwgCAAAAAAAAAJSGlFKUaGBLA2hhaGRLDGgrKYGUfZQoaC5oMWgySwGFlGg0aDVoNmhJaD6IaD9LEHViBP////8CAAAAAAAAAJU2AAAAAAAAAEsBh5RSlH2UKGgRSwNoa0sLaGxoKymBlH2UKGguaDFoMksLhZRoNGg1aDZocmg+iGg/SxB1Ygj//////////wEAAAAAAAAABgAAAAAAAAACAAAAAAAAAAAAANDhzjVALpjk1yt+3j+YAAAAAAAAAAAAAAAAYG1AAQAAAAAAAAACAAAAAAAAAAMAAAAAAAAAAgAAAAAAAAAAAACgY/IqQMBbgW1UDI0/VQAAAAAAAAAAAAAAAIBhQAEAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAEYAAAAAAAAAAAAAAADAXEAAAAAAAAAAAAQAAAAAAAAABQAAAAAAAAACAAAAAAAAAAAAAJB6aitAYDJVMCqpsz8PAAAAAAAAAAAAAAAAADlAAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAAQAAAAAAAAAAAAAAAADwPwAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAA4AAAAAAAAAAAAAAAAAOEAAAAAAAAAAAAcAAAAAAAAACgAAAAAAAAACAAAAAAAAAAAAAECaIjhAEIuZG3OmtD9DAAAAAAAAAAAAAAAAwFdAAAAAAAAAAAAIAAAAAAAAAAkAAAAAAAAACAAAAAAAAAAAAABQgdHVPwAAAAAAAOA/BAAAAAAAAAAAAAAAAAAgQAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAEAAAAAAAAAAAAAAAAAEEAAAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAADAAAAAAAAAAAAAAAAABBAAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAPwAAAAAAAAAAAAAAAMBVQAAAAAAAAAAAlSkAAAAAAAAAaI5oKymBlH2UKGguaDFoMksLSwFLAoeUaDRoNWg2aFhoPohoP0sQdWIN//////////////////6FT2UpDtk/AT1YTet44z8d1EEd1EF9P1h8xVd8xe8/AAAAAAAAAAAAAAAAAADwP3sUrkfheqQ/uB6F61G47j8AAAAAAADwPwAAAAAAAAAAAAAAAAAAAAAAAAAAAADwP3Hq99wSp+4/7ViBMNKOpT8AAAAAAADgPwAAAAAAAOA/AAAAAAAAAAAAAAAAAADwPwAAAAAAAPA/AAAAAAAAAAAAAAAAAADwPwAAAAAAAAAAlYYAAAAAAAAAdWJoHGgddWJoCimBlH2UKGgNaA5oD2gQaBFLCmgSSwJoE0sBaBRHAAAAAAAAAABoFWgnaBZOaBdKavRjO2gYRwAAAAAAAAAAaBlOaBpHAAAAAAAAAABoG05oQEsMaEJLAWhDaCspgZR9lChoLmgxaDJLAoWUaDRoNWg2aFhoPohoP0sQdWIQ/////////////////////wAAAAAAAAAAAAAAAAAA8D+VQgAAAAAAAABoTGhcaElDCAIAAAAAAAAAlIaUUpRoYEsDaGFoZEsMaCspgZR9lChoLmgxaDJLAYWUaDRoNWg2aEloPohoP0sQdWIE/////wIAAAAAAAAAlTYAAAAAAAAASwGHlFKUfZQoaBFLBmhrSx1obGgrKYGUfZQoaC5oMWgySx2FlGg0aDVoNmhyaD6IaD9LEHViCP//////////AQAAAAAAAAASAAAAAAAAAAEAAAAAAAAAAAAAwJtxSkCiTiUQDe7fP5EAAAAAAAAAAAAAAABgbUABAAAAAAAAAAIAAAAAAAAABQAAAAAAAAABAAAAAAAAAAAAAAD/WENA+u/Ba5c23D9MAAAAAAAAAAAAAAAAQF9AAAAAAAAAAAADAAAAAAAAAAQAAAAAAAAAAAAAAAAAAAAAAAAAAEibQHoUrkfhetQ/DQAAAAAAAAAAAAAAAAA5QAEAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAoAAAAAAAAAAAAAAAAANEAAAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAADAAAAAAAAAAAAAAAAABRAAAAAAAAAAAAGAAAAAAAAAA8AAAAAAAAABAAAAAAAAAAAAABg76g0QOoENBE2PNU/PwAAAAAAAAAAAAAAAABZQAEAAAAAAAAABwAAAAAAAAAMAAAAAAAAAAkAAAAAAAAAAAAAACF1CEA4Npbyplq+PzQAAAAAAAAAAAAAAADAU0ABAAAAAAAAAAgAAAAAAAAACQAAAAAAAAAKAAAAAAAAAAAAAKg7SSFAgGt+WKQMnD8vAAAAAAAAAAAAAAAAAFJAAQAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAALQAAAAAAAAAAAAAAAIBRQAAAAAAAAAAACgAAAAAAAAALAAAAAAAAAAsAAAAAAAAAAAAAuPfUV0AAAAAAAADgPwIAAAAAAAAAAAAAAAAAAEAAAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAABAAAAAAAAAAAAAAAAAPA/AAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAAQAAAAAAAAAAAAAAAADwPwAAAAAAAAAADQAAAAAAAAAOAAAAAAAAAAMAAAAAAAAAAAAAcKGIIEDWh8b60FjfPwUAAAAAAAAAAAAAAAAAHEAAAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAACAAAAAAAAAAAAAAAAAAhAAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAAwAAAAAAAAAAAAAAAAAQQAAAAAAAAAAAEAAAAAAAAAARAAAAAAAAAAkAAAAAAAAAAAAAsCMMBEDOBabyTjjXPwsAAAAAAAAAAAAAAAAANUAAAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAACAAAAAAAAAAAAAAAAABRAAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAACQAAAAAAAAAAAAAAAAAwQAAAAAAAAAAAEwAAAAAAAAAcAAAAAAAAAAMAAAAAAAAAAAAAwG6yJEAcQzcDukrdP0UAAAAAAAAAAAAAAACAW0AAAAAAAAAAABQAAAAAAAAAGwAAAAAAAAAKAAAAAAAAAAAAAOAGlRxAdBgNLyoU0j8hAAAAAAAAAAAAAAAAgEdAAQAAAAAAAAAVAAAAAAAAABgAAAAAAAAAAAAAAAAAAAAAAAAAAJCRQAyyyohEmcU/HgAAAAAAAAAAAAAAAIBFQAEAAAAAAAAAFgAAAAAAAAAXAAAAAAAAAAIAAAAAAAAAAAAA0ODCOUAArbyPSpWpPxwAAAAAAAAAAAAAAACAQ0ABAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAAbAAAAAAAAAAAAAAAAAENAAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAAQAAAAAAAAAAAAAAAADwPwAAAAAAAAAAGQAAAAAAAAAaAAAAAAAAAAgAAAAAAAAAAAAAIOgq6j8AAAAAAADYPwIAAAAAAAAAAAAAAAAAEEAAAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAABAAAAAAAAAAAAAAAAAPA/AAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAAQAAAAAAAAAAAAAAAAAIQAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAMAAAAAAAAAAAAAAAAAEEAAAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAAkAAAAAAAAAAAAAAAAgE9AAAAAAAAAAACVKQAAAAAAAABojmgrKYGUfZQoaC5oMWgySx1LAUsCh5RoNGg1aDZoWGg+iGg/SxB1Yg3/////////////////FEo0cIuA3j/22uVHur/gP8uhRbbz/dQ/Gy/dJAaB5T+amZmZmZnpP5qZmZmZmck/AAAAAAAA8D8AAAAAAAAAAAAAAAAAAAAAAAAAAAAA8D/hehSuR+HKP0jhehSuR+k/aCAqHdkzsD/zu1rchPntPxzHcRzHcYw/5DiO4ziO7z8AAAAAAAAAAAAAAAAAAPA/AAAAAAAA4D8AAAAAAADgPwAAAAAAAAAAAAAAAAAA8D8AAAAAAADwPwAAAAAAAAAAkiRJkiRJ4j/btm3btm3bPwAAAAAAAAAAAAAAAAAA8D8AAAAAAADwPwAAAAAAAAAAGIZhGIZh6D+e53me53nOPwAAAAAAAAAAAAAAAAAA8D8AAAAAAADwPwAAAAAAAAAAqAR5SpCn5D+x9g1r37DWP1cQkyuIycU/6jsb9Z2N6j/0BX1BX9C3P0Ff0Bf0Be0/GqRBGqRBmj/f8i3f8i3vPwAAAAAAAAAAAAAAAAAA8D8AAAAAAADwPwAAAAAAAAAAAAAAAAAA6D8AAAAAAADQPwAAAAAAAAAAAAAAAAAA8D8AAAAAAADwPwAAAAAAAAAAAAAAAAAA8D8AAAAAAAAAAAAAAAAAAPA/AAAAAAAAAACVhgAAAAAAAAB1YmgcaB11YmgKKYGUfZQoaA1oDmgPaBBoEUsKaBJLAmgTSwFoFEcAAAAAAAAAAGgVaCdoFk5oF0pH1JlHaBhHAAAAAAAAAABoGU5oGkcAAAAAAAAAAGgbTmhASwxoQksBaENoKymBlH2UKGguaDFoMksChZRoNGg1aDZoWGg+iGg/SxB1YhD/////////////////////AAAAAAAAAAAAAAAAAADwP5VCAAAAAAAAAGhMaFxoSUMIAgAAAAAAAACUhpRSlGhgSwNoYWhkSwxoKymBlH2UKGguaDFoMksBhZRoNGg1aDZoSWg+iGg/SxB1YgT/////AgAAAAAAAACVNgAAAAAAAABLAYeUUpR9lChoEUsGaGtLG2hsaCspgZR9lChoLmgxaDJLG4WUaDRoNWg2aHJoPohoP0sQdWII//////////8BAAAAAAAAAA4AAAAAAAAAAQAAAAAAAAAAAAAAL/FKQGoNy42kBt8/kAAAAAAAAAAAAAAAAGBtQAEAAAAAAAAAAgAAAAAAAAAFAAAAAAAAAAUAAAAAAAAAAAAA8NjD3T/Ap+kYDl3bP2AAAAAAAAAAAAAAAABgY0AAAAAAAAAAAAMAAAAAAAAABAAAAAAAAAAJAAAAAAAAAAAAAECdGQdATnCTttn83z8fAAAAAAAAAAAAAAAAgElAAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAADgAAAAAAAAAAAAAAAAA6QAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAABEAAAAAAAAAAAAAAAAAOUAAAAAAAAAAAAYAAAAAAAAADQAAAAAAAAAKAAAAAAAAAAAAACh+jyBAYFm9Sx4M1j9BAAAAAAAAAAAAAAAAAFpAAQAAAAAAAAAHAAAAAAAAAAwAAAAAAAAAAgAAAAAAAAAAAABglQs0QGZHa7pUFdA/OgAAAAAAAAAAAAAAAMBXQAEAAAAAAAAACAAAAAAAAAALAAAAAAAAAAEAAAAAAAAAAAAA0NyqRkCA+fqQyKuYPzEAAAAAAAAAAAAAAACAVEAAAAAAAAAAAAkAAAAAAAAACgAAAAAAAAAEAAAAAAAAAAAAACBxNjxAQDTWh8b6wD8LAAAAAAAAAAAAAAAAACxAAQAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAACgAAAAAAAAAAAAAAAAAqQAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAEAAAAAAAAAAAAAAAAA8D8AAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAAmAAAAAAAAAAAAAAAAAFFAAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAACQAAAAAAAAAAAAAAAAAqQAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAcAAAAAAAAAAAAAAAAAIkAAAAAAAAAAAA8AAAAAAAAAFAAAAAAAAAAAAAAAAAAAAAAAAAAAtItA4noUrkdh3j8wAAAAAAAAAAAAAAAAAFRAAAAAAAAAAAAQAAAAAAAAABEAAAAAAAAAAQAAAAAAAAAAAAAw3WJTQPBMUdgxCc0/DAAAAAAAAAAAAAAAAAA3QAEAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAgAAAAAAAAAAAAAAAAAMEAAAAAAAAAAABIAAAAAAAAAEwAAAAAAAAACAAAAAAAAAAAAAOi9iTVA1ofG+tBY3z8EAAAAAAAAAAAAAAAAABxAAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAAgAAAAAAAAAAAAAAAAAQQAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAIAAAAAAAAAAAAAAAAACEAAAAAAAAAAABUAAAAAAAAAFgAAAAAAAAAJAAAAAAAAAAAAAJBKcAZARp10uEvv0z8kAAAAAAAAAAAAAAAAgExAAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAABgAAAAAAAAAAAAAAAAAiQAAAAAAAAAAAFwAAAAAAAAAaAAAAAAAAAAoAAAAAAAAAAAAA0AV2CEAgx3Ecx3G0Px4AAAAAAAAAAAAAAAAASEAAAAAAAAAAABgAAAAAAAAAGQAAAAAAAAADAAAAAAAAAAAAAEAIZxpAAAAAAAAA4D8DAAAAAAAAAAAAAAAAABBAAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAAQAAAAAAAAAAAAAAAAAAQAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAIAAAAAAAAAAAAAAAAAAEAAAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAAbAAAAAAAAAAAAAAAAAEZAAAAAAAAAAACVKQAAAAAAAABojmgrKYGUfZQoaC5oMWgySxtLAUsCh5RoNGg1aDZoWGg+iGg/SxB1Yg3/////////////////A7cI6MFq2j9+pPsLn8riP9ITHD3B0dM/F/ZxYR8X5j9fX19fX1/fP1BQUFBQUOA/AAAAAAAAAAAAAAAAAADwPwAAAAAAAPA/AAAAAAAAAADsxE7sxE7MP8VO7MRO7Og/zy1x6vfcwj+MtGMFwkjrP/oYnI/B+Yg/nI/B+Ric7z+SJEmSJEmyP27btm3btu0/AAAAAAAAAAAAAAAAAADwPwAAAAAAAPA/AAAAAAAAAAAAAAAAAAAAAAAAAAAAAPA/AAAAAAAA8D8AAAAAAAAAAAAAAAAAAPA/AAAAAAAAAACamZmZmZnjP83MzMzMzNg/C1nIQhaywD+96U1vetPrPwAAAAAAAAAAAAAAAAAA8D/btm3btm3bP5IkSZIkSeI/AAAAAAAAAAAAAAAAAADwPwAAAAAAAPA/AAAAAAAAAAAxncV0FtPpPzqL6Syms8g/AAAAAAAAAAAAAAAAAADwP6uqqqqqqu4/VVVVVVVVpT8AAAAAAADgPwAAAAAAAOA/AAAAAAAAAAAAAAAAAADwPwAAAAAAAPA/AAAAAAAAAAAAAAAAAADwPwAAAAAAAAAAlYYAAAAAAAAAdWJoHGgddWJoCimBlH2UKGgNaA5oD2gQaBFLCmgSSwJoE0sBaBRHAAAAAAAAAABoFWgnaBZOaBdKvK5BGWgYRwAAAAAAAAAAaBlOaBpHAAAAAAAAAABoG05oQEsMaEJLAWhDaCspgZR9lChoLmgxaDJLAoWUaDRoNWg2aFhoPohoP0sQdWIQ/////////////////////wAAAAAAAAAAAAAAAAAA8D+VQgAAAAAAAABoTGhcaElDCAIAAAAAAAAAlIaUUpRoYEsDaGFoZEsMaCspgZR9lChoLmgxaDJLAYWUaDRoNWg2aEloPohoP0sQdWIE/////wIAAAAAAAAAlTYAAAAAAAAASwGHlFKUfZQoaBFLAmhrSwVobGgrKYGUfZQoaC5oMWgySwWFlGg0aDVoNmhyaD6IaD9LEHViCP//////////AQAAAAAAAAAEAAAAAAAAAAIAAAAAAAAAAAAAAAHENEAmCSNKP4PfP48AAAAAAAAAAAAAAABgbUABAAAAAAAAAAIAAAAAAAAAAwAAAAAAAAALAAAAAAAAAAAAAMB4CQJAwFw9bGYcnj9UAAAAAAAAAAAAAAAAwGBAAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAAQAAAAAAAAAAAAAAAAAAQAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAFMAAAAAAAAAAAAAAACAYEAAAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAA7AAAAAAAAAAAAAAAAQFlAAAAAAAAAAACVKQAAAAAAAABojmgrKYGUfZQoaC5oMWgySwVLAUsCh5RoNGg1aDZoWGg+iGg/SxB1Yg3/////////////////1/HmhBIN3D8Vh4y9dvnhP2e38KsxkY4/Ij1QObuF7z8AAAAAAADwPwAAAAAAAAAAAAAAAAAAAAAAAAAAAADwPwAAAAAAAPA/AAAAAAAAAACVhgAAAAAAAAB1YmgcaB11YmgKKYGUfZQoaA1oDmgPaBBoEUsKaBJLAmgTSwFoFEcAAAAAAAAAAGgVaCdoFk5oF0oULMsYaBhHAAAAAAAAAABoGU5oGkcAAAAAAAAAAGgbTmhASwxoQksBaENoKymBlH2UKGguaDFoMksChZRoNGg1aDZoWGg+iGg/SxB1YhD/////////////////////AAAAAAAAAAAAAAAAAADwP5VCAAAAAAAAAGhMaFxoSUMIAgAAAAAAAACUhpRSlGhgSwNoYWhkSwxoKymBlH2UKGguaDFoMksBhZRoNGg1aDZoSWg+iGg/SxB1YgT/////AgAAAAAAAACVNgAAAAAAAABLAYeUUpR9lChoEUsDaGtLB2hsaCspgZR9lChoLmgxaDJLB4WUaDRoNWg2aHJoPohoP0sQdWII//////////8BAAAAAAAAAAYAAAAAAAAAAgAAAAAAAAAAAABglQs0QKJOJRAN7t8/mQAAAAAAAAAAAAAAAGBtQAEAAAAAAAAAAgAAAAAAAAADAAAAAAAAAAsAAAAAAAAAAAAAwHgJAkBA0m70MR+gP08AAAAAAAAAAAAAAABAX0AAAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAABAAAAAAAAAAAAAAAAAPA/AAAAAAAAAAAEAAAAAAAAAAUAAAAAAAAABAAAAAAAAAAAAADg0BA9QGBv3v0HYpA/TgAAAAAAAAAAAAAAAABfQAEAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAE0AAAAAAAAAAAAAAADAXkAAAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAABAAAAAAAAAAAAAAAAAPA/AAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAASgAAAAAAAAAAAAAAAIBbQAAAAAAAAAAAlSkAAAAAAAAAaI5oKymBlH2UKGguaDFoMksHSwFLAoeUaDRoNWg2aFhoPohoP0sQdWIN/////////////////xRKNHCLgN4/9trlR7q/4D/8qfHSTWKQP7ByaJHtfO8/AAAAAAAA8D8AAAAAAAAAAIQQQgghhIA/vvfee++97z8AAAAAAAAAAAAAAAAAAPA/AAAAAAAA8D8AAAAAAAAAAAAAAAAAAPA/AAAAAAAAAACVhgAAAAAAAAB1YmgcaB11YmgKKYGUfZQoaA1oDmgPaBBoEUsKaBJLAmgTSwFoFEcAAAAAAAAAAGgVaCdoFk5oF0pm1vAnaBhHAAAAAAAAAABoGU5oGkcAAAAAAAAAAGgbTmhASwxoQksBaENoKymBlH2UKGguaDFoMksChZRoNGg1aDZoWGg+iGg/SxB1YhD/////////////////////AAAAAAAAAAAAAAAAAADwP5VCAAAAAAAAAGhMaFxoSUMIAgAAAAAAAACUhpRSlGhgSwNoYWhkSwxoKymBlH2UKGguaDFoMksBhZRoNGg1aDZoSWg+iGg/SxB1YgT/////AgAAAAAAAACVNgAAAAAAAABLAYeUUpR9lChoEUsFaGtLDWhsaCspgZR9lChoLmgxaDJLDYWUaDRoNWg2aHJoPohoP0sQdWII//////////8BAAAAAAAAAAoAAAAAAAAACAAAAAAAAAAAAADg8j7nP0ac0OaA6dw/lQAAAAAAAAAAAAAAAGBtQAEAAAAAAAAAAgAAAAAAAAAJAAAAAAAAAAIAAAAAAAAAAAAAoNOKNkCmwsT7kdPUP08AAAAAAAAAAAAAAACAYEABAAAAAAAAAAMAAAAAAAAACAAAAAAAAAAHAAAAAAAAAAAAAECkXyRAgHLuGE3Ioj8+AAAAAAAAAAAAAAAAwFpAAAAAAAAAAAAEAAAAAAAAAAcAAAAAAAAAAQAAAAAAAAAAAACA18dGQEA5R+SDC7Q/HQAAAAAAAAAAAAAAAIBIQAAAAAAAAAAABQAAAAAAAAAGAAAAAAAAAAkAAAAAAAAAAAAAwOdGAUAcx3Ecx3HcPwMAAAAAAAAAAAAAAAAACEAAAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAABAAAAAAAAAAAAAAAAAPA/AAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAAgAAAAAAAAAAAAAAAAAAQAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAABoAAAAAAAAAAAAAAAAAR0AAAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAAhAAAAAAAAAAAAAAAAAE1AAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAEQAAAAAAAAAAAAAAAAA5QAAAAAAAAAAACwAAAAAAAAAMAAAAAAAAAAIAAAAAAAAAAAAAiEF3MkASwS8VsuzfP0YAAAAAAAAAAAAAAADAWUAAAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAAeAAAAAAAAAAAAAAAAgEhAAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAKAAAAAAAAAAAAAAAAABLQAAAAAAAAAAAlSkAAAAAAAAAaI5oKymBlH2UKGguaDFoMksNSwFLAoeUaDRoNWg2aFhoPohoP0sQdWIN/////////////////yUauEVAD9Y/7fIj3V/45D8vuuiiiy7KP3TRRRdddOk/vxArSuMjkz96p67l4GbvPzkFL6fg5aQ/rA+N9aGx7j9VVVVVVVXlP1VVVVVVVdU/AAAAAAAAAAAAAAAAAADwPwAAAAAAAPA/AAAAAAAAAAAAAAAAAAAAAAAAAAAAAPA/AAAAAAAAAAAAAAAAAADwPwAAAAAAAPA/AAAAAAAAAACa7mC/1cbgP8wiPoFUct4/AAAAAAAAAAAAAAAAAADwPwAAAAAAAPA/AAAAAAAAAACVhgAAAAAAAAB1YmgcaB11YmgKKYGUfZQoaA1oDmgPaBBoEUsKaBJLAmgTSwFoFEcAAAAAAAAAAGgVaCdoFk5oF0p5GCJyaBhHAAAAAAAAAABoGU5oGkcAAAAAAAAAAGgbTmhASwxoQksBaENoKymBlH2UKGguaDFoMksChZRoNGg1aDZoWGg+iGg/SxB1YhD/////////////////////AAAAAAAAAAAAAAAAAADwP5VCAAAAAAAAAGhMaFxoSUMIAgAAAAAAAACUhpRSlGhgSwNoYWhkSwxoKymBlH2UKGguaDFoMksBhZRoNGg1aDZoSWg+iGg/SxB1YgT/////AgAAAAAAAACVNgAAAAAAAABLAYeUUpR9lChoEUsEaGtLCWhsaCspgZR9lChoLmgxaDJLCYWUaDRoNWg2aHJoPohoP0sQdWII//////////8BAAAAAAAAAAIAAAAAAAAACQAAAAAAAAAAAABwZYYHQCYJI0o/g98/kgAAAAAAAAAAAAAAAGBtQAEAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAE0AAAAAAAAAAAAAAABAX0AAAAAAAAAAAAMAAAAAAAAACAAAAAAAAAAEAAAAAAAAAAAAALAEmy9A+G/FcyiCvj9FAAAAAAAAAAAAAAAAgFtAAAAAAAAAAAAEAAAAAAAAAAUAAAAAAAAACwAAAAAAAAAAAAAA+GkrQB6F61G4Ht0/DwAAAAAAAAAAAAAAAAA0QAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAEAAAAAAAAAAAAAAAAACEAAAAAAAAAAAAYAAAAAAAAABwAAAAAAAAACAAAAAAAAAAAAAKhXLTJAvMva6fgH1z8OAAAAAAAAAAAAAAAAADFAAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAABAAAAAAAAAAAAAAAAAAQQAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAoAAAAAAAAAAAAAAAAAKkAAAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAA2AAAAAAAAAAAAAAAAgFZAAAAAAAAAAACVKQAAAAAAAABojmgrKYGUfZQoaC5oMWgySwlLAUsCh5RoNGg1aDZoWGg+iGg/SxB1Yg3/////////////////1/HmhBIN3D8Vh4y9dvnhPwAAAAAAAAAAAAAAAAAA8D/3DWvfsPbtP0qQpwR5SrA/zczMzMzM5D9mZmZmZmbWPwAAAAAAAAAAAAAAAAAA8D94eHh4eHjoPx4eHh4eHs4/AAAAAAAAAAAAAAAAAADwPwAAAAAAAPA/AAAAAAAAAAAAAAAAAADwPwAAAAAAAAAAlYYAAAAAAAAAdWJoHGgddWJoCimBlH2UKGgNaA5oD2gQaBFLCmgSSwJoE0sBaBRHAAAAAAAAAABoFWgnaBZOaBdK0kHvJ2gYRwAAAAAAAAAAaBlOaBpHAAAAAAAAAABoG05oQEsMaEJLAWhDaCspgZR9lChoLmgxaDJLAoWUaDRoNWg2aFhoPohoP0sQdWIQ/////////////////////wAAAAAAAAAAAAAAAAAA8D+VQgAAAAAAAABoTGhcaElDCAIAAAAAAAAAlIaUUpRoYEsDaGFoZEsMaCspgZR9lChoLmgxaDJLAYWUaDRoNWg2aEloPohoP0sQdWIE/////wIAAAAAAAAAlTYAAAAAAAAASwGHlFKUfZQoaBFLBmhrSxFobGgrKYGUfZQoaC5oMWgySxGFlGg0aDVoNmhyaD6IaD9LEHViCP//////////AQAAAAAAAAAOAAAAAAAAAAAAAAAAAAAAAAAAAACQl0AmCSNKP4PfP5gAAAAAAAAAAAAAAABgbUABAAAAAAAAAAIAAAAAAAAABQAAAAAAAAAJAAAAAAAAAAAAADCuwwZAHHqDSH2F3j+KAAAAAAAAAAAAAAAAwGpAAQAAAAAAAAADAAAAAAAAAAQAAAAAAAAACwAAAAAAAAAAAAAgtm4fQAC7iSsmyZA/TAAAAAAAAAAAAAAAAEBeQAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAEAAAAAAAAAAAAAAAAA8D8AAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAABLAAAAAAAAAAAAAAAAAF5AAAAAAAAAAAAGAAAAAAAAAA0AAAAAAAAAAwAAAAAAAAAAAADQWtUlQLzIcgonkcg/PgAAAAAAAAAAAAAAAEBXQAAAAAAAAAAABwAAAAAAAAAMAAAAAAAAAAgAAAAAAAAAAAAA0L805j9YHxrrQ2PdPxIAAAAAAAAAAAAAAAAAPEABAAAAAAAAAAgAAAAAAAAACQAAAAAAAAAKAAAAAAAAAAAAAKAhgA9AAAAAAAAA4D8NAAAAAAAAAAAAAAAAADRAAQAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAACAAAAAAAAAAAAAAAAAAgQAAAAAAAAAAACgAAAAAAAAALAAAAAAAAAAcAAAAAAAAAAAAAKNJzQEByHMdxHMfRPwUAAAAAAAAAAAAAAAAAKEABAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAAEAAAAAAAAAAAAAAAAACRAAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAAQAAAAAAAAAAAAAAAAAAQAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAUAAAAAAAAAAAAAAAAAIEAAAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAAsAAAAAAAAAAAAAAAAQFBAAAAAAAAAAAAPAAAAAAAAABAAAAAAAAAABAAAAAAAAAAAAAAYo64wQISF6swXD8Y/DgAAAAAAAAAAAAAAAAA1QAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAIAAAAAAAAAAAAAAAAAAEAAAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAAMAAAAAAAAAAAAAAAAADNAAAAAAAAAAACVKQAAAAAAAABojmgrKYGUfZQoaC5oMWgySxFLAUsCh5RoNGg1aDZoWGg+iGg/SxB1Yg3/////////////////1/HmhBIN3D8Vh4y9dvnhP/uFWFEaH9k/Ar1T13Jw4z+QnOZr9eyAP45lUCpMvO8/AAAAAAAA8D8AAAAAAAAAAAAAAAAAAAAAAAAAAAAA8D+PPPLII4/sP4cbbrjhhrs/JUmSJEmS5D+3bdu2bdvWPwAAAAAAAOA/AAAAAAAA4D8AAAAAAAAAAAAAAAAAAPA/q6qqqqqq6j9VVVVVVVXFPwAAAAAAAPA/AAAAAAAAAAAAAAAAAAAAAAAAAAAAAPA/AAAAAAAA8D8AAAAAAAAAAAAAAAAAAPA/AAAAAAAAAAA9z/M8z/PsPxiGYRiGYbg/AAAAAAAAAAAAAAAAAADwPwAAAAAAAPA/AAAAAAAAAACVhgAAAAAAAAB1YmgcaB11YmgKKYGUfZQoaA1oDmgPaBBoEUsKaBJLAmgTSwFoFEcAAAAAAAAAAGgVaCdoFk5oF0rW9JcZaBhHAAAAAAAAAABoGU5oGkcAAAAAAAAAAGgbTmhASwxoQksBaENoKymBlH2UKGguaDFoMksChZRoNGg1aDZoWGg+iGg/SxB1YhD/////////////////////AAAAAAAAAAAAAAAAAADwP5VCAAAAAAAAAGhMaFxoSUMIAgAAAAAAAACUhpRSlGhgSwNoYWhkSwxoKymBlH2UKGguaDFoMksBhZRoNGg1aDZoSWg+iGg/SxB1YgT/////AgAAAAAAAACVNgAAAAAAAABLAYeUUpR9lChoEUsHaGtLLWhsaCspgZR9lChoLmgxaDJLLYWUaDRoNWg2aHJoPohoP0sQdWII//////////8BAAAAAAAAAA4AAAAAAAAACAAAAAAAAAAAAADA1FXiP/A4Nkfu5t8/lQAAAAAAAAAAAAAAAGBtQAAAAAAAAAAAAgAAAAAAAAAJAAAAAAAAAAEAAAAAAAAAAAAAEM/hSkAkXbbJPEPUPy8AAAAAAAAAAAAAAADAUUABAAAAAAAAAAMAAAAAAAAACAAAAAAAAAADAAAAAAAAAAAAABC9lRRA0AWm8k44tz8cAAAAAAAAAAAAAAAAAEVAAAAAAAAAAAAEAAAAAAAAAAcAAAAAAAAACgAAAAAAAAAAAABwD1cdQODp1vywSMk/CwAAAAAAAAAAAAAAAAAyQAEAAAAAAAAABQAAAAAAAAAGAAAAAAAAAAMAAAAAAAAAAAAAoNrAE0CISQ3RlFi8PwoAAAAAAAAAAAAAAAAAMUABAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAAJAAAAAAAAAAAAAAAAADBAAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAAQAAAAAAAAAAAAAAAADwPwAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAEAAAAAAAAAAAAAAAAA8D8AAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAARAAAAAAAAAAAAAAAAADhAAAAAAAAAAAAKAAAAAAAAAAsAAAAAAAAABAAAAAAAAAAAAADwUkIpQJZmN/p6DN8/EwAAAAAAAAAAAAAAAAA9QAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAgAAAAAAAAAAAAAAAAALkAAAAAAAAAAAAwAAAAAAAAADQAAAAAAAAAJAAAAAAAAAAAAAICSiQVA2IfG+tBYzz8LAAAAAAAAAAAAAAAAACxAAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAAgAAAAAAAAAAAAAAAAAAQAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAkAAAAAAAAAAAAAAAAAKEAAAAAAAAAAAA8AAAAAAAAALAAAAAAAAAAHAAAAAAAAAAAAAPCwuDhALI3RoODt3j9mAAAAAAAAAAAAAAAAgGRAAQAAAAAAAAAQAAAAAAAAAB8AAAAAAAAABQAAAAAAAAAAAAAQzbrmP4xEeKQEOd4/XwAAAAAAAAAAAAAAAKBjQAEAAAAAAAAAEQAAAAAAAAAaAAAAAAAAAAoAAAAAAAAAAAAAIMVjFUDcu5p5WDfWPzIAAAAAAAAAAAAAAABAVUAAAAAAAAAAABIAAAAAAAAAFwAAAAAAAAALAAAAAAAAAAAAALgUEnBAAAAAAACA3z8SAAAAAAAAAAAAAAAAAEBAAQAAAAAAAAATAAAAAAAAABQAAAAAAAAACAAAAAAAAAAAAADg6pnmP87nESs3rtg/DgAAAAAAAAAAAAAAAAA3QAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAcAAAAAAAAAAAAAAAAAKkAAAAAAAAAAABUAAAAAAAAAFgAAAAAAAAAIAAAAAAAAAAAAAGDLHPo/uB6F61G43j8HAAAAAAAAAAAAAAAAACRAAQAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAABQAAAAAAAAAAAAAAAAAYQAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAIAAAAAAAAAAAAAAAAAEEAAAAAAAAAAABgAAAAAAAAAGQAAAAAAAAACAAAAAAAAAAAAAMg8EzVA4OnW/LBIyT8EAAAAAAAAAAAAAAAAACJAAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAAQAAAAAAAAAAAAAAAADwPwAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAMAAAAAAAAAAAAAAAAAIEAAAAAAAAAAABsAAAAAAAAAHgAAAAAAAAAEAAAAAAAAAAAAAED8iidA0E80Usr0oj8gAAAAAAAAAAAAAAAAgEpAAAAAAAAAAAAcAAAAAAAAAB0AAAAAAAAACAAAAAAAAAAAAABgXufiP3oUrkfhetQ/AgAAAAAAAAAAAAAAAAAUQAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAEAAAAAAAAAAAAAAAAAEEAAAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAABAAAAAAAAAAAAAAAAAPA/AAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAHgAAAAAAAAAAAAAAAABIQAAAAAAAAAAAIAAAAAAAAAAnAAAAAAAAAAsAAAAAAAAAAAAAkCQ8ZEDKwNOt+WHfPy0AAAAAAAAAAAAAAAAAUkAAAAAAAAAAACEAAAAAAAAAIgAAAAAAAAAJAAAAAAAAAAAAAFDc7gdAqiGaEosD3D8VAAAAAAAAAAAAAAAAAEFAAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAABQAAAAAAAAAAAAAAAAAkQAAAAAAAAAAAIwAAAAAAAAAmAAAAAAAAAAQAAAAAAAAAAAAAwHTCL0Agx3Ecx3G0PxAAAAAAAAAAAAAAAAAAOEAAAAAAAAAAACQAAAAAAAAAJQAAAAAAAAADAAAAAAAAAAAAAOj+yCVAAAAAAAAA4D8CAAAAAAAAAAAAAAAAAABAAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAAQAAAAAAAAAAAAAAAADwPwAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAEAAAAAAAAAAAAAAAAA8D8AAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAAOAAAAAAAAAAAAAAAAADZAAAAAAAAAAAAoAAAAAAAAACsAAAAAAAAAAwAAAAAAAAAAAABgcaYuQJro+Hk0RtU/GAAAAAAAAAAAAAAAAABDQAEAAAAAAAAAKQAAAAAAAAAqAAAAAAAAAAIAAAAAAAAAAAAAEAO3NUCwF2e9efevPxMAAAAAAAAAAAAAAAAAP0ABAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAASAAAAAAAAAAAAAAAAAD5AAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAAQAAAAAAAAAAAAAAAADwPwAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAUAAAAAAAAAAAAAAAAAHEAAAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAAHAAAAAAAAAAAAAAAAABxAAAAAAAAAAACVKQAAAAAAAABojmgrKYGUfZQoaC5oMWgySy1LAUsCh5RoNGg1aDZoWGg+iGg/SxB1Yg3/////////////////RkAPVtM63j/dX/hUluLgP6kn47dLPck/FjYHEq2w6T8YhmEYhmGoP57neZ7nee4/HMdxHMdxvD8cx3Ecx3HsPx4eHh4eHq4/Hh4eHh4e7j8AAAAAAAAAAAAAAAAAAPA/AAAAAAAA8D8AAAAAAAAAAAAAAAAAAPA/AAAAAAAAAAAAAAAAAAAAAAAAAAAAAPA/YbmnEZZ72j9PIyz3NMLiPwAAAAAAAAAAAAAAAAAA8D/btm3btm3rP5IkSZIkScI/AAAAAAAAAAAAAAAAAADwPwAAAAAAAPA/AAAAAAAAAADtStSuRO3iPyVqV6J2Jdo/16wOo0zF4z9SpuK5ZnXYP9nY2NjY2Og/nZycnJyczD8AAAAAAADcPwAAAAAAAOI/C1nIQhay0D9605ve9KbnPwAAAAAAAAAAAAAAAAAA8D8zMzMzMzPjP5qZmZmZmdk/AAAAAAAA8D8AAAAAAAAAAAAAAAAAAAAAAAAAAAAA8D8cx3Ecx3HsPxzHcRzHcbw/AAAAAAAAAAAAAAAAAADwPwAAAAAAAPA/AAAAAAAAAAA6pCYYb2XvP8F4K/scUpM/mpmZmZmZ6T+amZmZmZnJPwAAAAAAAPA/AAAAAAAAAAAAAAAAAAAAAAAAAAAAAPA/AAAAAAAA8D8AAAAAAAAAAOQ4juM4jts/juM4juM44j+mpaWlpaXlP7W0tLS0tNQ/AAAAAAAAAAAAAAAAAADwP6uqqqqqqu4/VVVVVVVVpT8AAAAAAADgPwAAAAAAAOA/AAAAAAAAAAAAAAAAAADwPwAAAAAAAPA/AAAAAAAAAAAAAAAAAADwPwAAAAAAAAAAKK+hvIbyyj82lNdQXkPpP4QQQgghhKA/+N5777337j8AAAAAAAAAAAAAAAAAAPA/AAAAAAAA8D8AAAAAAAAAAAAAAAAAAPA/AAAAAAAAAAAAAAAAAAAAAAAAAAAAAPA/lYYAAAAAAAAAdWJoHGgddWJoCimBlH2UKGgNaA5oD2gQaBFLCmgSSwJoE0sBaBRHAAAAAAAAAABoFWgnaBZOaBdKSpHeDmgYRwAAAAAAAAAAaBlOaBpHAAAAAAAAAABoG05oQEsMaEJLAWhDaCspgZR9lChoLmgxaDJLAoWUaDRoNWg2aFhoPohoP0sQdWIQ/////////////////////wAAAAAAAAAAAAAAAAAA8D+VQgAAAAAAAABoTGhcaElDCAIAAAAAAAAAlIaUUpRoYEsDaGFoZEsMaCspgZR9lChoLmgxaDJLAYWUaDRoNWg2aEloPohoP0sQdWIE/////wIAAAAAAAAAlTYAAAAAAAAASwGHlFKUfZQoaBFLAWhrSwNobGgrKYGUfZQoaC5oMWgySwOFlGg0aDVoNmhyaD6IaD9LEHViCP//////////AQAAAAAAAAACAAAAAAAAAAIAAAAAAAAAAAAAYJULNEBy5lB03JPfP44AAAAAAAAAAAAAAABgbUABAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAABSAAAAAAAAAAAAAAAAYGBAAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAPAAAAAAAAAAAAAAAAABaQAAAAAAAAAAAlSkAAAAAAAAAaI5oKymBlH2UKGguaDFoMksDSwFLAoeUaDRoNWg2aFhoPohoP0sQdWIN/////////////////6T7C5/KUtw/LgJ6sJrW4T8AAAAAAAAAAAAAAAAAAPA/AAAAAAAA8D8AAAAAAAAAAJWGAAAAAAAAAHViaBxoHXViaAopgZR9lChoDWgOaA9oEGgRSwpoEksCaBNLAWgURwAAAAAAAAAAaBVoJ2gWTmgXSspVkXVoGEcAAAAAAAAAAGgZTmgaRwAAAAAAAAAAaBtOaEBLDGhCSwFoQ2grKYGUfZQoaC5oMWgySwKFlGg0aDVoNmhYaD6IaD9LEHViEP////////////////////8AAAAAAAAAAAAAAAAAAPA/lUIAAAAAAAAAaExoXGhJQwgCAAAAAAAAAJSGlFKUaGBLA2hhaGRLDGgrKYGUfZQoaC5oMWgySwGFlGg0aDVoNmhJaD6IaD9LEHViBP////8CAAAAAAAAAJU2AAAAAAAAAEsBh5RSlH2UKGgRSwhoa0sjaGxoKymBlH2UKGguaDFoMksjhZRoNGg1aDZocmg+iGg/SxB1Ygj//////////wEAAAAAAAAAIAAAAAAAAAAKAAAAAAAAAAAAAFDgOxlALu+LPbv43z+SAAAAAAAAAAAAAAAAYG1AAQAAAAAAAAACAAAAAAAAAA0AAAAAAAAAAQAAAAAAAAAAAACwpm5KQGC6230z49s/ZwAAAAAAAAAAAAAAAOBjQAEAAAAAAAAAAwAAAAAAAAAEAAAAAAAAAAQAAAAAAAAAAAAA8MzbMEActYx83ALPPzUAAAAAAAAAAAAAAACAU0ABAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAAnAAAAAAAAAAAAAAAAAE5AAAAAAAAAAAAFAAAAAAAAAAwAAAAAAAAAAwAAAAAAAAAAAADgTx4mQGKRMvB0a94/DgAAAAAAAAAAAAAAAAAyQAEAAAAAAAAABgAAAAAAAAAHAAAAAAAAAAAAAAAAAAAAAAAAAAB8lED8kdN8rZ7dPwgAAAAAAAAAAAAAAAAAJkAAAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAAEAAAAAAAAAAAAAAAAABhAAAAAAAAAAAAIAAAAAAAAAAsAAAAAAAAAAAAAAAAAAAAAAAAAAFKYQHoUrkfhetQ/BAAAAAAAAAAAAAAAAAAUQAAAAAAAAAAACQAAAAAAAAAKAAAAAAAAAAcAAAAAAAAAAAAA8IMeG0AAAAAAAADgPwIAAAAAAAAAAAAAAAAAAEAAAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAABAAAAAAAAAAAAAAAAAPA/AAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAAQAAAAAAAAAAAAAAAADwPwAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAIAAAAAAAAAAAAAAAAACEAAAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAAGAAAAAAAAAAAAAAAAABxAAAAAAAAAAAAOAAAAAAAAABkAAAAAAAAACQAAAAAAAAAAAACg7nYIQLhKZVzA/t8/MgAAAAAAAAAAAAAAAEBUQAAAAAAAAAAADwAAAAAAAAAYAAAAAAAAAAYAAAAAAAAAAAAAAAAARUC49o9IG9nKPxkAAAAAAAAAAAAAAAAARUABAAAAAAAAABAAAAAAAAAAEQAAAAAAAAAIAAAAAAAAAAAAANCKiNo/yByTmvmJxj8YAAAAAAAAAAAAAAAAgERAAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAAQAAAAAAAAAAAAAAAAAAQAAAAAAAAAAAEgAAAAAAAAAXAAAAAAAAAAMAAAAAAAAAAAAAgNvZNEDwtTcF8ei4PxcAAAAAAAAAAAAAAACAQ0ABAAAAAAAAABMAAAAAAAAAFAAAAAAAAAAKAAAAAAAAAAAAAABashhAUJZMdPw8qj8WAAAAAAAAAAAAAAAAAENAAQAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAFAAAAAAAAAAAAAAAAABCQAAAAAAAAAAAFQAAAAAAAAAWAAAAAAAAAAkAAAAAAAAAAAAAUPiQA0AAAAAAAADgPwIAAAAAAAAAAAAAAAAAAEAAAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAABAAAAAAAAAAAAAAAAAPA/AAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAAQAAAAAAAAAAAAAAAADwPwAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAEAAAAAAAAAAAAAAAAA8D8AAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAABAAAAAAAAAAAAAAAAAPA/AAAAAAAAAAAaAAAAAAAAABsAAAAAAAAAAwAAAAAAAAAAAADIeccSQMjHLfA9kMc/GQAAAAAAAAAAAAAAAIBDQAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAMAAAAAAAAAAAAAAAAACEAAAAAAAAAAABwAAAAAAAAAHQAAAAAAAAAAAAAAAAAAAAAAAAAAZpFA0A+LlIGnqz8WAAAAAAAAAAAAAAAAAEJAAQAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAEgAAAAAAAAAAAAAAAAA8QAAAAAAAAAAAHgAAAAAAAAAfAAAAAAAAAAIAAAAAAAAAAAAAwFrNNEAAAAAAAADMPwQAAAAAAAAAAAAAAAAAIEAAAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAABAAAAAAAAAAAAAAAAAPA/AAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAAwAAAAAAAAAAAAAAAAAcQAAAAAAAAAAAIQAAAAAAAAAiAAAAAAAAAAIAAAAAAAAAAAAAMJQhKECIy7nqbZ3CPysAAAAAAAAAAAAAAAAAU0AAAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAAEAAAAAAAAAAAAAAAAABhAAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAJwAAAAAAAAAAAAAAAIBRQAAAAAAAAAAAlSkAAAAAAAAAaI5oKymBlH2UKGguaDFoMksjSwFLAoeUaDRoNWg2aFhoPohoP0sQdWIN/////////////////yjRwC0CeuA/r11+pPsL3z9NMN7KPofUP9nnkJpgvOU/0iAN0iANwj/Lt3zLt3zrPwAAAAAAAAAAAAAAAAAA8D/kOI7jOI7jPzmO4ziO49g/RhdddNFF1z9ddNFFF13kPwAAAAAAAAAAAAAAAAAA8D+amZmZmZnpP5qZmZmZmck/AAAAAAAA4D8AAAAAAADgPwAAAAAAAAAAAAAAAAAA8D8AAAAAAADwPwAAAAAAAAAAAAAAAAAA8D8AAAAAAAAAAAAAAAAAAPA/AAAAAAAAAABYpAw83ZrfP9St+WGRMuA/nud5nud5vj8MwzAMwzDsP/oYnI/B+bg/4XwMzsfg7D8AAAAAAADwPwAAAAAAAAAAGqRBGqRBqj++5Vu+5VvuPyivobyG8po/h/Iaymso7z8AAAAAAAAAAAAAAAAAAPA/AAAAAAAA4D8AAAAAAADgPwAAAAAAAAAAAAAAAAAA8D8AAAAAAADwPwAAAAAAAAAAAAAAAAAA8D8AAAAAAAAAAAAAAAAAAPA/AAAAAAAAAAB9y7d8y7fsPxqkQRqkQbo/AAAAAAAAAAAAAAAAAADwP8dxHMdxHO8/HMdxHMdxnD8AAAAAAADwPwAAAAAAAAAAAAAAAAAA7D8AAAAAAADAPwAAAAAAAAAAAAAAAAAA8D8AAAAAAADwPwAAAAAAAAAAlNdQXkN57T9eQ3kN5TW0PwAAAAAAAAAAAAAAAAAA8D8AAAAAAADwPwAAAAAAAAAAlYYAAAAAAAAAdWJoHGgddWJoCimBlH2UKGgNaA5oD2gQaBFLCmgSSwJoE0sBaBRHAAAAAAAAAABoFWgnaBZOaBdKV7i9XWgYRwAAAAAAAAAAaBlOaBpHAAAAAAAAAABoG05oQEsMaEJLAWhDaCspgZR9lChoLmgxaDJLAoWUaDRoNWg2aFhoPohoP0sQdWIQ/////////////////////wAAAAAAAAAAAAAAAAAA8D+VQgAAAAAAAABoTGhcaElDCAIAAAAAAAAAlIaUUpRoYEsDaGFoZEsMaCspgZR9lChoLmgxaDJLAYWUaDRoNWg2aEloPohoP0sQdWIE/////wIAAAAAAAAAlTYAAAAAAAAASwGHlFKUfZQoaBFLBGhrSxFobGgrKYGUfZQoaC5oMWgySxGFlGg0aDVoNmhyaD6IaD9LEHViCP//////////AQAAAAAAAAAKAAAAAAAAAAMAAAAAAAAAAAAAgCPTJEBKSh+yn97fP5MAAAAAAAAAAAAAAABgbUABAAAAAAAAAAIAAAAAAAAABQAAAAAAAAAFAAAAAAAAAAAAADC9It0/diBPZwHb0D9TAAAAAAAAAAAAAAAAoGFAAAAAAAAAAAADAAAAAAAAAAQAAAAAAAAAAgAAAAAAAAAAAABwWWAqQBYpA0+35t8/FgAAAAAAAAAAAAAAAABCQAEAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAwAAAAAAAAAAAAAAAAAM0AAAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAAKAAAAAAAAAAAAAAAAADFAAAAAAAAAAAAGAAAAAAAAAAcAAAAAAAAABwAAAAAAAAAAAACArjb1P9AFpvJOOLc/PQAAAAAAAAAAAAAAAEBaQAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAEAAAAAAAAAAAAAAAAA8D8AAAAAAAAAAAgAAAAAAAAACQAAAAAAAAAKAAAAAAAAAAAAAIBW48Y/IKXbV1bvsj88AAAAAAAAAAAAAAAAAFpAAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAAgAAAAAAAAAAAAAAAAAQQAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAADoAAAAAAAAAAAAAAAAAWUAAAAAAAAAAAAsAAAAAAAAAEAAAAAAAAAAJAAAAAAAAAAAAABBzCQhAED1RY0eYvj9AAAAAAAAAAAAAAAAAgFdAAAAAAAAAAAAMAAAAAAAAAA0AAAAAAAAACgAAAAAAAAAAAABA1OgSQAAAAAAAANg/BgAAAAAAAAAAAAAAAAAgQAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAMAAAAAAAAAAAAAAAAAFEAAAAAAAAAAAA4AAAAAAAAADwAAAAAAAAAAAAAAAAAAAAAAAAAAIpNAHMdxHMdx3D8DAAAAAAAAAAAAAAAAAAhAAQAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAAgAAAAAAAAAAAAAAAAAAQAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAEAAAAAAAAAAAAAAAAA8D8AAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAA6AAAAAAAAAAAAAAAAgFVAAAAAAAAAAACVKQAAAAAAAABojmgrKYGUfZQoaC5oMWgySxFLAUsCh5RoNGg1aDZoWGg+iGg/SxB1Yg3/////////////////eDbqOxv13T/E5ApicgXhP1AknNK8+MM/7PZYy9AB6z+O4ziO4zjePzmO4ziO4+A/AAAAAAAAAAAAAAAAAADwPwAAAAAAAPA/AAAAAAAAAAAYhmEYhmGoP57neZ7nee4/AAAAAAAA8D8AAAAAAAAAABQ7sRM7saM/T+zETuzE7j8AAAAAAADwPwAAAAAAAAAAAAAAAAAAAAAAAAAAAADwP3g26jsb9e0/QUyuICZXsD8AAAAAAADQPwAAAAAAAOg/AAAAAAAAAAAAAAAAAADwP1VVVVVVVeU/VVVVVVVV1T8AAAAAAADwPwAAAAAAAAAAAAAAAAAAAAAAAAAAAADwPwAAAAAAAPA/AAAAAAAAAACVhgAAAAAAAAB1YmgcaB11YmgKKYGUfZQoaA1oDmgPaBBoEUsKaBJLAmgTSwFoFEcAAAAAAAAAAGgVaCdoFk5oF0p07W1VaBhHAAAAAAAAAABoGU5oGkcAAAAAAAAAAGgbTmhASwxoQksBaENoKymBlH2UKGguaDFoMksChZRoNGg1aDZoWGg+iGg/SxB1YhD/////////////////////AAAAAAAAAAAAAAAAAADwP5VCAAAAAAAAAGhMaFxoSUMIAgAAAAAAAACUhpRSlGhgSwNoYWhkSwxoKymBlH2UKGguaDFoMksBhZRoNGg1aDZoSWg+iGg/SxB1YgT/////AgAAAAAAAACVNgAAAAAAAABLAYeUUpR9lChoEUsDaGtLCWhsaCspgZR9lChoLmgxaDJLCYWUaDRoNWg2aHJoPohoP0sQdWII//////////8BAAAAAAAAAAQAAAAAAAAAAgAAAAAAAAAAAADQ4c41QGoNy42kBt8/mAAAAAAAAAAAAAAAAGBtQAEAAAAAAAAAAgAAAAAAAAADAAAAAAAAAAQAAAAAAAAAAAAAULwbP0AAYXFrKwudP1YAAAAAAAAAAAAAAABgYUABAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAABVAAAAAAAAAAAAAAAAIGFAAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAAQAAAAAAAAAAAAAAAAAAQAAAAAAAAAAABQAAAAAAAAAGAAAAAAAAAAAAAAAAAAAAAAAAAAB+kkDAcRzHcRyVP0IAAAAAAAAAAAAAAAAAWEABAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAAwAAAAAAAAAAAAAAAAQFFAAAAAAAAAAAAHAAAAAAAAAAgAAAAAAAAAAAAAAAAAAAAAAAAAAKSSQCA3m7a4QrI/EgAAAAAAAAAAAAAAAAA7QAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAEAAAAAAAAAAAAAAAAA8D8AAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAARAAAAAAAAAAAAAAAAADpAAAAAAAAAAACVKQAAAAAAAABojmgrKYGUfZQoaC5oMWgySwlLAUsCh5RoNGg1aDZoWGg+iGg/SxB1Yg3/////////////////A7cI6MFq2j9+pPsLn8riPzQsuFS2d40/Tx+tJiGK7z8AAAAAAAAAAAAAAAAAAPA/AAAAAAAA8D8AAAAAAAAAAKuqqqqqqu8/VVVVVVVVhT8AAAAAAADwPwAAAAAAAAAACe0ltJfQ7j9oL6G9hPaiPwAAAAAAAAAAAAAAAAAA8D8AAAAAAADwPwAAAAAAAAAAlYYAAAAAAAAAdWJoHGgddWJoCimBlH2UKGgNaA5oD2gQaBFLCmgSSwJoE0sBaBRHAAAAAAAAAABoFWgnaBZOaBdKY6ziGWgYRwAAAAAAAAAAaBlOaBpHAAAAAAAAAABoG05oQEsMaEJLAWhDaCspgZR9lChoLmgxaDJLAoWUaDRoNWg2aFhoPohoP0sQdWIQ/////////////////////wAAAAAAAAAAAAAAAAAA8D+VQgAAAAAAAABoTGhcaElDCAIAAAAAAAAAlIaUUpRoYEsDaGFoZEsMaCspgZR9lChoLmgxaDJLAYWUaDRoNWg2aEloPohoP0sQdWIE/////wIAAAAAAAAAlTYAAAAAAAAASwGHlFKUfZQoaBFLBGhrSw9obGgrKYGUfZQoaC5oMWgySw+FlGg0aDVoNmhyaD6IaD9LEHViCP//////////AQAAAAAAAAAGAAAAAAAAAAkAAAAAAAAAAAAAMK7DBkBqDcuNpAbfP5QAAAAAAAAAAAAAAABgbUABAAAAAAAAAAIAAAAAAAAABQAAAAAAAAABAAAAAAAAAAAAANDcqkZAIGfUEXlCnz9SAAAAAAAAAAAAAAAAIGBAAAAAAAAAAAADAAAAAAAAAAQAAAAAAAAAAAAAAAAAAAAAAAAAAOqUQCAJ0t4EcMA/EgAAAAAAAAAAAAAAAAA9QAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAEAAAAAAAAAAAAAAAAAAEAAAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAARAAAAAAAAAAAAAAAAADtAAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAQAAAAAAAAAAAAAAAAABZQAAAAAAAAAAABwAAAAAAAAAMAAAAAAAAAAMAAAAAAAAAAAAAQM5kGUCUoI67Js/HP0IAAAAAAAAAAAAAAACAWkAAAAAAAAAAAAgAAAAAAAAACwAAAAAAAAAHAAAAAAAAAAAAAJhVdzRAuB6F61G43j8JAAAAAAAAAAAAAAAAAC5AAQAAAAAAAAAJAAAAAAAAAAoAAAAAAAAAAwAAAAAAAAAAAADwLswJQAAAAAAAANg/BQAAAAAAAAAAAAAAAAAgQAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAEAAAAAAAAAAAAAAAAAAEAAAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAAEAAAAAAAAAAAAAAAAABhAAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAABAAAAAAAAAAAAAAAAAAcQAAAAAAAAAAADQAAAAAAAAAOAAAAAAAAAAkAAAAAAAAAAAAAACJBDEBwmAVDyAKmPzkAAAAAAAAAAAAAAADAVkABAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAA4AAAAAAAAAAAAAAAAQFZAAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAAQAAAAAAAAAAAAAAAAAAQAAAAAAAAAAAlSkAAAAAAAAAaI5oKymBlH2UKGguaDFoMksPSwFLAoeUaDRoNWg2aFhoPohoP0sQdWIN/////////////////wO3COjBato/fqT7C5/K4j/wB/wBf8CPP+AP+AP+gO8/lnsaYbmnsT+NsNzTCMvtPwAAAAAAAPA/AAAAAAAAAAAAAAAAAAAAAAAAAAAAAPA/AAAAAAAAAAAAAAAAAADwPz+H1ATjrew/CsZb2eeQuj+amZmZmZnZPzMzMzMzM+M/AAAAAAAA6D8AAAAAAADQPwAAAAAAAAAAAAAAAAAA8D8AAAAAAADwPwAAAAAAAAAAAAAAAAAAAAAAAAAAAADwP7/0S7/0S+8/F2iBFmiBlj8AAAAAAADwPwAAAAAAAAAAAAAAAAAAAAAAAAAAAADwP5WGAAAAAAAAAHViaBxoHXViaAopgZR9lChoDWgOaA9oEGgRSwpoEksCaBNLAWgURwAAAAAAAAAAaBVoJ2gWTmgXSmfrkiRoGEcAAAAAAAAAAGgZTmgaRwAAAAAAAAAAaBtOaEBLDGhCSwFoQ2grKYGUfZQoaC5oMWgySwKFlGg0aDVoNmhYaD6IaD9LEHViEP////////////////////8AAAAAAAAAAAAAAAAAAPA/lUIAAAAAAAAAaExoXGhJQwgCAAAAAAAAAJSGlFKUaGBLA2hhaGRLDGgrKYGUfZQoaC5oMWgySwGFlGg0aDVoNmhJaD6IaD9LEHViBP////8CAAAAAAAAAJU2AAAAAAAAAEsBh5RSlH2UKGgRSwNoa0sLaGxoKymBlH2UKGguaDFoMksLhZRoNGg1aDZocmg+iGg/SxB1Ygj//////////wEAAAAAAAAABAAAAAAAAAAJAAAAAAAAAAAAAFDfmQZA8Dg2R+7m3z+SAAAAAAAAAAAAAAAAYG1AAQAAAAAAAAACAAAAAAAAAAMAAAAAAAAABAAAAAAAAAAAAABQvBs/QCDHcRzHcbQ/SgAAAAAAAAAAAAAAAABeQAEAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAEkAAAAAAAAAAAAAAADAXEAAAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAABAAAAAAAAAAAAAAAAABRAAAAAAAAAAAAFAAAAAAAAAAgAAAAAAAAAAAAAAAAAAAAAAAAAADSLQNishweDd8I/SAAAAAAAAAAAAAAAAMBcQAAAAAAAAAAABgAAAAAAAAAHAAAAAAAAAAIAAAAAAAAAAAAA6M1COkAAAAAAAADePwMAAAAAAAAAAAAAAAAAIEABAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAACAAAAAAAAAAAAAAAAABRAAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAAQAAAAAAAAAAAAAAAAAIQAAAAAAAAAAACQAAAAAAAAAKAAAAAAAAAAcAAAAAAAAAAAAAkPaWO0BQ1LHntmyyP0UAAAAAAAAAAAAAAADAWkABAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAABCAAAAAAAAAAAAAAAAwFlAAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAAwAAAAAAAAAAAAAAAAAQQAAAAAAAAAAAlSkAAAAAAAAAaI5oKymBlH2UKGguaDFoMksLSwFLAoeUaDRoNWg2aFhoPohoP0sQdWIN/////////////////0ZAD1bTOt4/3V/4VJbi4D9VVVVVVVWlP6uqqqqqqu4/AAAAAAAAAAAAAAAAAADwPwAAAAAAAPA/AAAAAAAAAADYJZUP437tP0HRVoPnCLQ/AAAAAAAA2D8AAAAAAADkPwAAAAAAAAAAAAAAAAAA8D8AAAAAAADwPwAAAAAAAAAA9E5dy8HN7j+/ECtK4yOjPwAAAAAAAPA/AAAAAAAAAAAAAAAAAAAAAAAAAAAAAPA/lYYAAAAAAAAAdWJoHGgddWJoCimBlH2UKGgNaA5oD2gQaBFLCmgSSwJoE0sBaBRHAAAAAAAAAABoFWgnaBZOaBdKlz5ENWgYRwAAAAAAAAAAaBlOaBpHAAAAAAAAAABoG05oQEsMaEJLAWhDaCspgZR9lChoLmgxaDJLAoWUaDRoNWg2aFhoPohoP0sQdWIQ/////////////////////wAAAAAAAAAAAAAAAAAA8D+VQgAAAAAAAABoTGhcaElDCAIAAAAAAAAAlIaUUpRoYEsDaGFoZEsMaCspgZR9lChoLmgxaDJLAYWUaDRoNWg2aEloPohoP0sQdWIE/////wIAAAAAAAAAlTYAAAAAAAAASwGHlFKUfZQoaBFLA2hrSwdobGgrKYGUfZQoaC5oMWgySweFlGg0aDVoNmhyaD6IaD9LEHViCP//////////AQAAAAAAAAAGAAAAAAAAAAIAAAAAAAAAAAAAAOnKNEBoAOiAYB7fP5cAAAAAAAAAAAAAAABgbUABAAAAAAAAAAIAAAAAAAAABQAAAAAAAAABAAAAAAAAAAAAANDcqkZAgMWW7FB3jT9VAAAAAAAAAAAAAAAAQGFAAAAAAAAAAAADAAAAAAAAAAQAAAAAAAAACgAAAAAAAAAAAADgh03xP4jKDlOX278/CgAAAAAAAAAAAAAAAAAuQAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAEAAAAAAAAAAAAAAAAA8D8AAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAAJAAAAAAAAAAAAAAAAACxAAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAASwAAAAAAAAAAAAAAAMBeQAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAEIAAAAAAAAAAAAAAABAWEAAAAAAAAAAAJUpAAAAAAAAAGiOaCspgZR9lChoLmgxaDJLB0sBSwKHlGg0aDVoNmhYaD6IaD9LEHViDf/////////////////RwC0CerDaP5cf6f7Cp+I/24G5dmCufT/8jBI/o8TvPxEREREREbE/3t3d3d3d7T8AAAAAAADwPwAAAAAAAAAAAAAAAAAAAAAAAAAAAADwPwAAAAAAAAAAAAAAAAAA8D8AAAAAAADwPwAAAAAAAAAAlYYAAAAAAAAAdWJoHGgddWJoCimBlH2UKGgNaA5oD2gQaBFLCmgSSwJoE0sBaBRHAAAAAAAAAABoFWgnaBZOaBdKgqCgJmgYRwAAAAAAAAAAaBlOaBpHAAAAAAAAAABoG05oQEsMaEJLAWhDaCspgZR9lChoLmgxaDJLAoWUaDRoNWg2aFhoPohoP0sQdWIQ/////////////////////wAAAAAAAAAAAAAAAAAA8D+VQgAAAAAAAABoTGhcaElDCAIAAAAAAAAAlIaUUpRoYEsDaGFoZEsMaCspgZR9lChoLmgxaDJLAYWUaDRoNWg2aEloPohoP0sQdWIE/////wIAAAAAAAAAlTYAAAAAAAAASwGHlFKUfZQoaBFLA2hrSwtobGgrKYGUfZQoaC5oMWgySwuFlGg0aDVoNmhyaD6IaD9LEHViCP//////////AQAAAAAAAAAGAAAAAAAAAAgAAAAAAAAAAAAAMGsU5T/wODZH7ubfP5sAAAAAAAAAAAAAAABgbUAAAAAAAAAAAAIAAAAAAAAAAwAAAAAAAAAJAAAAAAAAAAAAAPA7MQhAvsibjOMq2D9DAAAAAAAAAAAAAAAAwFdAAQAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAALQAAAAAAAAAAAAAAAABPQAAAAAAAAAAABAAAAAAAAAAFAAAAAAAAAAcAAAAAAAAAAAAA8KD3N0DY6tkhcGPZPxYAAAAAAAAAAAAAAACAQEABAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAATAAAAAAAAAAAAAAAAADhAAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAAwAAAAAAAAAAAAAAAAAiQAAAAAAAAAAABwAAAAAAAAAKAAAAAAAAAAIAAAAAAAAAAAAAyHd5MkDkwL3U1hzeP1gAAAAAAAAAAAAAAACAYUAAAAAAAAAAAAgAAAAAAAAACQAAAAAAAAALAAAAAAAAAAAAAEBqzzBAaOOxqu/wsT8jAAAAAAAAAAAAAAAAgEtAAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAAQAAAAAAAAAAAAAAAAAAQAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAACIAAAAAAAAAAAAAAACASkAAAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAA1AAAAAAAAAAAAAAAAQFVAAAAAAAAAAACVKQAAAAAAAABojmgrKYGUfZQoaC5oMWgySwtLAUsCh5RoNGg1aDZoWGg+iGg/SxB1Yg3/////////////////RkAPVtM63j/dX/hUluLgP7ICYaQdK9A/p37PLXHq5z8AAAAAAAAAAAAAAAAAAPA/RhdddNFF5z900UUXXXTRPwAAAAAAAPA/AAAAAAAAAAAAAAAAAAAAAAAAAAAAAPA/LL7iK77i4z+ogzqogzrYP54S5ClBnqI/1r5h7RvW7j8AAAAAAADwPwAAAAAAAAAAAAAAAAAAAAAAAAAAAADwPwAAAAAAAPA/AAAAAAAAAACVhgAAAAAAAAB1YmgcaB11YmgKKYGUfZQoaA1oDmgPaBBoEUsKaBJLAmgTSwFoFEcAAAAAAAAAAGgVaCdoFk5oF0qVBkUFaBhHAAAAAAAAAABoGU5oGkcAAAAAAAAAAGgbTmhASwxoQksBaENoKymBlH2UKGguaDFoMksChZRoNGg1aDZoWGg+iGg/SxB1YhD/////////////////////AAAAAAAAAAAAAAAAAADwP5VCAAAAAAAAAGhMaFxoSUMIAgAAAAAAAACUhpRSlGhgSwNoYWhkSwxoKymBlH2UKGguaDFoMksBhZRoNGg1aDZoSWg+iGg/SxB1YgT/////AgAAAAAAAACVNgAAAAAAAABLAYeUUpR9lChoEUsEaGtLC2hsaCspgZR9lChoLmgxaDJLC4WUaDRoNWg2aHJoPohoP0sQdWII//////////8BAAAAAAAAAAQAAAAAAAAACQAAAAAAAAAAAACQjZgGQI5bqgJJSt8/lQAAAAAAAAAAAAAAAGBtQAEAAAAAAAAAAgAAAAAAAAADAAAAAAAAAAQAAAAAAAAAAAAAULwbP0DwVJt+fjShP0wAAAAAAAAAAAAAAABAXUABAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAABLAAAAAAAAAAAAAAAAwFxAAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAAQAAAAAAAAAAAAAAAAAAQAAAAAAAAAAABQAAAAAAAAAKAAAAAAAAAAIAAAAAAAAAAAAAcEPmMkD8Oo5CjwTSP0kAAAAAAAAAAAAAAACAXUAAAAAAAAAAAAYAAAAAAAAACQAAAAAAAAAFAAAAAAAAAAAAACCTctw/0AWm8k44tz8LAAAAAAAAAAAAAAAAADVAAAAAAAAAAAAHAAAAAAAAAAgAAAAAAAAAAAAAAAAAAAAAAAAAAJ6WQAAAAAAAANg/AwAAAAAAAAAAAAAAAAAQQAEAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAIAAAAAAAAAAAAAAAAACEAAAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAABAAAAAAAAAAAAAAAAAPA/AAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAACAAAAAAAAAAAAAAAAAAxQAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAD4AAAAAAAAAAAAAAABAWEAAAAAAAAAAAJUpAAAAAAAAAGiOaCspgZR9lChoLmgxaDJLC0sBSwKHlGg0aDVoNmhYaD6IaD9LEHViDf////////////////9t1Hc26jvbP8oVxOQKYuI/EhiBERiBkT8/93M/93PvPwAAAAAAAAAAAAAAAAAA8D8AAAAAAADwPwAAAAAAAAAAzGMrgoaT6j/QcFL35bHFPxiGYRiGYag/nud5nud57j8AAAAAAADQPwAAAAAAAOg/AAAAAAAAAAAAAAAAAADwPwAAAAAAAPA/AAAAAAAAAAAAAAAAAAAAAAAAAAAAAPA/AAAAAAAA8D8AAAAAAAAAAJWGAAAAAAAAAHViaBxoHXViaAopgZR9lChoDWgOaA9oEGgRSwpoEksCaBNLAWgURwAAAAAAAAAAaBVoJ2gWTmgXSjT9cA5oGEcAAAAAAAAAAGgZTmgaRwAAAAAAAAAAaBtOaEBLDGhCSwFoQ2grKYGUfZQoaC5oMWgySwKFlGg0aDVoNmhYaD6IaD9LEHViEP////////////////////8AAAAAAAAAAAAAAAAAAPA/lUIAAAAAAAAAaExoXGhJQwgCAAAAAAAAAJSGlFKUaGBLA2hhaGRLDGgrKYGUfZQoaC5oMWgySwGFlGg0aDVoNmhJaD6IaD9LEHViBP////8CAAAAAAAAAJU2AAAAAAAAAEsBh5RSlH2UKGgRSwVoa0sZaGxoKymBlH2UKGguaDFoMksZhZRoNGg1aDZocmg+iGg/SxB1Ygj//////////wEAAAAAAAAAEgAAAAAAAAADAAAAAAAAAAAAABBTDSZAcuZQdNyT3z+MAAAAAAAAAAAAAAAAYG1AAQAAAAAAAAACAAAAAAAAAAcAAAAAAAAAAQAAAAAAAAAAAABg0LVCQNgP9GypNc4/UwAAAAAAAAAAAAAAAGBhQAAAAAAAAAAAAwAAAAAAAAAGAAAAAAAAAAoAAAAAAAAAAAAAZqNrGEAcx3Ecx3HcPwUAAAAAAAAAAAAAAAAAGEABAAAAAAAAAAQAAAAAAAAABQAAAAAAAAACAAAAAAAAAAAAAOA+aTBAHMdxHMdx3D8DAAAAAAAAAAAAAAAAAAhAAQAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAAgAAAAAAAAAAAAAAAAAAQAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAEAAAAAAAAAAAAAAAAA8D8AAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAACAAAAAAAAAAAAAAAAAAhAAAAAAAAAAAAIAAAAAAAAAA0AAAAAAAAACQAAAAAAAAAAAABgkjYJQGDZdOasnck/TgAAAAAAAAAAAAAAAKBgQAEAAAAAAAAACQAAAAAAAAAKAAAAAAAAAAoAAAAAAAAAAAAAAFqyGEAArbyPSpWpP0UAAAAAAAAAAAAAAABAXUABAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAA4AAAAAAAAAAAAAAAAwFdAAAAAAAAAAAALAAAAAAAAAAwAAAAAAAAAAgAAAAAAAAAAAACQuws7QODGMigVJs4/DQAAAAAAAAAAAAAAAAA2QAEAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAsAAAAAAAAAAAAAAAAAM0AAAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAACAAAAAAAAAAAAAAAAAAhAAAAAAAAAAAAOAAAAAAAAABEAAAAAAAAABAAAAAAAAAAAAADIgXMwQAAAAAAAANg/CQAAAAAAAAAAAAAAAAAwQAAAAAAAAAAADwAAAAAAAAAQAAAAAAAAAAoAAAAAAAAAAAAAcD88GkB6FK5H4XrUPwMAAAAAAAAAAAAAAAAAFEABAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAACAAAAAAAAAAAAAAAAABBAAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAAQAAAAAAAAAAAAAAAADwPwAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAYAAAAAAAAAAAAAAAAAJkAAAAAAAAAAABMAAAAAAAAAFgAAAAAAAAAEAAAAAAAAAAAAAHAPLC5AkOM4juP4yT85AAAAAAAAAAAAAAAAAFhAAAAAAAAAAAAUAAAAAAAAABUAAAAAAAAACQAAAAAAAAAAAADAX/gFQFikDDzdmt8/CQAAAAAAAAAAAAAAAAAyQAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAQAAAAAAAAAAAAAAAAAJEAAAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAAFAAAAAAAAAAAAAAAAACBAAAAAAAAAAAAXAAAAAAAAABgAAAAAAAAACgAAAAAAAAAAAACwX6LsP6Ao/1R365k/MAAAAAAAAAAAAAAAAIBTQAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAEAAAAAAAAAAAAAAAAA8D8AAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAAvAAAAAAAAAAAAAAAAQFNAAAAAAAAAAACVKQAAAAAAAABojmgrKYGUfZQoaC5oMWgySxlLAUsCh5RoNGg1aDZoWGg+iGg/SxB1Yg3/////////////////pPsLn8pS3D8uAnqwmtbhPz9aTUIUf8E/cKls7zqg6z9VVVVVVVXlP1VVVVVVVdU/VVVVVVVV1T9VVVVVVVXlPwAAAAAAAAAAAAAAAAAA8D8AAAAAAADwPwAAAAAAAAAAAAAAAAAA8D8AAAAAAAAAAPTN0TdH37w/QcYFGRdk7D8apEEapEGaP9/yLd/yLe8/AAAAAAAAAAAAAAAAAADwP3TRRRdddME/o4suuuii6z8AAAAAAAAAAAAAAAAAAPA/AAAAAAAA8D8AAAAAAAAAAAAAAAAAAOg/AAAAAAAA0D+amZmZmZnJP5qZmZmZmek/AAAAAAAAAAAAAAAAAADwPwAAAAAAAPA/AAAAAAAAAAAAAAAAAADwPwAAAAAAAAAAVVVVVVVV7D9VVVVVVVW9PxzHcRzHcdw/chzHcRzH4T8AAAAAAAAAAAAAAAAAAPA/AAAAAAAA8D8AAAAAAAAAAHD5lm/5lu8/GqRBGqRBij8AAAAAAAAAAAAAAAAAAPA/AAAAAAAA8D8AAAAAAAAAAJWGAAAAAAAAAHViaBxoHXViaAopgZR9lChoDWgOaA9oEGgRSwpoEksCaBNLAWgURwAAAAAAAAAAaBVoJ2gWTmgXSgEDTHhoGEcAAAAAAAAAAGgZTmgaRwAAAAAAAAAAaBtOaEBLDGhCSwFoQ2grKYGUfZQoaC5oMWgySwKFlGg0aDVoNmhYaD6IaD9LEHViEP////////////////////8AAAAAAAAAAAAAAAAAAPA/lUIAAAAAAAAAaExoXGhJQwgCAAAAAAAAAJSGlFKUaGBLA2hhaGRLDGgrKYGUfZQoaC5oMWgySwGFlGg0aDVoNmhJaD6IaD9LEHViBP////8CAAAAAAAAAJU2AAAAAAAAAEsBh5RSlH2UKGgRSwNoa0sJaGxoKymBlH2UKGguaDFoMksJhZRoNGg1aDZocmg+iGg/SxB1Ygj//////////wEAAAAAAAAABgAAAAAAAAAJAAAAAAAAAAAAAFDfmQZA4gR7Btr/3z+aAAAAAAAAAAAAAAAAYG1AAAAAAAAAAAACAAAAAAAAAAMAAAAAAAAABQAAAAAAAAAAAABQeizzP2Cx37uRyZI/SwAAAAAAAAAAAAAAAABbQAEAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAADcAAAAAAAAAAAAAAACAU0AAAAAAAAAAAAQAAAAAAAAABQAAAAAAAAAKAAAAAAAAAAAAAIBW48Y/KDtMXW5/sD8UAAAAAAAAAAAAAAAAAD5AAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAAQAAAAAAAAAAAAAAAADwPwAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAABMAAAAAAAAAAAAAAAAAPUAAAAAAAAAAAAcAAAAAAAAACAAAAAAAAAACAAAAAAAAAAAAANCE0SlASFbErv2Rwj9PAAAAAAAAAAAAAAAAwF9AAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAABgAAAAAAAAAAAAAAAAAkQAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAEkAAAAAAAAAAAAAAABAXUAAAAAAAAAAAJUpAAAAAAAAAGiOaCspgZR9lChoLmgxaDJLCUsBSwKHlGg0aDVoNmhYaD6IaD9LEHViDf////////////////9zQokGbhHgPxl77fIj3d8/aC+hvYT2gj9CewntJbTvPwAAAAAAAAAAAAAAAAAA8D8RERERERGhP+/u7u7u7u4/AAAAAAAA8D8AAAAAAAAAAAAAAAAAAAAAAAAAAAAA8D9fr9fr9XrtPwqFQqFQKLQ/AAAAAAAAAAAAAAAAAADwPwAAAAAAAPA/AAAAAAAAAACVhgAAAAAAAAB1YmgcaB11YmgKKYGUfZQoaA1oDmgPaBBoEUsKaBJLAmgTSwFoFEcAAAAAAAAAAGgVaCdoFk5oF0pX6dQ4aBhHAAAAAAAAAABoGU5oGkcAAAAAAAAAAGgbTmhASwxoQksBaENoKymBlH2UKGguaDFoMksChZRoNGg1aDZoWGg+iGg/SxB1YhD/////////////////////AAAAAAAAAAAAAAAAAADwP5VCAAAAAAAAAGhMaFxoSUMIAgAAAAAAAACUhpRSlGhgSwNoYWhkSwxoKymBlH2UKGguaDFoMksBhZRoNGg1aDZoSWg+iGg/SxB1YgT/////AgAAAAAAAACVNgAAAAAAAABLAYeUUpR9lChoEUsHaGtLG2hsaCspgZR9lChoLmgxaDJLG4WUaDRoNWg2aHJoPohoP0sQdWII//////////8BAAAAAAAAABYAAAAAAAAABwAAAAAAAAAAAAAAEtwyQDzzSD8MHt4/lgAAAAAAAAAAAAAAAGBtQAEAAAAAAAAAAgAAAAAAAAATAAAAAAAAAAAAAAAAAAAAAAAAAADsmEDy0SKeec3fP4EAAAAAAAAAAAAAAADgZ0ABAAAAAAAAAAMAAAAAAAAAEAAAAAAAAAADAAAAAAAAAAAAAHDrwiVAlmY3+noM3z91AAAAAAAAAAAAAAAAwGVAAQAAAAAAAAAEAAAAAAAAAAcAAAAAAAAAAQAAAAAAAAAAAACQ/epJQEhtXyEnMcM/QQAAAAAAAAAAAAAAAIBYQAEAAAAAAAAABQAAAAAAAAAGAAAAAAAAAAkAAAAAAAAAAAAAwBapCEBAH7tFsnikPyEAAAAAAAAAAAAAAACASEABAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAAgAAAAAAAAAAAAAAAAAEhAAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAAQAAAAAAAAAAAAAAAADwPwAAAAAAAAAACAAAAAAAAAANAAAAAAAAAAoAAAAAAAAAAAAAEFvWHEDYh8b60FjPPyAAAAAAAAAAAAAAAACASEABAAAAAAAAAAkAAAAAAAAACgAAAAAAAAAJAAAAAAAAAAAAAMCdIglAAK28j0qVqT8aAAAAAAAAAAAAAAAAgENAAQAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAGAAAAAAAAAAAAAAAAIBCQAAAAAAAAAAACwAAAAAAAAAMAAAAAAAAAAEAAAAAAAAAAAAAcDZUS0AAAAAAAADgPwIAAAAAAAAAAAAAAAAAAEAAAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAABAAAAAAAAAAAAAAAAAPA/AAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAAQAAAAAAAAAAAAAAAADwPwAAAAAAAAAADgAAAAAAAAAPAAAAAAAAAAUAAAAAAAAAAAAAcKtj2z+4HoXrUbjePwYAAAAAAAAAAAAAAAAAJEABAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAAEAAAAAAAAAAAAAAAAABhAAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAAgAAAAAAAAAAAAAAAAAQQAAAAAAAAAAAEQAAAAAAAAASAAAAAAAAAAIAAAAAAAAAAAAAYDgLNECuU/rH9gTRPzQAAAAAAAAAAAAAAAAAU0AAAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAAGAAAAAAAAAAAAAAAAAChAAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAALgAAAAAAAAAAAAAAAABQQAAAAAAAAAAAFAAAAAAAAAAVAAAAAAAAAAkAAAAAAAAAAAAAgPVIBkCISQ3RlFi8PwwAAAAAAAAAAAAAAAAAMUAAAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAABAAAAAAAAAAAAAAAAAPA/AAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAACwAAAAAAAAAAAAAAAAAwQAAAAAAAAAAAFwAAAAAAAAAaAAAAAAAAAAUAAAAAAAAAAAAAMLUD4D9g4v3Iab6mPxUAAAAAAAAAAAAAAAAARkAAAAAAAAAAABgAAAAAAAAAGQAAAAAAAAAKAAAAAAAAAAAAAIA9HxZA2IfG+tBYzz8EAAAAAAAAAAAAAAAAABxAAQAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAAwAAAAAAAAAAAAAAAAAYQAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAEAAAAAAAAAAAAAAAAA8D8AAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAARAAAAAAAAAAAAAAAAgEJAAAAAAAAAAACVKQAAAAAAAABojmgrKYGUfZQoaC5oMWgySxtLAUsCh5RoNGg1aDZoWGg+iGg/SxB1Yg3/////////////////lGjgFgE92D+2y490f+HjP2+T7jKmfN0/SLaI5qxB4T9huacRlnvaP08jLPc0wuI/OQUvp+DltD9ZHxrrQ2PtPzkFL6fg5ZQ/1ofG+tBY7z8AAAAAAAAAAAAAAAAAAPA/AAAAAAAA8D8AAAAAAAAAAJIkSZIkScI/27Zt27Zt6z8apEEapEGaP9/yLd/yLe8/AAAAAAAAAAAAAAAAAADwPwAAAAAAAOA/AAAAAAAA4D8AAAAAAAAAAAAAAAAAAPA/AAAAAAAA8D8AAAAAAAAAADMzMzMzM+M/mpmZmZmZ2T8AAAAAAADwPwAAAAAAAAAAAAAAAAAAAAAAAAAAAADwPyivobyG8uo/XkN5DeU1xD8AAAAAAAAAAAAAAAAAAPA/AAAAAAAA8D8AAAAAAAAAAB4eHh4eHu4/Hh4eHh4erj8AAAAAAAAAAAAAAAAAAPA/AAAAAAAA8D8AAAAAAAAAAEYXXXTRRZc/RhdddNFF7z+SJEmSJEnCP9u2bdu2bes/AAAAAAAAAAAAAAAAAADwPwAAAAAAAPA/AAAAAAAAAAAAAAAAAAAAAAAAAAAAAPA/lYYAAAAAAAAAdWJoHGgddWJoCimBlH2UKGgNaA5oD2gQaBFLCmgSSwJoE0sBaBRHAAAAAAAAAABoFWgnaBZOaBdK6/UaVWgYRwAAAAAAAAAAaBlOaBpHAAAAAAAAAABoG05oQEsMaEJLAWhDaCspgZR9lChoLmgxaDJLAoWUaDRoNWg2aFhoPohoP0sQdWIQ/////////////////////wAAAAAAAAAAAAAAAAAA8D+VQgAAAAAAAABoTGhcaElDCAIAAAAAAAAAlIaUUpRoYEsDaGFoZEsMaCspgZR9lChoLmgxaDJLAYWUaDRoNWg2aEloPohoP0sQdWIE/////wIAAAAAAAAAlTYAAAAAAAAASwGHlFKUfZQoaBFLBWhrSxNobGgrKYGUfZQoaC5oMWgySxOFlGg0aDVoNmhyaD6IaD9LEHViCP//////////AQAAAAAAAAAEAAAAAAAAAAUAAAAAAAAAAAAAIDym4D+iTiUQDe7fP5gAAAAAAAAAAAAAAABgbUAAAAAAAAAAAAIAAAAAAAAAAwAAAAAAAAACAAAAAAAAAAAAANBihDFAckVDmIBh1z8xAAAAAAAAAAAAAAAAwFNAAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAADgAAAAAAAAAAAAAAAAAzQAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAACMAAAAAAAAAAAAAAAAATkAAAAAAAAAAAAUAAAAAAAAAEAAAAAAAAAADAAAAAAAAAAAAAOBPHiZArkWCmgrR3j9nAAAAAAAAAAAAAAAAgGNAAQAAAAAAAAAGAAAAAAAAAAsAAAAAAAAABAAAAAAAAAAAAADw4BcyQITmSq8TeMw/QgAAAAAAAAAAAAAAAIBZQAEAAAAAAAAABwAAAAAAAAAIAAAAAAAAAAEAAAAAAAAAAAAAAIKdTUDgG+knnmCYPzgAAAAAAAAAAAAAAADAVEABAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAAtAAAAAAAAAAAAAAAAgFFAAAAAAAAAAAAJAAAAAAAAAAoAAAAAAAAACgAAAAAAAAAAAADgyvMjQCQPBpxxLcI/CwAAAAAAAAAAAAAAAAAqQAEAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAoAAAAAAAAAAAAAAAAAKEAAAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAABAAAAAAAAAAAAAAAAAPA/AAAAAAAAAAAMAAAAAAAAAA8AAAAAAAAABAAAAAAAAAAAAADQDGQ5QHAS9t2vyN0/CgAAAAAAAAAAAAAAAAAzQAEAAAAAAAAADQAAAAAAAAAOAAAAAAAAAAIAAAAAAAAAAAAAoDorOkDIcRzHcRzfPwcAAAAAAAAAAAAAAAAAKEABAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAAFAAAAAAAAAAAAAAAAABxAAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAAgAAAAAAAAAAAAAAAAAUQAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAMAAAAAAAAAAAAAAAAAHEAAAAAAAAAAABEAAAAAAAAAEgAAAAAAAAACAAAAAAAAAAAAACA+UzNA3D6Vr+yOwT8lAAAAAAAAAAAAAAAAAEtAAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAAwAAAAAAAAAAAAAAAAAQQAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAACIAAAAAAAAAAAAAAAAASUAAAAAAAAAAAJUpAAAAAAAAAGiOaCspgZR9lChoLmgxaDJLE0sBSwKHlGg0aDVoNmhYaD6IaD9LEHViDf/////////////////22uVHur/gPxRKNHCLgN4/nDC/q8VN6D+SPQNR6cjOPwAAAAAAAAAAAAAAAAAA8D8AAAAAAADwPwAAAAAAAAAAip3YiZ3Y2T87sRM7sRPjP1BQUFBQUMA/7Ovr6+vr6z+q82sPuayIPzFQwhtNne8/AAAAAAAAAAAAAAAAAADwPxQ7sRM7sbM/ntiJndiJ7T8AAAAAAAAAAAAAAAAAAPA/AAAAAAAA8D8AAAAAAAAAAF5DeQ3lNeQ/Q3kN5TWU1z+rqqqqqqraP6uqqqqqquI/AAAAAAAAAAAAAAAAAADwPwAAAAAAAPA/AAAAAAAAAAAAAAAAAADwPwAAAAAAAAAAE9pLaC+h7T9oL6G9hPayPwAAAAAAAAAAAAAAAAAA8D8AAAAAAADwPwAAAAAAAAAAlYYAAAAAAAAAdWJoHGgddWJoCimBlH2UKGgNaA5oD2gQaBFLCmgSSwJoE0sBaBRHAAAAAAAAAABoFWgnaBZOaBdKnf1EcGgYRwAAAAAAAAAAaBlOaBpHAAAAAAAAAABoG05oQEsMaEJLAWhDaCspgZR9lChoLmgxaDJLAoWUaDRoNWg2aFhoPohoP0sQdWIQ/////////////////////wAAAAAAAAAAAAAAAAAA8D+VQgAAAAAAAABoTGhcaElDCAIAAAAAAAAAlIaUUpRoYEsDaGFoZEsMaCspgZR9lChoLmgxaDJLAYWUaDRoNWg2aEloPohoP0sQdWIE/////wIAAAAAAAAAlTYAAAAAAAAASwGHlFKUfZQoaBFLBGhrSxNobGgrKYGUfZQoaC5oMWgySxOFlGg0aDVoNmhyaD6IaD9LEHViCP//////////AQAAAAAAAAAKAAAAAAAAAAkAAAAAAAAAAAAAkHAzCEC0w0+RdV7fP5UAAAAAAAAAAAAAAABgbUABAAAAAAAAAAIAAAAAAAAABwAAAAAAAAAEAAAAAAAAAAAAAGCtqTRAYOL9yGm+pj9VAAAAAAAAAAAAAAAAgGBAAQAAAAAAAAADAAAAAAAAAAQAAAAAAAAACgAAAAAAAAAAAACQg8QaQAAAAAAAgJ8/UQAAAAAAAAAAAAAAAABgQAEAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAEwAAAAAAAAAAAAAAADAXkAAAAAAAAAAAAUAAAAAAAAABgAAAAAAAAAJAAAAAAAAAAAAAMBGnAVAuB6F61G43j8FAAAAAAAAAAAAAAAAABRAAQAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAAwAAAAAAAAAAAAAAAAAIQAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAIAAAAAAAAAAAAAAAAAAEAAAAAAAAAAAAgAAAAAAAAACQAAAAAAAAAHAAAAAAAAAAAAAPCMmCpAAAAAAAAA2D8EAAAAAAAAAAAAAAAAABBAAQAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAAwAAAAAAAAAAAAAAAAAIQAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAEAAAAAAAAAAAAAAAAA8D8AAAAAAAAAAAsAAAAAAAAAEAAAAAAAAAAEAAAAAAAAAAAAAGCPGytAWOQZP9mltz9AAAAAAAAAAAAAAAAAwFlAAAAAAAAAAAAMAAAAAAAAAA8AAAAAAAAACwAAAAAAAAAAAACwxlxqQFikDDzdmt8/BwAAAAAAAAAAAAAAAAAiQAEAAAAAAAAADQAAAAAAAAAOAAAAAAAAAAUAAAAAAAAAAAAAgLXy0T9yHMdxHMfRPwQAAAAAAAAAAAAAAAAAGEAAAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAABAAAAAAAAAAAAAAAAAPA/AAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAAwAAAAAAAAAAAAAAAAAUQAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAMAAAAAAAAAAAAAAAAACEAAAAAAAAAAABEAAAAAAAAAEgAAAAAAAAAHAAAAAAAAAAAAACCV5D1A4LDKSzKOlT85AAAAAAAAAAAAAAAAgFdAAQAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAOAAAAAAAAAAAAAAAAEBXQAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAEAAAAAAAAAAAAAAAAA8D8AAAAAAAAAAJUpAAAAAAAAAGiOaCspgZR9lChoLmgxaDJLE0sBSwKHlGg0aDVoNmhYaD6IaD9LEHViDf////////////////873pxQooHbP+OQsdcuP+I/RhdddNFFlz9GF1100UXvPwAAAAAAAJA/AAAAAACA7z8AAAAAAAAAAAAAAAAAAPA/mpmZmZmZ2T8zMzMzMzPjPwAAAAAAAAAAAAAAAAAA8D8AAAAAAADwPwAAAAAAAAAAAAAAAAAA0D8AAAAAAADoPwAAAAAAAAAAAAAAAAAA8D8AAAAAAADwPwAAAAAAAAAAzCI+gVRy7j9D0x3st9qoP3Icx3Ecx+E/HMdxHMdx3D+rqqqqqqrqP1VVVVVVVcU/AAAAAAAAAAAAAAAAAADwPwAAAAAAAPA/AAAAAAAAAAAAAAAAAAAAAAAAAAAAAPA/v7NR39mo7z9XEJMriMmFPwAAAAAAAPA/AAAAAAAAAAAAAAAAAAAAAAAAAAAAAPA/lYYAAAAAAAAAdWJoHGgddWJoCimBlH2UKGgNaA5oD2gQaBFLCmgSSwJoE0sBaBRHAAAAAAAAAABoFWgnaBZOaBdKJdtbNmgYRwAAAAAAAAAAaBlOaBpHAAAAAAAAAABoG05oQEsMaEJLAWhDaCspgZR9lChoLmgxaDJLAoWUaDRoNWg2aFhoPohoP0sQdWIQ/////////////////////wAAAAAAAAAAAAAAAAAA8D+VQgAAAAAAAABoTGhcaElDCAIAAAAAAAAAlIaUUpRoYEsDaGFoZEsMaCspgZR9lChoLmgxaDJLAYWUaDRoNWg2aEloPohoP0sQdWIE/////wIAAAAAAAAAlTYAAAAAAAAASwGHlFKUfZQoaBFLBmhrSxlobGgrKYGUfZQoaC5oMWgySxmFlGg0aDVoNmhyaD6IaD9LEHViCP//////////AQAAAAAAAAAEAAAAAAAAAAAAAAAAAAAAAAAAAABmkUAIegOiSvzfP5gAAAAAAAAAAAAAAABgbUAAAAAAAAAAAAIAAAAAAAAAAwAAAAAAAAACAAAAAAAAAAAAAGgAODNAsFCd+eLB2j85AAAAAAAAAAAAAAAAAFVAAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAEAAAAAAAAAAAAAAAAAA5QAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAACkAAAAAAAAAAAAAAACATUAAAAAAAAAAAAUAAAAAAAAAEgAAAAAAAAAIAAAAAAAAAAAAAEDkDeU/gqCoBYjd3T9fAAAAAAAAAAAAAAAA4GJAAAAAAAAAAAAGAAAAAAAAAAcAAAAAAAAAAQAAAAAAAAAAAADgAFNDQMRxTaJS38Q/LAAAAAAAAAAAAAAAAMBQQAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAIAAAAAAAAAAAAAAAAACEAAAAAAAAAAAAgAAAAAAAAACwAAAAAAAAAFAAAAAAAAAAAAAOB3k9E/AAAAAADgtj8qAAAAAAAAAAAAAAAAAFBAAAAAAAAAAAAJAAAAAAAAAAoAAAAAAAAACgAAAAAAAAAAAACQsXwdQBzHcRzHcdw/AwAAAAAAAAAAAAAAAAAIQAEAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAIAAAAAAAAAAAAAAAAAAEAAAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAABAAAAAAAAAAAAAAAAAPA/AAAAAAAAAAAMAAAAAAAAAA8AAAAAAAAACwAAAAAAAAAAAADAO80hQJBdMPmKPLA/JwAAAAAAAAAAAAAAAIBOQAAAAAAAAAAADQAAAAAAAAAOAAAAAAAAAAsAAAAAAAAAAAAAQBwvFUAAAAAAAADgPwIAAAAAAAAAAAAAAAAAAEAAAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAABAAAAAAAAAAAAAAAAAPA/AAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAAQAAAAAAAAAAAAAAAADwPwAAAAAAAAAAEAAAAAAAAAARAAAAAAAAAAIAAAAAAAAAAAAAkHBTPEBQ5aLBzw+hPyUAAAAAAAAAAAAAAACATUABAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAAkAAAAAAAAAAAAAAAAAE1AAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAAQAAAAAAAAAAAAAAAADwPwAAAAAAAAAAEwAAAAAAAAAYAAAAAAAAAAIAAAAAAAAAAAAAcEPmMkC2f0TayNbePzMAAAAAAAAAAAAAAAAAVUAAAAAAAAAAABQAAAAAAAAAFQAAAAAAAAABAAAAAAAAAAAAAPByjkZAoPI/XtVrrD8WAAAAAAAAAAAAAAAAgEFAAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAACgAAAAAAAAAAAAAAAAA1QAAAAAAAAAAAFgAAAAAAAAAXAAAAAAAAAAEAAAAAAAAAAAAAgIeUR0BANNaHxvrAPwwAAAAAAAAAAAAAAAAALEAAAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAABAAAAAAAAAAAAAAAAAPA/AAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAACwAAAAAAAAAAAAAAAAAqQAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAB0AAAAAAAAAAAAAAACASEAAAAAAAAAAAJUpAAAAAAAAAGiOaCspgZR9lChoLmgxaDJLGUsBSwKHlGg0aDVoNmhYaD6IaD9LEHViDf////////////////99Z6O+s1HfP0FMriAmV+A/nud5nud55j/DMAzDMAzTPwAAAAAAAAAAAAAAAAAA8D8AAAAAAADwPwAAAAAAAAAAvvBeeC+81z+hh9BD6CHkP42J9EDl7LY/zm7hV2Mi7T8AAAAAAADwPwAAAAAAAAAAAAAAAAAAqD8AAAAAAIDuP1VVVVVVVdU/VVVVVVVV5T8AAAAAAAAAAAAAAAAAAPA/AAAAAAAA8D8AAAAAAAAAADvavE9xyaA/XDIE62jz7j8AAAAAAADgPwAAAAAAAOA/AAAAAAAAAAAAAAAAAADwPwAAAAAAAPA/AAAAAAAAAAANJ3VfHluRP8hWBA0nde8/AAAAAAAAAAAAAAAAAADwPwAAAAAAAPA/AAAAAAAAAADDMAzDMAzjP3qe53me59k/HdRBHdRBnT9f8RVf8RXvPwAAAAAAAAAAAAAAAAAA8D+SJEmSJEmyP27btm3btu0/AAAAAAAA8D8AAAAAAAAAAAAAAAAAAAAAAAAAAAAA8D8AAAAAAADwPwAAAAAAAAAAlYYAAAAAAAAAdWJoHGgddWJoCimBlH2UKGgNaA5oD2gQaBFLCmgSSwJoE0sBaBRHAAAAAAAAAABoFWgnaBZOaBdKgQkzAGgYRwAAAAAAAAAAaBlOaBpHAAAAAAAAAABoG05oQEsMaEJLAWhDaCspgZR9lChoLmgxaDJLAoWUaDRoNWg2aFhoPohoP0sQdWIQ/////////////////////wAAAAAAAAAAAAAAAAAA8D+VQgAAAAAAAABoTGhcaElDCAIAAAAAAAAAlIaUUpRoYEsDaGFoZEsMaCspgZR9lChoLmgxaDJLAYWUaDRoNWg2aEloPohoP0sQdWIE/////wIAAAAAAAAAlTYAAAAAAAAASwGHlFKUfZQoaBFLBmhrSxdobGgrKYGUfZQoaC5oMWgySxeFlGg0aDVoNmhyaD6IaD9LEHViCP//////////AQAAAAAAAAAOAAAAAAAAAAMAAAAAAAAAAAAA4E8eJkDiBHsG2v/fP5kAAAAAAAAAAAAAAABgbUABAAAAAAAAAAIAAAAAAAAABQAAAAAAAAABAAAAAAAAAAAAAAD/WENAitdFRKrE0D9YAAAAAAAAAAAAAAAAIGBAAAAAAAAAAAADAAAAAAAAAAQAAAAAAAAAAgAAAAAAAAAAAAAQK2AoQKQMPN2aH9Y/BwAAAAAAAAAAAAAAAAAiQAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAIAAAAAAAAAAAAAAAAAAEAAAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAAFAAAAAAAAAAAAAAAAABxAAAAAAAAAAAAGAAAAAAAAAA0AAAAAAAAAAgAAAAAAAAAAAACA70U2QBAyVHaYusg/UQAAAAAAAAAAAAAAAABeQAEAAAAAAAAABwAAAAAAAAAMAAAAAAAAAAEAAAAAAAAAAAAA0NyqRkBgsd+7kcmSP0gAAAAAAAAAAAAAAAAAW0AAAAAAAAAAAAgAAAAAAAAACwAAAAAAAAADAAAAAAAAAAAAAMCK2hdAiMoOU5fbvz8LAAAAAAAAAAAAAAAAAC5AAAAAAAAAAAAJAAAAAAAAAAoAAAAAAAAAAwAAAAAAAAAAAABQQYUTQHoUrkfhetQ/BAAAAAAAAAAAAAAAAAAUQAEAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAMAAAAAAAAAAAAAAAAAEEAAAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAABAAAAAAAAAAAAAAAAAPA/AAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAABwAAAAAAAAAAAAAAAAAkQAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAD0AAAAAAAAAAAAAAABAV0AAAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAAJAAAAAAAAAAAAAAAAAChAAAAAAAAAAAAPAAAAAAAAABIAAAAAAAAABAAAAAAAAAAAAACwP2MuQBTVTlfS3ME/QQAAAAAAAAAAAAAAAIBaQAAAAAAAAAAAEAAAAAAAAAARAAAAAAAAAAkAAAAAAAAAAAAAYPSEBkBwEvbdr8jdPw0AAAAAAAAAAAAAAAAAM0AAAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAAFAAAAAAAAAAAAAAAAABxAAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAACAAAAAAAAAAAAAAAAAAoQAAAAAAAAAAAEwAAAAAAAAAWAAAAAAAAAAQAAAAAAAAAAAAAkEd4MECg4L3yB0WXPzQAAAAAAAAAAAAAAADAVUAAAAAAAAAAABQAAAAAAAAAFQAAAAAAAAAKAAAAAAAAAAAAAFw4JgBAAAAAAAAAzD8EAAAAAAAAAAAAAAAAACBAAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAAQAAAAAAAAAAAAAAAADwPwAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAMAAAAAAAAAAAAAAAAAHEAAAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAAwAAAAAAAAAAAAAAAAwFNAAAAAAAAAAACVKQAAAAAAAABojmgrKYGUfZQoaC5oMWgySxdLAUsCh5RoNGg1aDZoWGg+iGg/SxB1Yg3/////////////////c0KJBm4R4D8Ze+3yI93fP/aEPWFP2MM/wp6wJ+wJ6z85juM4juPoPxzHcRzHccw/AAAAAAAAAAAAAAAAAADwPwAAAAAAAPA/AAAAAAAAAAC8u7u7u7u7P4mIiIiIiOw/aC+hvYT2gj9CewntJbTvPxEREREREbE/3t3d3d3d7T+amZmZmZnJP5qZmZmZmek/AAAAAAAAAAAAAAAAAADwPwAAAAAAAPA/AAAAAAAAAAAAAAAAAAAAAAAAAAAAAPA/AAAAAAAAAAAAAAAAAADwPwAAAAAAAPA/AAAAAAAAAADokJpgvJXtP8F4K/scUrM/XkN5DeU15D9DeQ3lNZTXPwAAAAAAAAAAAAAAAAAA8D8AAAAAAADwPwAAAAAAAAAAbR36zdah7z/IpHiBTIqHPwAAAAAAAOw/AAAAAAAAwD8AAAAAAAAAAAAAAAAAAPA/AAAAAAAA8D8AAAAAAAAAAAAAAAAAAPA/AAAAAAAAAACVhgAAAAAAAAB1YmgcaB11YmgKKYGUfZQoaA1oDmgPaBBoEUsKaBJLAmgTSwFoFEcAAAAAAAAAAGgVaCdoFk5oF0q/FIwuaBhHAAAAAAAAAABoGU5oGkcAAAAAAAAAAGgbTmhASwxoQksBaENoKymBlH2UKGguaDFoMksChZRoNGg1aDZoWGg+iGg/SxB1YhD/////////////////////AAAAAAAAAAAAAAAAAADwP5VCAAAAAAAAAGhMaFxoSUMIAgAAAAAAAACUhpRSlGhgSwNoYWhkSwxoKymBlH2UKGguaDFoMksBhZRoNGg1aDZoSWg+iGg/SxB1YgT/////AgAAAAAAAACVNgAAAAAAAABLAYeUUpR9lChoEUsDaGtLC2hsaCspgZR9lChoLmgxaDJLC4WUaDRoNWg2aHJoPohoP0sQdWII//////////8BAAAAAAAAAAgAAAAAAAAAAwAAAAAAAAAAAACQWyskQKRo6ymVvt8/mgAAAAAAAAAAAAAAAGBtQAEAAAAAAAAAAgAAAAAAAAAFAAAAAAAAAAIAAAAAAAAAAAAAENWzNUBIB1gb3/TJP1IAAAAAAAAAAAAAAABgYEABAAAAAAAAAAMAAAAAAAAABAAAAAAAAAAKAAAAAAAAAAAAADB06CRAQG3R0MKAkT9HAAAAAAAAAAAAAAAAAF1AAQAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAARgAAAAAAAAAAAAAAAMBcQAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAEAAAAAAAAAAAAAAAAA8D8AAAAAAAAAAAYAAAAAAAAABwAAAAAAAAAJAAAAAAAAAAAAAOBFxAJAiMoOU5fbvz8LAAAAAAAAAAAAAAAAAC5AAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAAQAAAAAAAAAAAAAAAADwPwAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAoAAAAAAAAAAAAAAAAALEAAAAAAAAAAAAkAAAAAAAAACgAAAAAAAAAJAAAAAAAAAAAAADBAUgZAyLVIUFMhyj9IAAAAAAAAAAAAAAAAAFpAAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAACgAAAAAAAAAAAAAAAAAoQAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAD4AAAAAAAAAAAAAAAAAV0AAAAAAAAAAAJUpAAAAAAAAAGiOaCspgZR9lChoLmgxaDJLC0sBSwKHlGg0aDVoNmhYaD6IaD9LEHViDf////////////////8OGXvt8iPdP3lzQokGbuE/Sp5lRB9QvT83THMX/FXsP5Z7GmG5p4E/EpZ7GmG57z8AAAAAAAAAAAAAAAAAAPA/AAAAAAAA8D8AAAAAAAAAAN7d3d3d3e0/ERERERERsT8AAAAAAAAAAAAAAAAAAPA/AAAAAAAA8D8AAAAAAAAAAOzETuzETuw/ntiJndiJvT8AAAAAAAAAAAAAAAAAAPA/AAAAAAAA8D8AAAAAAAAAAJWGAAAAAAAAAHViaBxoHXViaAopgZR9lChoDWgOaA9oEGgRSwpoEksCaBNLAWgURwAAAAAAAAAAaBVoJ2gWTmgXSruTAX5oGEcAAAAAAAAAAGgZTmgaRwAAAAAAAAAAaBtOaEBLDGhCSwFoQ2grKYGUfZQoaC5oMWgySwKFlGg0aDVoNmhYaD6IaD9LEHViEP////////////////////8AAAAAAAAAAAAAAAAAAPA/lUIAAAAAAAAAaExoXGhJQwgCAAAAAAAAAJSGlFKUaGBLA2hhaGRLDGgrKYGUfZQoaC5oMWgySwGFlGg0aDVoNmhJaD6IaD9LEHViBP////8CAAAAAAAAAJU2AAAAAAAAAEsBh5RSlH2UKGgRSwJoa0sHaGxoKymBlH2UKGguaDFoMksHhZRoNGg1aDZocmg+iGg/SxB1Ygj//////////wEAAAAAAAAABAAAAAAAAAAEAAAAAAAAAAAAAJA5nDBAaADogGAe3z+WAAAAAAAAAAAAAAAAYG1AAQAAAAAAAAACAAAAAAAAAAMAAAAAAAAAAgAAAAAAAAAAAADwT6M1QBiJ8Pm0rsw/VgAAAAAAAAAAAAAAAIBhQAEAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAEoAAAAAAAAAAAAAAACAXkAAAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAAMAAAAAAAAAAAAAAAAADJAAAAAAAAAAAAFAAAAAAAAAAYAAAAAAAAACQAAAAAAAAAAAABAMKgDQK5T+sf2BNE/QAAAAAAAAAAAAAAAAMBXQAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAsAAAAAAAAAAAAAAAAALkAAAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAA1AAAAAAAAAAAAAAAAAFRAAAAAAAAAAACVKQAAAAAAAABojmgrKYGUfZQoaC5oMWgySwdLAUsCh5RoNGg1aDZoWGg+iGg/SxB1Yg3/////////////////0cAtAnqw2j+XH+n+wqfiP1AHdVAHdcA/LL7iK77i6z8AAAAAAAAAAAAAAAAAAPA/AAAAAAAA8D8AAAAAAAAAACivobyG8uo/XkN5DeU1xD8AAAAAAAAAAAAAAAAAAPA/AAAAAAAA8D8AAAAAAAAAAJWGAAAAAAAAAHViaBxoHXViaAopgZR9lChoDWgOaA9oEGgRSwpoEksCaBNLAWgURwAAAAAAAAAAaBVoJ2gWTmgXShSZ8y5oGEcAAAAAAAAAAGgZTmgaRwAAAAAAAAAAaBtOaEBLDGhCSwFoQ2grKYGUfZQoaC5oMWgySwKFlGg0aDVoNmhYaD6IaD9LEHViEP////////////////////8AAAAAAAAAAAAAAAAAAPA/lUIAAAAAAAAAaExoXGhJQwgCAAAAAAAAAJSGlFKUaGBLA2hhaGRLDGgrKYGUfZQoaC5oMWgySwGFlGg0aDVoNmhJaD6IaD9LEHViBP////8CAAAAAAAAAJU2AAAAAAAAAEsBh5RSlH2UKGgRSwRoa0sNaGxoKymBlH2UKGguaDFoMksNhZRoNGg1aDZocmg+iGg/SxB1Ygj//////////wEAAAAAAAAABgAAAAAAAAACAAAAAAAAAAAAABDVszVA5lLNU3Jx3z+TAAAAAAAAAAAAAAAAYG1AAQAAAAAAAAACAAAAAAAAAAMAAAAAAAAAAgAAAAAAAAAAAABAiKIqQMBcNd2Ty44/UAAAAAAAAAAAAAAAAIBgQAEAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAEgAAAAAAAAAAAAAAACAXkAAAAAAAAAAAAQAAAAAAAAABQAAAAAAAAALAAAAAAAAAAAAAAAAABpADNejcD0Kxz8IAAAAAAAAAAAAAAAAACRAAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAAQAAAAAAAAAAAAAAAADwPwAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAcAAAAAAAAAAAAAAAAAIkAAAAAAAAAAAAcAAAAAAAAADAAAAAAAAAACAAAAAAAAAAAAAECaIjhAcNcgH1Z/oz9DAAAAAAAAAAAAAAAAwFlAAAAAAAAAAAAIAAAAAAAAAAkAAAAAAAAAAQAAAAAAAAAAAAAw9rxFQAAAAAAAANg/BQAAAAAAAAAAAAAAAAAgQAEAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAMAAAAAAAAAAAAAAAAAFEAAAAAAAAAAAAoAAAAAAAAACwAAAAAAAAAJAAAAAAAAAAAAALDR2gNAHMdxHMdx3D8CAAAAAAAAAAAAAAAAAAhAAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAAQAAAAAAAAAAAAAAAAAAQAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAEAAAAAAAAAAAAAAAAA8D8AAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAA+AAAAAAAAAAAAAAAAwFdAAAAAAAAAAACVKQAAAAAAAABojmgrKYGUfZQoaC5oMWgySw1LAUsCh5RoNGg1aDZoWGg+iGg/SxB1Yg3/////////////////CejBalrH2z/8C5/KUhziPwgffPDBB38/wgcffPDB7z8AAAAAAAAAAAAAAAAAAPA/mpmZmZmZuT/NzMzMzMzsPwAAAAAAAPA/AAAAAAAAAAAAAAAAAAAAAAAAAAAAAPA/uNoYmu5g7z8CqeS8LOKTPwAAAAAAAOg/AAAAAAAA0D8AAAAAAADwPwAAAAAAAAAAVVVVVVVV1T9VVVVVVVXlPwAAAAAAAAAAAAAAAAAA8D8AAAAAAADwPwAAAAAAAAAAAAAAAAAA8D8AAAAAAAAAAJWGAAAAAAAAAHViaBxoHXViaAopgZR9lChoDWgOaA9oEGgRSwpoEksCaBNLAWgURwAAAAAAAAAAaBVoJ2gWTmgXSqBEEx5oGEcAAAAAAAAAAGgZTmgaRwAAAAAAAAAAaBtOaEBLDGhCSwFoQ2grKYGUfZQoaC5oMWgySwKFlGg0aDVoNmhYaD6IaD9LEHViEP////////////////////8AAAAAAAAAAAAAAAAAAPA/lUIAAAAAAAAAaExoXGhJQwgCAAAAAAAAAJSGlFKUaGBLA2hhaGRLDGgrKYGUfZQoaC5oMWgySwGFlGg0aDVoNmhJaD6IaD9LEHViBP////8CAAAAAAAAAJU2AAAAAAAAAEsBh5RSlH2UKGgRSwVoa0sPaGxoKymBlH2UKGguaDFoMksPhZRoNGg1aDZocmg+iGg/SxB1Ygj//////////wEAAAAAAAAABgAAAAAAAAAJAAAAAAAAAAAAADDTaQdALu+LPbv43z+UAAAAAAAAAAAAAAAAYG1AAAAAAAAAAAACAAAAAAAAAAUAAAAAAAAAAgAAAAAAAAAAAACQvmY+QPDclxMxBrY/RAAAAAAAAAAAAAAAAMBbQAEAAAAAAAAAAwAAAAAAAAAEAAAAAAAAAAsAAAAAAAAAAAAAoJOAIkDQsUsvZWirP0MAAAAAAAAAAAAAAABAW0AAAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAABAAAAAAAAAAAAAAAAAAhAAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAQgAAAAAAAAAAAAAAAIBaQAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAEAAAAAAAAAAAAAAAAAAEAAAAAAAAAAAAcAAAAAAAAACAAAAAAAAAADAAAAAAAAAAAAAJhhtxBAMMpJq704yz9QAAAAAAAAAAAAAAAAAF9AAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAABAAAAAAAAAAAAAAAAAAcQAAAAAAAAAAACQAAAAAAAAAOAAAAAAAAAAMAAAAAAAAAAAAAsKukJUB8C+rFsU7AP0wAAAAAAAAAAAAAAABAXUAAAAAAAAAAAAoAAAAAAAAADQAAAAAAAAAHAAAAAAAAAAAAAABvAThAbNriCkmw2j8TAAAAAAAAAAAAAAAAADtAAQAAAAAAAAALAAAAAAAAAAwAAAAAAAAAAgAAAAAAAAAAAABA4+8rQISF6swXD8Y/EAAAAAAAAAAAAAAAAAA1QAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAEAAAAAAAAAAAAAAAAAAEAAAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAAPAAAAAAAAAAAAAAAAADNAAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAAwAAAAAAAAAAAAAAAAAYQAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAADkAAAAAAAAAAAAAAACAVkAAAAAAAAAAAJUpAAAAAAAAAGiOaCspgZR9lChoLmgxaDJLD0sBSwKHlGg0aDVoNmhYaD6IaD9LEHViDf////////////////+vXX6k+wvfPyjRwC0CeuA/AnGh5iQQpz/w6JWx/Y7uP/DCQfT4Lpw/6fFdOIge7z8AAAAAAADwPwAAAAAAAAAAAAAAAAAAAAAAAAAAAADwPwAAAAAAAPA/AAAAAAAAAAAhhBBCCCHsP/jee++9974/AAAAAAAAAAAAAAAAAADwP/7cz/3cz+0/EhiBERiBsT9MaC+hvYTmP2gvob2E9tI/Pc/zPM/z7D8YhmEYhmG4PwAAAAAAAAAAAAAAAAAA8D8AAAAAAADwPwAAAAAAAAAAAAAAAAAAAAAAAAAAAADwPwAAAAAAAPA/AAAAAAAAAACVhgAAAAAAAAB1YmgcaB11YmgKKYGUfZQoaA1oDmgPaBBoEUsKaBJLAmgTSwFoFEcAAAAAAAAAAGgVaCdoFk5oF0rL0eJNaBhHAAAAAAAAAABoGU5oGkcAAAAAAAAAAGgbTmhASwxoQksBaENoKymBlH2UKGguaDFoMksChZRoNGg1aDZoWGg+iGg/SxB1YhD/////////////////////AAAAAAAAAAAAAAAAAADwP5VCAAAAAAAAAGhMaFxoSUMIAgAAAAAAAACUhpRSlGhgSwNoYWhkSwxoKymBlH2UKGguaDFoMksBhZRoNGg1aDZoSWg+iGg/SxB1YgT/////AgAAAAAAAACVNgAAAAAAAABLAYeUUpR9lChoEUsHaGtLIWhsaCspgZR9lChoLmgxaDJLIYWUaDRoNWg2aHJoPohoP0sQdWII//////////8BAAAAAAAAABYAAAAAAAAAAwAAAAAAAAAAAAAQUw0mQOIEewba/98/lgAAAAAAAAAAAAAAAGBtQAEAAAAAAAAAAgAAAAAAAAALAAAAAAAAAAUAAAAAAAAAAAAAoGqD4T98CPL/w37SP1oAAAAAAAAAAAAAAAAgYUAAAAAAAAAAAAMAAAAAAAAABAAAAAAAAAAKAAAAAAAAAAAAACDNYg5A2qFSmaLr3j8dAAAAAAAAAAAAAAAAgEhAAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAADQAAAAAAAAAAAAAAAAA5QAAAAAAAAAAABQAAAAAAAAAIAAAAAAAAAAMAAAAAAAAAAAAAEEX3EEByHMdxHMfRPxAAAAAAAAAAAAAAAAAAOEAAAAAAAAAAAAYAAAAAAAAABwAAAAAAAAADAAAAAAAAAAAAAAAnzQ1AAAAAAAAA2D8DAAAAAAAAAAAAAAAAABBAAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAAQAAAAAAAAAAAAAAAADwPwAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAIAAAAAAAAAAAAAAAAACEAAAAAAAAAAAAkAAAAAAAAACgAAAAAAAAACAAAAAAAAAAAAAJjylSNAULgehetRuD8NAAAAAAAAAAAAAAAAADRAAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAAQAAAAAAAAAAAAAAAADwPwAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAwAAAAAAAAAAAAAAAAAM0AAAAAAAAAAAAwAAAAAAAAADQAAAAAAAAAKAAAAAAAAAAAAAMD0Stc/gK2eHQI3tj89AAAAAAAAAAAAAAAAAFZAAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAAQAAAAAAAAAAAAAAAAAAQAAAAAAAAAAADgAAAAAAAAAVAAAAAAAAAAQAAAAAAAAAAAAA0AxkOUAAcVCTmEKnPzwAAAAAAAAAAAAAAACAVUABAAAAAAAAAA8AAAAAAAAAEAAAAAAAAAAKAAAAAAAAAAAAAMA6sQ9AYK72PofPlz87AAAAAAAAAAAAAAAAQFVAAQAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAKAAAAAAAAAAAAAAAAABNQAAAAAAAAAAAEQAAAAAAAAASAAAAAAAAAAEAAAAAAAAAAAAAoLO2S0AgN5u2uEKyPxMAAAAAAAAAAAAAAAAAO0ABAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAAOAAAAAAAAAAAAAAAAADRAAAAAAAAAAAATAAAAAAAAABQAAAAAAAAAAgAAAAAAAAAAAAAI2ns4QNiHxvrQWM8/BQAAAAAAAAAAAAAAAAAcQAEAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAQAAAAAAAAAAAAAAAAAGEAAAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAABAAAAAAAAAAAAAAAAAPA/AAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAAQAAAAAAAAAAAAAAAADwPwAAAAAAAAAAFwAAAAAAAAAcAAAAAAAAAAMAAAAAAAAAAAAAQA8lKEBAOUfkgwu0PzwAAAAAAAAAAAAAAACAWEAAAAAAAAAAABgAAAAAAAAAGwAAAAAAAAADAAAAAAAAAAAAAOBbyCdAchzHcRzH0T8KAAAAAAAAAAAAAAAAADJAAQAAAAAAAAAZAAAAAAAAABoAAAAAAAAAAgAAAAAAAAAAAAB4s1w0QOx0/IMLk8o/CQAAAAAAAAAAAAAAAAAxQAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAEAAAAAAAAAAAAAAAAAAEAAAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAAIAAAAAAAAAAAAAAAAAC5AAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAAQAAAAAAAAAAAAAAAADwPwAAAAAAAAAAHQAAAAAAAAAgAAAAAAAAAAgAAAAAAAAAAAAAYFjP4z9A4XoUrkeZPzIAAAAAAAAAAAAAAAAAVEAAAAAAAAAAAB4AAAAAAAAAHwAAAAAAAAAIAAAAAAAAAAAAAADuHuM/iMoOU5fbvz8LAAAAAAAAAAAAAAAAAC5AAQAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAACgAAAAAAAAAAAAAAAAAsQAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAEAAAAAAAAAAAAAAAAA8D8AAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAAnAAAAAAAAAAAAAAAAQFBAAAAAAAAAAACVKQAAAAAAAABojmgrKYGUfZQoaC5oMWgySyFLAUsCh5RoNGg1aDZoWGg+iGg/SxB1Yg3/////////////////c0KJBm4R4D8Ze+3yI93fP+hk+iphbMY/xmZBtedk6j+IxvrQWB/aP7ycgpdT8OI/AAAAAAAAAAAAAAAAAADwP6uqqqqqquo/VVVVVVVVxT8AAAAAAADQPwAAAAAAAOg/AAAAAAAA8D8AAAAAAAAAAAAAAAAAAAAAAAAAAAAA8D9mZmZmZmbuP5qZmZmZmak/AAAAAAAAAAAAAAAAAADwPwAAAAAAAPA/AAAAAAAAAABGF1100UWnP4wuuuiii+4/AAAAAAAA8D8AAAAAAAAAAPQFfUFf0Jc/0Bf0BX1B7z8YGBgYGBiIP6Cfn5+fn+8/AAAAAAAAAAAAAAAAAADwP2gvob2E9qI/Ce0ltJfQ7j8AAAAAAAAAAAAAAAAAAPA/kiRJkiRJwj/btm3btm3rPwAAAAAAAAAAAAAAAAAA8D8AAAAAAADwPwAAAAAAAAAAAAAAAAAA8D8AAAAAAAAAAKwPjfWhse4/OQUvp+DlpD+rqqqqqqrqP1VVVVVVVcU/PDw8PDw87D8eHh4eHh6+PwAAAAAAAAAAAAAAAAAA8D8AAAAAAADwPwAAAAAAAAAAAAAAAAAAAAAAAAAAAADwP5qZmZmZme8/mpmZmZmZiT/e3d3d3d3tPxEREREREbE/AAAAAAAA8D8AAAAAAAAAAAAAAAAAAAAAAAAAAAAA8D8AAAAAAADwPwAAAAAAAAAAlYYAAAAAAAAAdWJoHGgddWJoCimBlH2UKGgNaA5oD2gQaBFLCmgSSwJoE0sBaBRHAAAAAAAAAABoFWgnaBZOaBdKOU2VHGgYRwAAAAAAAAAAaBlOaBpHAAAAAAAAAABoG05oQEsMaEJLAWhDaCspgZR9lChoLmgxaDJLAoWUaDRoNWg2aFhoPohoP0sQdWIQ/////////////////////wAAAAAAAAAAAAAAAAAA8D+VQgAAAAAAAABoTGhcaElDCAIAAAAAAAAAlIaUUpRoYEsDaGFoZEsMaCspgZR9lChoLmgxaDJLAYWUaDRoNWg2aEloPohoP0sQdWIE/////wIAAAAAAAAAlTYAAAAAAAAASwGHlFKUfZQoaBFLBWhrSw9obGgrKYGUfZQoaC5oMWgySw+FlGg0aDVoNmhyaD6IaD9LEHViCP//////////AQAAAAAAAAAMAAAAAAAAAAoAAAAAAAAAAAAAsJI6FEDwODZH7ubfP5EAAAAAAAAAAAAAAABgbUABAAAAAAAAAAIAAAAAAAAACQAAAAAAAAADAAAAAAAAAAAAAOBPHiZARHBK8p6Z1j9TAAAAAAAAAAAAAAAAYGBAAQAAAAAAAAADAAAAAAAAAAQAAAAAAAAACwAAAAAAAAAAAADAeAkCQCDjwfl2jbg/PgAAAAAAAAAAAAAAAMBYQAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAIAAAAAAAAAAAAAAAAAEEAAAAAAAAAAAAUAAAAAAAAACAAAAAAAAAAIAAAAAAAAAAAAAEBTXNo/gGVHa7pUlT88AAAAAAAAAAAAAAAAwFdAAAAAAAAAAAAGAAAAAAAAAAcAAAAAAAAACAAAAAAAAAAAAACQWwzaPwzXo3A9Csc/BgAAAAAAAAAAAAAAAAAkQAEAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAUAAAAAAAAAAAAAAAAAIkAAAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAABAAAAAAAAAAAAAAAAAPA/AAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAANgAAAAAAAAAAAAAAAEBVQAAAAAAAAAAACgAAAAAAAAALAAAAAAAAAAkAAAAAAAAAAAAAwGP6BkAAAAAAAODVPxUAAAAAAAAAAAAAAAAAQEAAAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAAFAAAAAAAAAAAAAAAAABxAAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAEAAAAAAAAAAAAAAAAAA5QAAAAAAAAAAADQAAAAAAAAAOAAAAAAAAAAIAAAAAAAAAAAAAcCdfM0BgWb1LHgzWPz4AAAAAAAAAAAAAAAAAWkAAAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAAQAAAAAAAAAAAAAAAAADdAAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAALgAAAAAAAAAAAAAAAEBUQAAAAAAAAAAAlSkAAAAAAAAAaI5oKymBlH2UKGguaDFoMksPSwFLAoeUaDRoNWg2aFhoPohoP0sQdWIN/////////////////0ZAD1bTOt4/3V/4VJbi4D9KnmVEH1DNP22Y5i74q+g/MW9nSMzbqT8NiXk7Q2LuPwAAAAAAAPA/AAAAAAAAAADtWIEw0o6FP5z6PbfEqe8/mpmZmZmZuT/NzMzMzMzsPwAAAAAAAAAAAAAAAAAA8D8AAAAAAADwPwAAAAAAAAAAAAAAAAAAAAAAAAAAAADwPwAAAAAAAOk/AAAAAAAAzD8AAAAAAAAAAAAAAAAAAPA/AAAAAAAA8D8AAAAAAAAAAMVO7MRO7Og/7MRO7MROzD8AAAAAAAAAAAAAAAAAAPA/AAAAAAAA8D8AAAAAAAAAAJWGAAAAAAAAAHViaBxoHXViaAopgZR9lChoDWgOaA9oEGgRSwpoEksCaBNLAWgURwAAAAAAAAAAaBVoJ2gWTmgXShVwVgZoGEcAAAAAAAAAAGgZTmgaRwAAAAAAAAAAaBtOaEBLDGhCSwFoQ2grKYGUfZQoaC5oMWgySwKFlGg0aDVoNmhYaD6IaD9LEHViEP////////////////////8AAAAAAAAAAAAAAAAAAPA/lUIAAAAAAAAAaExoXGhJQwgCAAAAAAAAAJSGlFKUaGBLA2hhaGRLDGgrKYGUfZQoaC5oMWgySwGFlGg0aDVoNmhJaD6IaD9LEHViBP////8CAAAAAAAAAJU2AAAAAAAAAEsBh5RSlH2UKGgRSwJoa0sHaGxoKymBlH2UKGguaDFoMksHhZRoNGg1aDZocmg+iGg/SxB1Ygj//////////wEAAAAAAAAABAAAAAAAAAACAAAAAAAAAAAAAOAD+jNAcuZQdNyT3z+IAAAAAAAAAAAAAAAAYG1AAQAAAAAAAAACAAAAAAAAAAMAAAAAAAAABAAAAAAAAAAAAADg0BA9QMCbInBLB48/TwAAAAAAAAAAAAAAAGBgQAEAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAE4AAAAAAAAAAAAAAABAYEAAAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAABAAAAAAAAAAAAAAAAAPA/AAAAAAAAAAAFAAAAAAAAAAYAAAAAAAAAAwAAAAAAAAAAAABoyJcQQKDVu+TBgJM/OQAAAAAAAAAAAAAAAABaQAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAEAAAAAAAAAAAAAAAAA8D8AAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAA4AAAAAAAAAAAAAAAAwFlAAAAAAAAAAACVKQAAAAAAAABojmgrKYGUfZQoaC5oMWgySwdLAUsCh5RoNGg1aDZoWGg+iGg/SxB1Yg3/////////////////pPsLn8pS3D8uAnqwmtbhP3FCSp5lRH8/e2vDNHfB7z8AAAAAAAAAAAAAAAAAAPA/AAAAAAAA8D8AAAAAAAAAABQ7sRM7se8/FDuxEzuxgz8AAAAAAAAAAAAAAAAAAPA/AAAAAAAA8D8AAAAAAAAAAJWGAAAAAAAAAHViaBxoHXViaAopgZR9lChoDWgOaA9oEGgRSwpoEksCaBNLAWgURwAAAAAAAAAAaBVoJ2gWTmgXSvwYzwFoGEcAAAAAAAAAAGgZTmgaRwAAAAAAAAAAaBtOaEBLDGhCSwFoQ2grKYGUfZQoaC5oMWgySwKFlGg0aDVoNmhYaD6IaD9LEHViEP////////////////////8AAAAAAAAAAAAAAAAAAPA/lUIAAAAAAAAAaExoXGhJQwgCAAAAAAAAAJSGlFKUaGBLA2hhaGRLDGgrKYGUfZQoaC5oMWgySwGFlGg0aDVoNmhJaD6IaD9LEHViBP////8CAAAAAAAAAJU2AAAAAAAAAEsBh5RSlH2UKGgRSwNoa0sJaGxoKymBlH2UKGguaDFoMksJhZRoNGg1aDZocmg+iGg/SxB1Ygj//////////wEAAAAAAAAABAAAAAAAAAACAAAAAAAAAAAAABDVszVAdkGGzrjt3j+XAAAAAAAAAAAAAAAAYG1AAQAAAAAAAAACAAAAAAAAAAMAAAAAAAAABAAAAAAAAAAAAACwfhU+QGDjwL3U1pw/WgAAAAAAAAAAAAAAAIBhQAEAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAFkAAAAAAAAAAAAAAABAYUAAAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAABAAAAAAAAAAAAAAAAAABAAAAAAAAAAAAFAAAAAAAAAAgAAAAAAAAAAQAAAAAAAAAAAADQCWdJQIBlR2u6VJU/PQAAAAAAAAAAAAAAAMBXQAAAAAAAAAAABgAAAAAAAAAHAAAAAAAAAAAAAAAAAAAAAAAAAACSkkAgpdtXVu+yPxIAAAAAAAAAAAAAAAAAOkAAAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAABAAAAAAAAAAAAAAAAAPA/AAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAEQAAAAAAAAAAAAAAAAA5QAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAACsAAAAAAAAAAAAAAABAUUAAAAAAAAAAAJUpAAAAAAAAAGiOaCspgZR9lChoLmgxaDJLCUsBSwKHlGg0aDVoNmhYaD6IaD9LEHViDf////////////////81rePNCSXaP2UpDhl77eI/HdRBHdRBjT+w+Iqv+IrvPwAAAAAAAAAAAAAAAAAA8D8AAAAAAADwPwAAAAAAAAAAnPo9t8Sp7z/tWIEw0o6FP0/sxE7sxO4/FDuxEzuxoz8AAAAAAAAAAAAAAAAAAPA/AAAAAAAA8D8AAAAAAAAAAAAAAAAAAPA/AAAAAAAAAACVhgAAAAAAAAB1YmgcaB11YmgKKYGUfZQoaA1oDmgPaBBoEUsKaBJLAmgTSwFoFEcAAAAAAAAAAGgVaCdoFk5oF0rr8pNuaBhHAAAAAAAAAABoGU5oGkcAAAAAAAAAAGgbTmhASwxoQksBaENoKymBlH2UKGguaDFoMksChZRoNGg1aDZoWGg+iGg/SxB1YhD/////////////////////AAAAAAAAAAAAAAAAAADwP5VCAAAAAAAAAGhMaFxoSUMIAgAAAAAAAACUhpRSlGhgSwNoYWhkSwxoKymBlH2UKGguaDFoMksBhZRoNGg1aDZoSWg+iGg/SxB1YgT/////AgAAAAAAAACVNgAAAAAAAABLAYeUUpR9lChoEUsCaGtLBWhsaCspgZR9lChoLmgxaDJLBYWUaDRoNWg2aHJoPohoP0sQdWII//////////8BAAAAAAAAAAQAAAAAAAAAAgAAAAAAAAAAAAAQ1bM1QLCC4FAh1d8/lQAAAAAAAAAAAAAAAGBtQAEAAAAAAAAAAgAAAAAAAAADAAAAAAAAAAoAAAAAAAAAAAAAMHToJECA1+/5ff+PP08AAAAAAAAAAAAAAADAX0ABAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAABOAAAAAAAAAAAAAAAAgF9AAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAAQAAAAAAAAAAAAAAAADwPwAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAEYAAAAAAAAAAAAAAAAAW0AAAAAAAAAAAJUpAAAAAAAAAGiOaCspgZR9lChoLmgxaDJLBUsBSwKHlGg0aDVoNmhYaD6IaD9LEHViDf////////////////+qLMUhY6/dP6tpHW9OKOE/CAQCgUAggD/w9/v9fr/vPwAAAAAAAAAAAAAAAAAA8D8AAAAAAADwPwAAAAAAAAAAAAAAAAAA8D8AAAAAAAAAAJWGAAAAAAAAAHViaBxoHXViaAopgZR9lChoDWgOaA9oEGgRSwpoEksCaBNLAWgURwAAAAAAAAAAaBVoJ2gWTmgXSlhr5wVoGEcAAAAAAAAAAGgZTmgaRwAAAAAAAAAAaBtOaEBLDGhCSwFoQ2grKYGUfZQoaC5oMWgySwKFlGg0aDVoNmhYaD6IaD9LEHViEP////////////////////8AAAAAAAAAAAAAAAAAAPA/lUIAAAAAAAAAaExoXGhJQwgCAAAAAAAAAJSGlFKUaGBLA2hhaGRLDGgrKYGUfZQoaC5oMWgySwGFlGg0aDVoNmhJaD6IaD9LEHViBP////8CAAAAAAAAAJU2AAAAAAAAAEsBh5RSlH2UKGgRSwRoa0sPaGxoKymBlH2UKGguaDFoMksPhZRoNGg1aDZocmg+iGg/SxB1Ygj//////////wEAAAAAAAAABgAAAAAAAAAJAAAAAAAAAAAAAFDfmQZASkofsp/e3z+YAAAAAAAAAAAAAAAAYG1AAAAAAAAAAAACAAAAAAAAAAMAAAAAAAAAAgAAAAAAAAAAAABAiKIqQCA0XhXCEJE/SwAAAAAAAAAAAAAAAMBdQAEAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAEEAAAAAAAAAAAAAAABAWUAAAAAAAAAAAAQAAAAAAAAABQAAAAAAAAACAAAAAAAAAAAAAND0HCtAgFikDDzduj8KAAAAAAAAAAAAAAAAADJAAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAAQAAAAAAAAAAAAAAAADwPwAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAkAAAAAAAAAAAAAAAAAMUAAAAAAAAAAAAcAAAAAAAAACgAAAAAAAAAEAAAAAAAAAAAAAMAAqSlACGlvAjgIvT9NAAAAAAAAAAAAAAAAAF1AAAAAAAAAAAAIAAAAAAAAAAkAAAAAAAAACgAAAAAAAAAAAAAAlS0RQLgehetRuN4/CAAAAAAAAAAAAAAAAAAkQAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAQAAAAAAAAAAAAAAAAAGEAAAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAAEAAAAAAAAAAAAAAAAABBAAAAAAAAAAAALAAAAAAAAAA4AAAAAAAAABAAAAAAAAAAAAACQ520uQEDkr6ZzI5M/RQAAAAAAAAAAAAAAAIBaQAAAAAAAAAAADAAAAAAAAAANAAAAAAAAAAQAAAAAAAAAAAAAYDcFLkBANNaHxvrAPwoAAAAAAAAAAAAAAAAALEABAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAAJAAAAAAAAAAAAAAAAACpAAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAAQAAAAAAAAAAAAAAAADwPwAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAADsAAAAAAAAAAAAAAAAAV0AAAAAAAAAAAJUpAAAAAAAAAGiOaCspgZR9lChoLmgxaDJLD0sBSwKHlGg0aDVoNmhYaD6IaD9LEHViDf////////////////94Nuo7G/XdP8TkCmJyBeE/Ecg1Ecg1gT/gKLvfKLvvPwAAAAAAAAAAAAAAAAAA8D8cx3Ecx3GsP47jOI7jOO4/AAAAAAAA8D8AAAAAAAAAAAAAAAAAAAAAAAAAAAAA8D98GmG5pxHuP0dY7mmE5a4/mpmZmZmZ2T8zMzMzMzPjPwAAAAAAAAAAAAAAAAAA8D8AAAAAAADwPwAAAAAAAAAAHVITjLey7z/BeCv7HFKDP27btm3btu0/kiRJkiRJsj8AAAAAAADwPwAAAAAAAAAAAAAAAAAAAAAAAAAAAADwPwAAAAAAAPA/AAAAAAAAAACVhgAAAAAAAAB1YmgcaB11YmgKKYGUfZQoaA1oDmgPaBBoEUsKaBJLAmgTSwFoFEcAAAAAAAAAAGgVaCdoFk5oF0ow/o1KaBhHAAAAAAAAAABoGU5oGkcAAAAAAAAAAGgbTmhASwxoQksBaENoKymBlH2UKGguaDFoMksChZRoNGg1aDZoWGg+iGg/SxB1YhD/////////////////////AAAAAAAAAAAAAAAAAADwP5VCAAAAAAAAAGhMaFxoSUMIAgAAAAAAAACUhpRSlGhgSwNoYWhkSwxoKymBlH2UKGguaDFoMksBhZRoNGg1aDZoSWg+iGg/SxB1YgT/////AgAAAAAAAACVNgAAAAAAAABLAYeUUpR9lChoEUsDaGtLCWhsaCspgZR9lChoLmgxaDJLCYWUaDRoNWg2aHJoPohoP0sQdWII//////////8BAAAAAAAAAAQAAAAAAAAAAgAAAAAAAAAAAAAQ1bM1QLCC4FAh1d8/lQAAAAAAAAAAAAAAAGBtQAEAAAAAAAAAAgAAAAAAAAADAAAAAAAAAAQAAAAAAAAAAAAAsH4VPkAA+0pqmEeiP0wAAAAAAAAAAAAAAACAW0ABAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAABKAAAAAAAAAAAAAAAAAFtAAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAAgAAAAAAAAAAAAAAAAAAQAAAAAAAAAAABQAAAAAAAAAIAAAAAAAAAAMAAAAAAAAAAAAAaMiXEEAgPrDjv0CQP0kAAAAAAAAAAAAAAABAX0AAAAAAAAAAAAYAAAAAAAAABwAAAAAAAAACAAAAAAAAAAAAAFD6JjtAHMdxHMdx3D8CAAAAAAAAAAAAAAAAAAhAAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAAQAAAAAAAAAAAAAAAADwPwAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAEAAAAAAAAAAAAAAAAAAEAAAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAABHAAAAAAAAAAAAAAAAgF5AAAAAAAAAAACVKQAAAAAAAABojmgrKYGUfZQoaC5oMWgySwlLAUsCh5RoNGg1aDZoWGg+iGg/SxB1Yg3/////////////////q2kdb04o4T+qLMUhY6/dP54S5ClBnpI/a9+w9g1r7z8AAAAAAAAAAAAAAAAAAPA/AAAAAAAA8D8AAAAAAAAAAFg5tMh2vu8//Knx0k1igD9VVVVVVVXlP1VVVVVVVdU/AAAAAAAAAAAAAAAAAADwPwAAAAAAAPA/AAAAAAAAAAAAAAAAAADwPwAAAAAAAAAAlYYAAAAAAAAAdWJoHGgddWJoCimBlH2UKGgNaA5oD2gQaBFLCmgSSwJoE0sBaBRHAAAAAAAAAABoFWgnaBZOaBdK2qFXBmgYRwAAAAAAAAAAaBlOaBpHAAAAAAAAAABoG05oQEsMaEJLAWhDaCspgZR9lChoLmgxaDJLAoWUaDRoNWg2aFhoPohoP0sQdWIQ/////////////////////wAAAAAAAAAAAAAAAAAA8D+VQgAAAAAAAABoTGhcaElDCAIAAAAAAAAAlIaUUpRoYEsDaGFoZEsMaCspgZR9lChoLmgxaDJLAYWUaDRoNWg2aEloPohoP0sQdWIE/////wIAAAAAAAAAlTYAAAAAAAAASwGHlFKUfZQoaBFLBGhrSw9obGgrKYGUfZQoaC5oMWgySw+FlGg0aDVoNmhyaD6IaD9LEHViCP//////////AQAAAAAAAAAEAAAAAAAAAAkAAAAAAAAAAAAAkI2YBkAu74s9u/jfP5kAAAAAAAAAAAAAAABgbUAAAAAAAAAAAAIAAAAAAAAAAwAAAAAAAAAKAAAAAAAAAAAAACDa19Q/APsOT8NIkj9IAAAAAAAAAAAAAAAAwFtAAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAAQAAAAAAAAAAAAAAAADwPwAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAEcAAAAAAAAAAAAAAACAW0AAAAAAAAAAAAUAAAAAAAAACgAAAAAAAAADAAAAAAAAAAAAAKC2zRVAFPE3rvKxxD9RAAAAAAAAAAAAAAAAAF9AAAAAAAAAAAAGAAAAAAAAAAcAAAAAAAAACgAAAAAAAAAAAADA72ELQNjq2SFwY9k/CQAAAAAAAAAAAAAAAAAmQAEAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAUAAAAAAAAAAAAAAAAAHEAAAAAAAAAAAAgAAAAAAAAACQAAAAAAAAAFAAAAAAAAAAAAALgd1/A/AAAAAAAA2D8EAAAAAAAAAAAAAAAAABBAAQAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAAwAAAAAAAAAAAAAAAAAIQAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAEAAAAAAAAAAAAAAAAA8D8AAAAAAAAAAAsAAAAAAAAADgAAAAAAAAAFAAAAAAAAAAAAAHB/OQZAAFTix852qj9IAAAAAAAAAAAAAAAAQFxAAQAAAAAAAAAMAAAAAAAAAA0AAAAAAAAAAgAAAAAAAAAAAADImLMwQIBorA+N9aE/RwAAAAAAAAAAAAAAAABcQAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAIAAAAAAAAAAAAAAAAAAEAAAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAABFAAAAAAAAAAAAAAAAgFtAAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAAQAAAAAAAAAAAAAAAADwPwAAAAAAAAAAlSkAAAAAAAAAaI5oKymBlH2UKGguaDFoMksPSwFLAoeUaDRoNWg2aFhoPohoP0sQdWIN/////////////////69dfqT7C98/KNHALQJ64D81J4G4UHOCP2P7Hb0ytu8/AAAAAAAA8D8AAAAAAAAAAAAAAAAAAAAAAAAAAAAA8D8ppZRSSintP7bWWmuttbY/dNFFF1100T9GF1100UXnPwAAAAAAAAAAAAAAAAAA8D8AAAAAAADoPwAAAAAAANA/AAAAAAAA8D8AAAAAAAAAAAAAAAAAAAAAAAAAAAAA8D82aPJlgybvPzT5skGTL5s/27Zt27Zt7z+SJEmSJEmSPwAAAAAAAAAAAAAAAAAA8D8AAAAAAADwPwAAAAAAAAAAAAAAAAAAAAAAAAAAAADwP5WGAAAAAAAAAHViaBxoHXViaAopgZR9lChoDWgOaA9oEGgRSwpoEksCaBNLAWgURwAAAAAAAAAAaBVoJ2gWTmgXSjpkohxoGEcAAAAAAAAAAGgZTmgaRwAAAAAAAAAAaBtOaEBLDGhCSwFoQ2grKYGUfZQoaC5oMWgySwKFlGg0aDVoNmhYaD6IaD9LEHViEP////////////////////8AAAAAAAAAAAAAAAAAAPA/lUIAAAAAAAAAaExoXGhJQwgCAAAAAAAAAJSGlFKUaGBLA2hhaGRLDGgrKYGUfZQoaC5oMWgySwGFlGg0aDVoNmhJaD6IaD9LEHViBP////8CAAAAAAAAAJU2AAAAAAAAAEsBh5RSlH2UKGgRSwRoa0sNaGxoKymBlH2UKGguaDFoMksNhZRoNGg1aDZocmg+iGg/SxB1Ygj//////////wEAAAAAAAAABgAAAAAAAAAJAAAAAAAAAAAAAJCNmAZA1q2kk0Y/3j+KAAAAAAAAAAAAAAAAYG1AAAAAAAAAAAACAAAAAAAAAAMAAAAAAAAAAAAAAAAAAAAAAAAAAK6UQCA+sOO/QJA/RAAAAAAAAAAAAAAAAEBfQAEAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAADgAAAAAAAAAAAAAAABAWkAAAAAAAAAAAAQAAAAAAAAABQAAAAAAAAAEAAAAAAAAAAAAACBxNjxAULgehetRuD8MAAAAAAAAAAAAAAAAADRAAQAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAACwAAAAAAAAAAAAAAAAAzQAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAEAAAAAAAAAAAAAAAAA8D8AAAAAAAAAAAcAAAAAAAAADAAAAAAAAAAKAAAAAAAAAAAAAMCzAxdADIuF9m/F0z9GAAAAAAAAAAAAAAAAgFtAAAAAAAAAAAAIAAAAAAAAAAsAAAAAAAAAAwAAAAAAAAAAAAAgEhEkQGqIpsTiAN8/IAAAAAAAAAAAAAAAAIBJQAAAAAAAAAAACQAAAAAAAAAKAAAAAAAAAAIAAAAAAAAAAAAAcEPmMkCogtJ9PFPEPwwAAAAAAAAAAAAAAAAAN0ABAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAAKAAAAAAAAAAAAAAAAADVAAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAAgAAAAAAAAAAAAAAAAAAQAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAABQAAAAAAAAAAAAAAAAAPEAAAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAAmAAAAAAAAAAAAAAAAgE1AAAAAAAAAAACVKQAAAAAAAABojmgrKYGUfZQoaC5oMWgySw1LAUsCh5RoNGg1aDZoWGg+iGg/SxB1Yg3/////////////////YnIFMbmC2D/PRn1no77jP/yp8dJNYoA/WDm0yHa+7z8AAAAAAAAAAAAAAAAAAPA/mpmZmZmZqT9mZmZmZmbuPwAAAAAAAAAAAAAAAAAA8D8AAAAAAADwPwAAAAAAAAAA5ClBnhLk6T9wWPuGtW/IP9PS0tLS0uI/WlpaWlpa2j9kIQtZyEK2P9Ob3vSmN+0/AAAAAAAAAAAAAAAAAADwPwAAAAAAAPA/AAAAAAAAAAAAAAAAAADwPwAAAAAAAAAAAAAAAAAA8D8AAAAAAAAAAJWGAAAAAAAAAHViaBxoHXViaAopgZR9lChoDWgOaA9oEGgRSwpoEksCaBNLAWgURwAAAAAAAAAAaBVoJ2gWTmgXSv5JXWZoGEcAAAAAAAAAAGgZTmgaRwAAAAAAAAAAaBtOaEBLDGhCSwFoQ2grKYGUfZQoaC5oMWgySwKFlGg0aDVoNmhYaD6IaD9LEHViEP////////////////////8AAAAAAAAAAAAAAAAAAPA/lUIAAAAAAAAAaExoXGhJQwgCAAAAAAAAAJSGlFKUaGBLA2hhaGRLDGgrKYGUfZQoaC5oMWgySwGFlGg0aDVoNmhJaD6IaD9LEHViBP////8CAAAAAAAAAJU2AAAAAAAAAEsBh5RSlH2UKGgRSwdoa0sfaGxoKymBlH2UKGguaDFoMksfhZRoNGg1aDZocmg+iGg/SxB1Ygj//////////wEAAAAAAAAAFAAAAAAAAAAKAAAAAAAAAAAAANA+rBhAsILgUCHV3z+YAAAAAAAAAAAAAAAAYG1AAQAAAAAAAAACAAAAAAAAAAUAAAAAAAAABQAAAAAAAAAAAABwjP7TP5wyim+6Vds/awAAAAAAAAAAAAAAAKBkQAAAAAAAAAAAAwAAAAAAAAAEAAAAAAAAAAkAAAAAAAAAAAAAoCh4BUDYh8b60FjPPwYAAAAAAAAAAAAAAAAALEAAAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAABAAAAAAAAAAAAAAAAAABAAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAABQAAAAAAAAAAAAAAAAAoQAAAAAAAAAAABgAAAAAAAAAHAAAAAAAAAAEAAAAAAAAAAAAAEOaVQkASvyY1YoXYP2UAAAAAAAAAAAAAAADgYkAAAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAAEAAAAAAAAAAAAAAAAABRAAAAAAAAAAAAIAAAAAAAAAA8AAAAAAAAACQAAAAAAAAAAAACAL2EIQHiiqiDY3dY/YQAAAAAAAAAAAAAAAEBiQAEAAAAAAAAACQAAAAAAAAAOAAAAAAAAAAMAAAAAAAAAAAAAoPiXL0AgN5u2uEKyP0MAAAAAAAAAAAAAAAAAW0ABAAAAAAAAAAoAAAAAAAAADQAAAAAAAAAEAAAAAAAAAAAAAFC8Gz9AIDV4AMPnqz9CAAAAAAAAAAAAAAAAwFpAAQAAAAAAAAALAAAAAAAAAAwAAAAAAAAAAgAAAAAAAAAAAADgfr48QECU8iGqUZM/QQAAAAAAAAAAAAAAAEBaQAEAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAEAAAAAAAAAAAAAAAAAAWkAAAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAABAAAAAAAAAAAAAAAAAPA/AAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAAQAAAAAAAAAAAAAAAAAAQAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAEAAAAAAAAAAAAAAAAA8D8AAAAAAAAAABAAAAAAAAAAEwAAAAAAAAAHAAAAAAAAAAAAADCHPjhAmuj4eTRG1T8eAAAAAAAAAAAAAAAAAENAAQAAAAAAAAARAAAAAAAAABIAAAAAAAAAAwAAAAAAAAAAAAAA6+sTQAAAAAAAAL4/GgAAAAAAAAAAAAAAAABAQAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAEAAAAAAAAAAAAAAAAAAEAAAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAAZAAAAAAAAAAAAAAAAAD5AAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAABAAAAAAAAAAAAAAAAAAYQAAAAAAAAAAAFQAAAAAAAAAaAAAAAAAAAAgAAAAAAAAAAAAAIJEm4z9i6Gi6ZC7SPy0AAAAAAAAAAAAAAACAUUAAAAAAAAAAABYAAAAAAAAAFwAAAAAAAAALAAAAAAAAAAAAALDDylJA0rOVd1k73T8LAAAAAAAAAAAAAAAAADFAAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAABAAAAAAAAAAAAAAAAAAgQAAAAAAAAAAAGAAAAAAAAAAZAAAAAAAAAAUAAAAAAAAAAAAAEKFn6z8cx3Ecx3HcPwcAAAAAAAAAAAAAAAAAIkABAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAAFAAAAAAAAAAAAAAAAABhAAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAAgAAAAAAAAAAAAAAAAAIQAAAAAAAAAAAGwAAAAAAAAAcAAAAAAAAAAgAAAAAAAAAAAAAgO3L+j/QTzRSyvSiPyIAAAAAAAAAAAAAAACASkABAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAAbAAAAAAAAAAAAAAAAgEVAAAAAAAAAAAAdAAAAAAAAAB4AAAAAAAAAAwAAAAAAAAAAAAAwxJ8qQAzXo3A9Csc/BwAAAAAAAAAAAAAAAAAkQAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAEAAAAAAAAAAAAAAAAA8D8AAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAAGAAAAAAAAAAAAAAAAACJAAAAAAAAAAACVKQAAAAAAAABojmgrKYGUfZQoaC5oMWgySx9LAUsCh5RoNGg1aDZoWGg+iGg/SxB1Yg3/////////////////qizFIWOv3T+raR1vTijhP8hTgjwlyNM/HNa+Ye0b5j/btm3btm3rP5IkSZIkScI/AAAAAAAAAAAAAAAAAADwPwAAAAAAAPA/AAAAAAAAAACEHkIPoYfQP77wXngvvOc/AAAAAAAA8D8AAAAAAAAAAO7cuXPnzs0/xIgRI0aM6D9oL6G9hPaiPwntJbSX0O4/H5lA79S1nD83+4VYURrvPxQ4gRM4gYM/IPuxH/ux7z8AAAAAAAAAAAAAAAAAAPA/AAAAAAAA8D8AAAAAAAAAAAAAAAAAAPA/AAAAAAAAAAAAAAAAAADwPwAAAAAAAAAANpTXUF5D6T8or6G8hvLKPwAAAAAAAO4/AAAAAAAAsD8AAAAAAAAAAAAAAAAAAPA/AAAAAAAA8D8AAAAAAAAAAAAAAAAAAAAAAAAAAAAA8D87qIM6qIPqPxZf8RVf8cU/l5aWlpaW1j+1tLS0tLTkPwAAAAAAAAAAAAAAAAAA8D9VVVVVVVXlP1VVVVVVVdU/AAAAAAAA8D8AAAAAAAAAAAAAAAAAAAAAAAAAAAAA8D86pCYYb2XvP8F4K/scUpM/AAAAAAAA8D8AAAAAAAAAAM3MzMzMzOw/mpmZmZmZuT8AAAAAAAAAAAAAAAAAAPA/AAAAAAAA8D8AAAAAAAAAAJWGAAAAAAAAAHViaBxoHXViaAopgZR9lChoDWgOaA9oEGgRSwpoEksCaBNLAWgURwAAAAAAAAAAaBVoJ2gWTmgXSqnetSNoGEcAAAAAAAAAAGgZTmgaRwAAAAAAAAAAaBtOaEBLDGhCSwFoQ2grKYGUfZQoaC5oMWgySwKFlGg0aDVoNmhYaD6IaD9LEHViEP////////////////////8AAAAAAAAAAAAAAAAAAPA/lUIAAAAAAAAAaExoXGhJQwgCAAAAAAAAAJSGlFKUaGBLA2hhaGRLDGgrKYGUfZQoaC5oMWgySwGFlGg0aDVoNmhJaD6IaD9LEHViBP////8CAAAAAAAAAJU2AAAAAAAAAEsBh5RSlH2UKGgRSwJoa0sFaGxoKymBlH2UKGguaDFoMksFhZRoNGg1aDZocmg+iGg/SxB1Ygj//////////wEAAAAAAAAABAAAAAAAAAACAAAAAAAAAAAAACC6HzRAjluqAklK3z+VAAAAAAAAAAAAAAAAYG1AAQAAAAAAAAACAAAAAAAAAAMAAAAAAAAABAAAAAAAAAAAAACADhc+QIADfPRs5Y0/UQAAAAAAAAAAAAAAAABhQAEAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAFAAAAAAAAAAAAAAAADgYEAAAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAABAAAAAAAAAAAAAAAAAPA/AAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAARAAAAAAAAAAAAAAAAMBYQAAAAAAAAAAAlSkAAAAAAAAAaI5oKymBlH2UKGguaDFoMksFSwFLAoeUaDRoNWg2aFhoPohoP0sQdWIN/////////////////23UdzbqO9s/yhXE5Api4j8eHh4eHh5+P8TDw8PDw+8/AAAAAAAAAAAAAAAAAADwPwAAAAAAAPA/AAAAAAAAAAAAAAAAAADwPwAAAAAAAAAAlYYAAAAAAAAAdWJoHGgddWJoCimBlH2UKGgNaA5oD2gQaBFLCmgSSwJoE0sBaBRHAAAAAAAAAABoFWgnaBZOaBdK/0fyC2gYRwAAAAAAAAAAaBlOaBpHAAAAAAAAAABoG05oQEsMaEJLAWhDaCspgZR9lChoLmgxaDJLAoWUaDRoNWg2aFhoPohoP0sQdWIQ/////////////////////wAAAAAAAAAAAAAAAAAA8D+VQgAAAAAAAABoTGhcaElDCAIAAAAAAAAAlIaUUpRoYEsDaGFoZEsMaCspgZR9lChoLmgxaDJLAYWUaDRoNWg2aEloPohoP0sQdWIE/////wIAAAAAAAAAlTYAAAAAAAAASwGHlFKUfZQoaBFLBmhrSx9obGgrKYGUfZQoaC5oMWgySx+FlGg0aDVoNmhyaD6IaD9LEHViCP//////////AQAAAAAAAAASAAAAAAAAAAgAAAAAAAAAAAAAECNp5z/uK1M6qv7fP5EAAAAAAAAAAAAAAABgbUABAAAAAAAAAAIAAAAAAAAACwAAAAAAAAAEAAAAAAAAAAAAAHDDGzFAAAAAAADg3D9LAAAAAAAAAAAAAAAAAGBAAQAAAAAAAAADAAAAAAAAAAQAAAAAAAAAAQAAAAAAAAAAAACgVydLQMDknqC4bMo/LwAAAAAAAAAAAAAAAEBTQAEAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAACAAAAAAAAAAAAAAAAAAS0AAAAAAAAAAAAUAAAAAAAAABgAAAAAAAAAJAAAAAAAAAAAAANC1NgdA/sO7vNp83j8PAAAAAAAAAAAAAAAAADdAAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAABwAAAAAAAAAAAAAAAAAoQAAAAAAAAAAABwAAAAAAAAAKAAAAAAAAAAcAAAAAAAAAAAAAkPTrPUAicGMZlArTPwgAAAAAAAAAAAAAAAAAJkABAAAAAAAAAAgAAAAAAAAACQAAAAAAAAAFAAAAAAAAAAAAAIC18tE/DNejcD0Kxz8HAAAAAAAAAAAAAAAAACRAAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAAQAAAAAAAAAAAAAAAADwPwAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAYAAAAAAAAAAAAAAAAAIkAAAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAABAAAAAAAAAAAAAAAAAPA/AAAAAAAAAAAMAAAAAAAAABEAAAAAAAAAAgAAAAAAAAAAAADwbyk6QNBc6XUCj9s/HAAAAAAAAAAAAAAAAIBJQAAAAAAAAAAADQAAAAAAAAAOAAAAAAAAAAoAAAAAAAAAAAAAYJT28T96FK5H4XrUPwsAAAAAAAAAAAAAAAAANEAAAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAABAAAAAAAAAAAAAAAAAABAAAAAAAAAAAAPAAAAAAAAABAAAAAAAAAAAQAAAAAAAAAAAABQ+BBDQODp1vywSMk/CgAAAAAAAAAAAAAAAAAyQAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAIAAAAAAAAAAAAAAAAAAEAAAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAAIAAAAAAAAAAAAAAAAADBAAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAEQAAAAAAAAAAAAAAAAA/QAAAAAAAAAAAEwAAAAAAAAAYAAAAAAAAAAMAAAAAAAAAAAAAoFZcJUB4WsJsANXaP0YAAAAAAAAAAAAAAADAWkAAAAAAAAAAABQAAAAAAAAAFwAAAAAAAAAKAAAAAAAAAAAAAID5sRtAXg8Zo5bA2T8fAAAAAAAAAAAAAAAAgEVAAQAAAAAAAAAVAAAAAAAAABYAAAAAAAAAAgAAAAAAAAAAAAAIe843QGyn4x9cmMQ/GQAAAAAAAAAAAAAAAABBQAEAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAABcAAAAAAAAAAAAAAAAAP0AAAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAACAAAAAAAAAAAAAAAAAAhAAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAABgAAAAAAAAAAAAAAAAAiQAAAAAAAAAAAGQAAAAAAAAAaAAAAAAAAAAUAAAAAAAAAAAAAsHaL8j8AAAAAAICfPycAAAAAAAAAAAAAAAAAUEABAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAAiAAAAAAAAAAAAAAAAAExAAAAAAAAAAAAbAAAAAAAAAB4AAAAAAAAABwAAAAAAAAAAAACQ3ZMdQAAAAAAAAMw/BQAAAAAAAAAAAAAAAAAgQAAAAAAAAAAAHAAAAAAAAAAdAAAAAAAAAAUAAAAAAAAAAAAAgLqo9D8cx3Ecx3HcPwIAAAAAAAAAAAAAAAAACEAAAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAABAAAAAAAAAAAAAAAAAPA/AAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAAQAAAAAAAAAAAAAAAAAAQAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAMAAAAAAAAAAAAAAAAAFEAAAAAAAAAAAJUpAAAAAAAAAGiOaCspgZR9lChoLmgxaDJLH0sBSwKHlGg0aDVoNmhYaD6IaD9LEHViDf////////////////9ax5sTSjTgP0txyNhrl98/AAAAAAAA1j8AAAAAAADlPzWwd0wN7L0/+QlxVn5C7D8AAAAAAAAAAAAAAAAAAPA/kYUsZCEL2T84velNb3rjPwAAAAAAAAAAAAAAAAAA8D8vuuiiiy7qP0YXXXTRRcc/zczMzMzM7D+amZmZmZm5PwAAAAAAAAAAAAAAAAAA8D8AAAAAAADwPwAAAAAAAAAAAAAAAAAAAAAAAAAAAADwP/b19fX19eU/FBQUFBQU1D+amZmZmZnJP5qZmZmZmek/AAAAAAAA8D8AAAAAAAAAABzHcRzHcbw/HMdxHMdx7D8AAAAAAADwPwAAAAAAAAAAAAAAAAAAAAAAAAAAAADwPwAAAAAAAPA/AAAAAAAAAACgd+paDm7mP78QK0rjI9M/d8QdcUfc0T/EHXFH3BHnP5eWlpaWlrY/LS0tLS0t7T8AAAAAAAAAAAAAAAAAAPA/AAAAAAAA8D8AAAAAAAAAAAAAAAAAAPA/AAAAAAAAAAAAAAAAAIDvPwAAAAAAAJA/AAAAAAAA8D8AAAAAAAAAAAAAAAAAAOw/AAAAAAAAwD9VVVVVVVXlP1VVVVVVVdU/AAAAAAAAAAAAAAAAAADwPwAAAAAAAPA/AAAAAAAAAAAAAAAAAADwPwAAAAAAAAAAlYYAAAAAAAAAdWJoHGgddWJoCimBlH2UKGgNaA5oD2gQaBFLCmgSSwJoE0sBaBRHAAAAAAAAAABoFWgnaBZOaBdK2/3JSmgYRwAAAAAAAAAAaBlOaBpHAAAAAAAAAABoG05oQEsMaEJLAWhDaCspgZR9lChoLmgxaDJLAoWUaDRoNWg2aFhoPohoP0sQdWIQ/////////////////////wAAAAAAAAAAAAAAAAAA8D+VQgAAAAAAAABoTGhcaElDCAIAAAAAAAAAlIaUUpRoYEsDaGFoZEsMaCspgZR9lChoLmgxaDJLAYWUaDRoNWg2aEloPohoP0sQdWIE/////wIAAAAAAAAAlTYAAAAAAAAASwGHlFKUfZQoaBFLBGhrSw1obGgrKYGUfZQoaC5oMWgySw2FlGg0aDVoNmhyaD6IaD9LEHViCP//////////AQAAAAAAAAAIAAAAAAAAAAIAAAAAAAAAAAAA4AP6M0COW6oCSUrfP5IAAAAAAAAAAAAAAABgbUABAAAAAAAAAAIAAAAAAAAAAwAAAAAAAAAKAAAAAAAAAAAAAIBW48Y/YBP+2CjknT9UAAAAAAAAAAAAAAAA4GBAAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAAQAAAAAAAAAAAAAAAADwPwAAAAAAAAAABAAAAAAAAAAFAAAAAAAAAAkAAAAAAAAAAAAAcFfVCUAAChcMzFaOP1MAAAAAAAAAAAAAAADAYEABAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAABQAAAAAAAAAAAAAAAAQGBAAAAAAAAAAAAGAAAAAAAAAAcAAAAAAAAACgAAAAAAAAAAAABw/vsdQAAAAAAAANg/AwAAAAAAAAAAAAAAAAAQQAEAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAIAAAAAAAAAAAAAAAAACEAAAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAABAAAAAAAAAAAAAAAAAPA/AAAAAAAAAAAJAAAAAAAAAAwAAAAAAAAAAQAAAAAAAAAAAACQkZxJQHCjAbwFEqQ/PgAAAAAAAAAAAAAAAABZQAAAAAAAAAAACgAAAAAAAAALAAAAAAAAAAAAAAAAAAAAAAAAAACkkkDQBabyTji3PxcAAAAAAAAAAAAAAAAARUAAAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAABAAAAAAAAAAAAAAAAAABAAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAFgAAAAAAAAAAAAAAAABEQAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAACcAAAAAAAAAAAAAAAAATUAAAAAAAAAAAJUpAAAAAAAAAGiOaCspgZR9lChoLmgxaDJLDUsBSwKHlGg0aDVoNmhYaD6IaD9LEHViDf////////////////9t1Hc26jvbP8oVxOQKYuI/dOUByTpXjj9q+NsUo4bvPwAAAAAAAPA/AAAAAAAAAABnt/CrMZF+P5EeqJzdwu8/AAAAAAAAAAAAAAAAAADwPwAAAAAAANA/AAAAAAAA6D8AAAAAAAAAAAAAAAAAAPA/AAAAAAAA8D8AAAAAAAAAAFyPwvUoXO8/exSuR+F6lD+e53me53nuPxiGYRiGYag/AAAAAAAAAAAAAAAAAADwPwAAAAAAAPA/AAAAAAAAAAAAAAAAAADwPwAAAAAAAAAAlYYAAAAAAAAAdWJoHGgddWJoCimBlH2UKGgNaA5oD2gQaBFLCmgSSwJoE0sBaBRHAAAAAAAAAABoFWgnaBZOaBdKuwpIeWgYRwAAAAAAAAAAaBlOaBpHAAAAAAAAAABoG05oQEsMaEJLAWhDaCspgZR9lChoLmgxaDJLAoWUaDRoNWg2aFhoPohoP0sQdWIQ/////////////////////wAAAAAAAAAAAAAAAAAA8D+VQgAAAAAAAABoTGhcaElDCAIAAAAAAAAAlIaUUpRoYEsDaGFoZEsMaCspgZR9lChoLmgxaDJLAYWUaDRoNWg2aEloPohoP0sQdWIE/////wIAAAAAAAAAlTYAAAAAAAAASwGHlFKUfZQoaBFLBWhrSxlobGgrKYGUfZQoaC5oMWgySxmFlGg0aDVoNmhyaD6IaD9LEHViCP//////////AQAAAAAAAAAOAAAAAAAAAAoAAAAAAAAAAAAAwH6ZGkCOW6oCSUrfP5YAAAAAAAAAAAAAAABgbUABAAAAAAAAAAIAAAAAAAAABwAAAAAAAAAJAAAAAAAAAAAAALAUWQhASPXsglE22j9vAAAAAAAAAAAAAAAAwGVAAQAAAAAAAAADAAAAAAAAAAYAAAAAAAAAAQAAAAAAAAAAAACw2mRCQCAfy3zZg5A/TwAAAAAAAAAAAAAAAMBeQAAAAAAAAAAABAAAAAAAAAAFAAAAAAAAAAAAAAAAAAAAAAAAAAAIm0AAAAAAAADYPwMAAAAAAAAAAAAAAAAAEEAAAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAABAAAAAAAAAAAAAAAAAPA/AAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAAgAAAAAAAAAAAAAAAAAIQAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAEwAAAAAAAAAAAAAAADAXUAAAAAAAAAAAAgAAAAAAAAACQAAAAAAAAAFAAAAAAAAAAAAAFCcFOs/YCfwuIFKsz8gAAAAAAAAAAAAAAAAgElAAQAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAFgAAAAAAAAAAAAAAAIBBQAAAAAAAAAAACgAAAAAAAAALAAAAAAAAAAoAAAAAAAAAAAAAEEjF/j8AAAAAAADMPwoAAAAAAAAAAAAAAAAAMEAAAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAABAAAAAAAAAAAAAAAAAPA/AAAAAAAAAAAMAAAAAAAAAA0AAAAAAAAAAgAAAAAAAAAAAABIdI43QIjKDlOX278/CQAAAAAAAAAAAAAAAAAuQAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAEAAAAAAAAAAAAAAAAA8D8AAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAAIAAAAAAAAAAAAAAAAACxAAAAAAAAAAAAPAAAAAAAAABQAAAAAAAAAAwAAAAAAAAAAAABAQZcdQEw9Hd9t69I/JwAAAAAAAAAAAAAAAIBOQAAAAAAAAAAAEAAAAAAAAAARAAAAAAAAAAcAAAAAAAAAAAAAEGqtIkC0Q+DGMijFPwYAAAAAAAAAAAAAAAAAJkAAAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAACAAAAAAAAAAAAAAAAABRAAAAAAAAAAAASAAAAAAAAABMAAAAAAAAACQAAAAAAAAAAAACw+jkHQHIcx3Ecx9E/BAAAAAAAAAAAAAAAAAAYQAEAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAMAAAAAAAAAAAAAAAAAFEAAAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAABAAAAAAAAAAAAAAAAAPA/AAAAAAAAAAAVAAAAAAAAABgAAAAAAAAAAAAAAAAAAAAAAAAAAAiOQHCjAbwFEqQ/IQAAAAAAAAAAAAAAAABJQAAAAAAAAAAAFgAAAAAAAAAXAAAAAAAAAAoAAAAAAAAAAAAAgBYeIUAAAAAAAADYPwMAAAAAAAAAAAAAAAAAEEAAAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAABAAAAAAAAAAAAAAAAAPA/AAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAAgAAAAAAAAAAAAAAAAAIQAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAB4AAAAAAAAAAAAAAAAAR0AAAAAAAAAAAJUpAAAAAAAAAGiOaCspgZR9lChoLmgxaDJLGUsBSwKHlGg0aDVoNmhYaD6IaD9LEHViDf////////////////9t1Hc26jvbP8oVxOQKYuI/vEAmxQtk0j+i32wd+s3mP6cQaAqBpoA/vV/W+2W97z8AAAAAAADQPwAAAAAAAOg/AAAAAAAA8D8AAAAAAAAAAAAAAAAAAAAAAAAAAAAA8D8AAAAAAAAAAAAAAAAAAPA/v76+vr6+7j8UFBQUFBSkPwAAAAAAAPA/AAAAAAAAAAAAAAAAAADsPwAAAAAAAMA/AAAAAAAAAAAAAAAAAADwP97d3d3d3e0/ERERERERsT8AAAAAAAAAAAAAAAAAAPA/AAAAAAAA8D8AAAAAAAAAAPwUlwzBOuo/EayjzfsUxz9GF1100UW3PxdddNFFF+0/AAAAAAAAAAAAAAAAAADwP1VVVVVVVcU/q6qqqqqq6j8AAAAAAAAAAAAAAAAAAPA/AAAAAAAA8D8AAAAAAAAAAFyPwvUoXO8/exSuR+F6lD8AAAAAAADoPwAAAAAAANA/AAAAAAAAAAAAAAAAAADwPwAAAAAAAPA/AAAAAAAAAAAAAAAAAADwPwAAAAAAAAAAlYYAAAAAAAAAdWJoHGgddWJoCimBlH2UKGgNaA5oD2gQaBFLCmgSSwJoE0sBaBRHAAAAAAAAAABoFWgnaBZOaBdKz+PJXWgYRwAAAAAAAAAAaBlOaBpHAAAAAAAAAABoG05oQEsMaEJLAWhDaCspgZR9lChoLmgxaDJLAoWUaDRoNWg2aFhoPohoP0sQdWIQ/////////////////////wAAAAAAAAAAAAAAAAAA8D+VQgAAAAAAAABoTGhcaElDCAIAAAAAAAAAlIaUUpRoYEsDaGFoZEsMaCspgZR9lChoLmgxaDJLAYWUaDRoNWg2aEloPohoP0sQdWIE/////wIAAAAAAAAAlTYAAAAAAAAASwGHlFKUfZQoaBFLAmhrSwdobGgrKYGUfZQoaC5oMWgySweFlGg0aDVoNmhyaD6IaD9LEHViCP//////////AQAAAAAAAAAEAAAAAAAAAAkAAAAAAAAAAAAAMNNpB0CkaOsplb7fP5QAAAAAAAAAAAAAAABgbUAAAAAAAAAAAAIAAAAAAAAAAwAAAAAAAAALAAAAAAAAAAAAAMB4CQJA4IYXyuxykj9HAAAAAAAAAAAAAAAAgFtAAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAAQAAAAAAAAAAAAAAAADwPwAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAEYAAAAAAAAAAAAAAABAW0AAAAAAAAAAAAUAAAAAAAAABgAAAAAAAAACAAAAAAAAAAAAAHBD5jJAXOhKBKp/0D9NAAAAAAAAAAAAAAAAQF9AAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAACAAAAAAAAAAAAAAAAAAzQAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAEUAAAAAAAAAAAAAAACAWkAAAAAAAAAAAJUpAAAAAAAAAGiOaCspgZR9lChoLmgxaDJLB0sBSwKHlGg0aDVoNmhYaD6IaD9LEHViDf////////////////8OGXvt8iPdP3lzQokGbuE/nhLkKUGegj+2b1j7hrXvPwAAAAAAAPA/AAAAAAAAAAAAAAAAAAAAAAAAAAAAAPA/iUFg5dAi6z/b+X5qvHTDPwAAAAAAAAAAAAAAAAAA8D8AAAAAAADwPwAAAAAAAAAAlYYAAAAAAAAAdWJoHGgddWJoCimBlH2UKGgNaA5oD2gQaBFLCmgSSwJoE0sBaBRHAAAAAAAAAABoFWgnaBZOaBdKDueWO2gYRwAAAAAAAAAAaBlOaBpHAAAAAAAAAABoG05oQEsMaEJLAWhDaCspgZR9lChoLmgxaDJLAoWUaDRoNWg2aFhoPohoP0sQdWIQ/////////////////////wAAAAAAAAAAAAAAAAAA8D+VQgAAAAAAAABoTGhcaElDCAIAAAAAAAAAlIaUUpRoYEsDaGFoZEsMaCspgZR9lChoLmgxaDJLAYWUaDRoNWg2aEloPohoP0sQdWIE/////wIAAAAAAAAAlTYAAAAAAAAASwGHlFKUfZQoaBFLBmhrSxdobGgrKYGUfZQoaC5oMWgySxeFlGg0aDVoNmhyaD6IaD9LEHViCP//////////AQAAAAAAAAASAAAAAAAAAAMAAAAAAAAAAAAAUDySJUACmCijG2bdP5MAAAAAAAAAAAAAAABgbUABAAAAAAAAAAIAAAAAAAAAEQAAAAAAAAAEAAAAAAAAAAAAABAi0ThANBWiDZ8/xj9ZAAAAAAAAAAAAAAAAgGNAAQAAAAAAAAADAAAAAAAAAAgAAAAAAAAABQAAAAAAAAAAAADwnI7YPxjLkocjErc/VAAAAAAAAAAAAAAAAIBiQAAAAAAAAAAABAAAAAAAAAAFAAAAAAAAAAsAAAAAAAAAAAAAiMJkV0C8y9rp+AfXPwsAAAAAAAAAAAAAAAAAMUAAAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAAFAAAAAAAAAAAAAAAAACRAAAAAAAAAAAAGAAAAAAAAAAcAAAAAAAAAAgAAAAAAAAAAAADQ30k2QNaHxvrQWN8/BgAAAAAAAAAAAAAAAAAcQAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAMAAAAAAAAAAAAAAAAACEAAAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAADAAAAAAAAAAAAAAAAABBAAAAAAAAAAAAJAAAAAAAAAA4AAAAAAAAAAwAAAAAAAAAAAAAgEhEkQPB63k7R6aY/SQAAAAAAAAAAAAAAAGBgQAEAAAAAAAAACgAAAAAAAAALAAAAAAAAAAoAAAAAAAAAAAAAkDhXIUAguxm6N6aQP0QAAAAAAAAAAAAAAACAXkABAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAABCAAAAAAAAAAAAAAAAAF5AAAAAAAAAAAAMAAAAAAAAAA0AAAAAAAAAAgAAAAAAAAAAAAB4EkgzQAAAAAAAAOA/AgAAAAAAAAAAAAAAAAAAQAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAEAAAAAAAAAAAAAAAAA8D8AAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAABAAAAAAAAAAAAAAAAAPA/AAAAAAAAAAAPAAAAAAAAABAAAAAAAAAABAAAAAAAAAAAAABQpMsxQKQMPN2aH9Y/BQAAAAAAAAAAAAAAAAAiQAEAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAQAAAAAAAAAAAAAAAAAHEAAAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAABAAAAAAAAAAAAAAAAAABAAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAABQAAAAAAAAAAAAAAAAAgQAAAAAAAAAAAEwAAAAAAAAAWAAAAAAAAAAEAAAAAAAAAAAAAwJtxSkCkK9iqm03MPzoAAAAAAAAAAAAAAADAU0AAAAAAAAAAABQAAAAAAAAAFQAAAAAAAAACAAAAAAAAAAAAANAkoDRAiMb60Fgf2j8XAAAAAAAAAAAAAAAAgEFAAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAABQAAAAAAAAAAAAAAAAAkQAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAABIAAAAAAAAAAAAAAAAAOUAAAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAAjAAAAAAAAAAAAAAAAAEZAAAAAAAAAAACVKQAAAAAAAABojmgrKYGUfZQoaC5oMWgySxdLAUsCh5RoNGg1aDZoWGg+iGg/SxB1Yg3/////////////////jzcnlGjg1j85ZOy1y4/kP9mJndiJnbg/xU7sxE7s7D92gynyWTeoP8ln3WCKfO4/Hh4eHh4ezj94eHh4eHjoPwAAAAAAAAAAAAAAAAAA8D+SJEmSJEniP9u2bdu2bds/AAAAAAAAAAAAAAAAAADwPwAAAAAAAPA/AAAAAAAAAADVsbc2THOXP3FCSp5lRO8/O9q8T3HJgD+XDME62rzvPwAAAAAAAAAAAAAAAAAA8D8AAAAAAADgPwAAAAAAAOA/AAAAAAAAAAAAAAAAAADwPwAAAAAAAPA/AAAAAAAAAAAcx3Ecx3HMPzmO4ziO4+g/AAAAAAAAAAAAAAAAAADwPwAAAAAAAPA/AAAAAAAAAAAAAAAAAADwPwAAAAAAAAAA5ne1uAnz6z9oICod2TPAP7dt27Zt2+Y/kiRJkiRJ0j8AAAAAAAAAAAAAAAAAAPA/AAAAAAAA8D8AAAAAAAAAAAAAAAAAAPA/AAAAAAAAAACVhgAAAAAAAAB1YmgcaB11YmgKKYGUfZQoaA1oDmgPaBBoEUsKaBJLAmgTSwFoFEcAAAAAAAAAAGgVaCdoFk5oF0q9AMF0aBhHAAAAAAAAAABoGU5oGkcAAAAAAAAAAGgbTmhASwxoQksBaENoKymBlH2UKGguaDFoMksChZRoNGg1aDZoWGg+iGg/SxB1YhD/////////////////////AAAAAAAAAAAAAAAAAADwP5VCAAAAAAAAAGhMaFxoSUMIAgAAAAAAAACUhpRSlGhgSwNoYWhkSwxoKymBlH2UKGguaDFoMksBhZRoNGg1aDZoSWg+iGg/SxB1YgT/////AgAAAAAAAACVNgAAAAAAAABLAYeUUpR9lChoEUsGaGtLE2hsaCspgZR9lChoLmgxaDJLE4WUaDRoNWg2aHJoPohoP0sQdWII//////////8BAAAAAAAAAAwAAAAAAAAACgAAAAAAAAAAAACAcGcQQO4rUzqq/t8/mAAAAAAAAAAAAAAAAGBtQAAAAAAAAAAAAgAAAAAAAAADAAAAAAAAAAkAAAAAAAAAAAAAsP6cB0AAAAAAAIDTP0oAAAAAAAAAAAAAAAAAXEABAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAA1AAAAAAAAAAAAAAAAwFRAAAAAAAAAAAAEAAAAAAAAAAsAAAAAAAAAAwAAAAAAAAAAAABASpAjQIpj8a/Okdk/FQAAAAAAAAAAAAAAAAA9QAAAAAAAAAAABQAAAAAAAAAGAAAAAAAAAAkAAAAAAAAAAAAAwCQACEB6FK5H4XrUPwgAAAAAAAAAAAAAAAAAJEAAAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAABAAAAAAAAAAAAAAAAAPA/AAAAAAAAAAAHAAAAAAAAAAoAAAAAAAAACAAAAAAAAAAAAADgLynkP+Dp1vywSMk/BwAAAAAAAAAAAAAAAAAiQAEAAAAAAAAACAAAAAAAAAAJAAAAAAAAAAcAAAAAAAAAAAAA/CrXMUAAAAAAAADYPwQAAAAAAAAAAAAAAAAAEEAAAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAABAAAAAAAAAAAAAAAAAPA/AAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAAwAAAAAAAAAAAAAAAAAIQAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAMAAAAAAAAAAAAAAAAAFEAAAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAANAAAAAAAAAAAAAAAAADNAAAAAAAAAAAANAAAAAAAAABIAAAAAAAAACQAAAAAAAAAAAADAqtQHQNb9f5R4utQ/TgAAAAAAAAAAAAAAAMBeQAAAAAAAAAAADgAAAAAAAAAPAAAAAAAAAAQAAAAAAAAAAAAAYK2pNEAgpdtXVu+yPxQAAAAAAAAAAAAAAAAAOkABAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAASAAAAAAAAAAAAAAAAADhAAAAAAAAAAAAQAAAAAAAAABEAAAAAAAAAAwAAAAAAAAAAAAAAJ80NQAAAAAAAAOA/AgAAAAAAAAAAAAAAAAAAQAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAEAAAAAAAAAAAAAAAAA8D8AAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAABAAAAAAAAAAAAAAAAAPA/AAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAOgAAAAAAAAAAAAAAAEBYQAAAAAAAAAAAlSkAAAAAAAAAaI5oKymBlH2UKGguaDFoMksTSwFLAoeUaDRoNWg2aFhoPohoP0sQdWIN/////////////////1rHmxNKNOA/S3HI2GuX3z8AAAAAAADIPwAAAAAAAOo/AAAAAAAAAAAAAAAAAADwPzXCck8jLOc/lnsaYbmn0T+amZmZmZnJP5qZmZmZmek/AAAAAAAA8D8AAAAAAAAAABzHcRzHcbw/HMdxHMdx7D8AAAAAAADQPwAAAAAAAOg/AAAAAAAA8D8AAAAAAAAAAAAAAAAAAAAAAAAAAAAA8D8AAAAAAAAAAAAAAAAAAPA/AAAAAAAA8D8AAAAAAAAAAH9Z75f1fuk/BJpCoCkEyj8UO7ETO7GjP0/sxE7sxO4/AAAAAAAAAAAAAAAAAADwPwAAAAAAAOA/AAAAAAAA4D8AAAAAAADwPwAAAAAAAAAAAAAAAAAAAAAAAAAAAADwPwAAAAAAAPA/AAAAAAAAAACVhgAAAAAAAAB1YmgcaB11YmgKKYGUfZQoaA1oDmgPaBBoEUsKaBJLAmgTSwFoFEcAAAAAAAAAAGgVaCdoFk5oF0q9+zEXaBhHAAAAAAAAAABoGU5oGkcAAAAAAAAAAGgbTmhASwxoQksBaENoKymBlH2UKGguaDFoMksChZRoNGg1aDZoWGg+iGg/SxB1YhD/////////////////////AAAAAAAAAAAAAAAAAADwP5VCAAAAAAAAAGhMaFxoSUMIAgAAAAAAAACUhpRSlGhgSwNoYWhkSwxoKymBlH2UKGguaDFoMksBhZRoNGg1aDZoSWg+iGg/SxB1YgT/////AgAAAAAAAACVNgAAAAAAAABLAYeUUpR9lChoEUsDaGtLB2hsaCspgZR9lChoLmgxaDJLB4WUaDRoNWg2aHJoPohoP0sQdWII//////////8BAAAAAAAAAAIAAAAAAAAACQAAAAAAAAAAAABQ35kGQEpKH7Kf3t8/mwAAAAAAAAAAAAAAAGBtQAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAE0AAAAAAAAAAAAAAADAW0AAAAAAAAAAAAMAAAAAAAAABgAAAAAAAAACAAAAAAAAAAAAAHBD5jJAWLDqT9SjyT9OAAAAAAAAAAAAAAAAAF9AAAAAAAAAAAAEAAAAAAAAAAUAAAAAAAAAAAAAAAAAAAAAAAAAALiXQIjKDlOX278/CQAAAAAAAAAAAAAAAAAuQAEAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAgAAAAAAAAAAAAAAAAALEAAAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAABAAAAAAAAAAAAAAAAAPA/AAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAARQAAAAAAAAAAAAAAAEBbQAAAAAAAAAAAlSkAAAAAAAAAaI5oKymBlH2UKGguaDFoMksHSwFLAoeUaDRoNWg2aFhoPohoP0sQdWIN/////////////////3g26jsb9d0/xOQKYnIF4T8AAAAAAAAAAAAAAAAAAPA/Y4wxxhhj7D/nnHPOOee8PxEREREREbE/3t3d3d3d7T8AAAAAAAAAAAAAAAAAAPA/AAAAAAAA8D8AAAAAAAAAAAAAAAAAAPA/AAAAAAAAAACVhgAAAAAAAAB1YmgcaB11YmgKKYGUfZQoaA1oDmgPaBBoEUsKaBJLAmgTSwFoFEcAAAAAAAAAAGgVaCdoFk5oF0quSgFJaBhHAAAAAAAAAABoGU5oGkcAAAAAAAAAAGgbTmhASwxoQksBaENoKymBlH2UKGguaDFoMksChZRoNGg1aDZoWGg+iGg/SxB1YhD/////////////////////AAAAAAAAAAAAAAAAAADwP5VCAAAAAAAAAGhMaFxoSUMIAgAAAAAAAACUhpRSlGhgSwNoYWhkSwxoKymBlH2UKGguaDFoMksBhZRoNGg1aDZoSWg+iGg/SxB1YgT/////AgAAAAAAAACVNgAAAAAAAABLAYeUUpR9lChoEUsDaGtLB2hsaCspgZR9lChoLmgxaDJLB4WUaDRoNWg2aHJoPohoP0sQdWII//////////8BAAAAAAAAAAIAAAAAAAAACQAAAAAAAAAAAABwXMIGQLCC4FAh1d8/iwAAAAAAAAAAAAAAAGBtQAEAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAEYAAAAAAAAAAAAAAACAXUAAAAAAAAAAAAMAAAAAAAAABgAAAAAAAAAHAAAAAAAAAAAAAPCwuDhAfAvqxbFOwD9FAAAAAAAAAAAAAAAAQF1AAQAAAAAAAAAEAAAAAAAAAAUAAAAAAAAAAgAAAAAAAAAAAAAIz24xQLAPjfWhsao/QgAAAAAAAAAAAAAAAABcQAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAIAAAAAAAAAAAAAAAAACEAAAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAABAAAAAAAAAAAAAAAAAQFtAAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAAwAAAAAAAAAAAAAAAAAUQAAAAAAAAAAAlSkAAAAAAAAAaI5oKymBlH2UKGguaDFoMksHSwFLAoeUaDRoNWg2aFhoPohoP0sQdWIN/////////////////6osxSFjr90/q2kdb04o4T8AAAAAAAAAAAAAAAAAAPA//tzP/dzP7T8SGIERGIGxP0mSJEmSJO8/27Zt27Ztmz8AAAAAAAAAAAAAAAAAAPA/AAAAAAAA8D8AAAAAAAAAAAAAAAAAAAAAAAAAAAAA8D+VhgAAAAAAAAB1YmgcaB11YmgKKYGUfZQoaA1oDmgPaBBoEUsKaBJLAmgTSwFoFEcAAAAAAAAAAGgVaCdoFk5oF0q9i04eaBhHAAAAAAAAAABoGU5oGkcAAAAAAAAAAGgbTmhASwxoQksBaENoKymBlH2UKGguaDFoMksChZRoNGg1aDZoWGg+iGg/SxB1YhD/////////////////////AAAAAAAAAAAAAAAAAADwP5VCAAAAAAAAAGhMaFxoSUMIAgAAAAAAAACUhpRSlGhgSwNoYWhkSwxoKymBlH2UKGguaDFoMksBhZRoNGg1aDZoSWg+iGg/SxB1YgT/////AgAAAAAAAACVNgAAAAAAAABLAYeUUpR9lChoEUsEaGtLEWhsaCspgZR9lChoLmgxaDJLEYWUaDRoNWg2aHJoPohoP0sQdWII//////////8BAAAAAAAAAAoAAAAAAAAAAwAAAAAAAAAAAAAQUw0mQGKL7Az8898/oAAAAAAAAAAAAAAAAGBtQAEAAAAAAAAAAgAAAAAAAAAJAAAAAAAAAAoAAAAAAAAAAAAAoM8MIEDwoc5HgKLTP2UAAAAAAAAAAAAAAACAYkABAAAAAAAAAAMAAAAAAAAABgAAAAAAAAAEAAAAAAAAAAAAAMCuBDJAcEpRZ6WTxj9cAAAAAAAAAAAAAAAAoGBAAQAAAAAAAAAEAAAAAAAAAAUAAAAAAAAAAgAAAAAAAAAAAAAANsM0QLAPjfWhsao/UAAAAAAAAAAAAAAAAABcQAEAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAE0AAAAAAAAAAAAAAABAW0AAAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAADAAAAAAAAAAAAAAAAAAhAAAAAAAAAAAAHAAAAAAAAAAgAAAAAAAAACQAAAAAAAAAAAABAMKgDQPxHpI1s7d8/DAAAAAAAAAAAAAAAAAA1QAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAYAAAAAAAAAAAAAAAAAJkAAAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAAGAAAAAAAAAAAAAAAAACRAAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAACQAAAAAAAAAAAAAAAAAuQAAAAAAAAAAACwAAAAAAAAAQAAAAAAAAAAQAAAAAAAAAAAAAcA8sLkCQHANkw/+mPzsAAAAAAAAAAAAAAADAVUAAAAAAAAAAAAwAAAAAAAAADwAAAAAAAAAIAAAAAAAAAAAAAOCQpec/AAAAAAAAzD8MAAAAAAAAAAAAAAAAADBAAAAAAAAAAAANAAAAAAAAAA4AAAAAAAAABAAAAAAAAAAAAABAeLUrQBzHcRzHcdw/AwAAAAAAAAAAAAAAAAAIQAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAEAAAAAAAAAAAAAAAAA8D8AAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAACAAAAAAAAAAAAAAAAAABAAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAACQAAAAAAAAAAAAAAAAAqQAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAC8AAAAAAAAAAAAAAADAUUAAAAAAAAAAAJUpAAAAAAAAAGiOaCspgZR9lChoLmgxaDJLEUsBSwKHlGg0aDVoNmhYaD6IaD9LEHViDf/////////////////hU1mKQ8bePw9W0zrenOA/doMp8lk3yD8jn3WDKfLpP1yQcUHGBbk/9M3RN0ff7D/btm3btm2bP0mSJEmSJO8/AAAAAAAAAAAAAAAAAADwPwAAAAAAAPA/AAAAAAAAAACe53me53nePzEMwzAMw+A/AAAAAAAAAAAAAAAAAADwPwAAAAAAAPA/AAAAAAAAAAAAAAAAAADwPwAAAAAAAAAA2jr0m61D7z/IpHiBTIqXPwAAAAAAAOw/AAAAAAAAwD9VVVVVVVXVP1VVVVVVVeU/AAAAAAAA8D8AAAAAAAAAAAAAAAAAAAAAAAAAAAAA8D8AAAAAAADwPwAAAAAAAAAAAAAAAAAA8D8AAAAAAAAAAJWGAAAAAAAAAHViaBxoHXViaAopgZR9lChoDWgOaA9oEGgRSwpoEksCaBNLAWgURwAAAAAAAAAAaBVoJ2gWTmgXSjLSHTNoGEcAAAAAAAAAAGgZTmgaRwAAAAAAAAAAaBtOaEBLDGhCSwFoQ2grKYGUfZQoaC5oMWgySwKFlGg0aDVoNmhYaD6IaD9LEHViEP////////////////////8AAAAAAAAAAAAAAAAAAPA/lUIAAAAAAAAAaExoXGhJQwgCAAAAAAAAAJSGlFKUaGBLA2hhaGRLDGgrKYGUfZQoaC5oMWgySwGFlGg0aDVoNmhJaD6IaD9LEHViBP////8CAAAAAAAAAJU2AAAAAAAAAEsBh5RSlH2UKGgRSwNoa0sJaGxoKymBlH2UKGguaDFoMksJhZRoNGg1aDZocmg+iGg/SxB1Ygj//////////wEAAAAAAAAABAAAAAAAAAACAAAAAAAAAAAAABDVszVA5lLNU3Jx3z+TAAAAAAAAAAAAAAAAYG1AAQAAAAAAAAACAAAAAAAAAAMAAAAAAAAACwAAAAAAAAAAAADAeAkCQEBNXmzAkI4/UQAAAAAAAAAAAAAAAKBgQAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAEAAAAAAAAAAAAAAAAA8D8AAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAABQAAAAAAAAAAAAAAAAgGBAAAAAAAAAAAAFAAAAAAAAAAgAAAAAAAAAAgAAAAAAAAAAAABAmiI4QOAYS32v4ZM/QgAAAAAAAAAAAAAAAIBZQAAAAAAAAAAABgAAAAAAAAAHAAAAAAAAAAgAAAAAAAAAAAAAUIHR1T8AAAAAAADMPwUAAAAAAAAAAAAAAAAAIEAAAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAABAAAAAAAAAAAAAAAAAPA/AAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAABAAAAAAAAAAAAAAAAAAcQAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAD0AAAAAAAAAAAAAAACAV0AAAAAAAAAAAJUpAAAAAAAAAGiOaCspgZR9lChoLmgxaDJLCUsBSwKHlGg0aDVoNmhYaD6IaD9LEHViDf////////////////8J6MFqWsfbP/wLn8pSHOI/wOwBswfMfj8m/JnwZ8LvPwAAAAAAAPA/AAAAAAAAAAAAAAAAAAAAAAAAAAAAAPA/sK+vr6+v7z8UFBQUFBSEPwAAAAAAAOw/AAAAAAAAwD8AAAAAAAAAAAAAAAAAAPA/AAAAAAAA8D8AAAAAAAAAAAAAAAAAAPA/AAAAAAAAAACVhgAAAAAAAAB1YmgcaB11YmgKKYGUfZQoaA1oDmgPaBBoEUsKaBJLAmgTSwFoFEcAAAAAAAAAAGgVaCdoFk5oF0prB+lhaBhHAAAAAAAAAABoGU5oGkcAAAAAAAAAAGgbTmhASwxoQksBaENoKymBlH2UKGguaDFoMksChZRoNGg1aDZoWGg+iGg/SxB1YhD/////////////////////AAAAAAAAAAAAAAAAAADwP5VCAAAAAAAAAGhMaFxoSUMIAgAAAAAAAACUhpRSlGhgSwNoYWhkSwxoKymBlH2UKGguaDFoMksBhZRoNGg1aDZoSWg+iGg/SxB1YgT/////AgAAAAAAAACVNgAAAAAAAABLAYeUUpR9lChoEUsEaGtLDWhsaCspgZR9lChoLmgxaDJLDYWUaDRoNWg2aHJoPohoP0sQdWII//////////8BAAAAAAAAAAgAAAAAAAAAAgAAAAAAAAAAAACwGkQzQC7viz27+N8/kgAAAAAAAAAAAAAAAGBtQAEAAAAAAAAAAgAAAAAAAAADAAAAAAAAAAIAAAAAAAAAAAAAoGPyKkCg2x9kqOyQP08AAAAAAAAAAAAAAAAAXkABAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAABGAAAAAAAAAAAAAAAAAFtAAAAAAAAAAAAEAAAAAAAAAAcAAAAAAAAAAQAAAAAAAAAAAABwHapDQOQ4juM4jsM/CQAAAAAAAAAAAAAAAAAoQAAAAAAAAAAABQAAAAAAAAAGAAAAAAAAAAAAAAAAAAAAAAAAAABGm0AAAAAAAADgPwIAAAAAAAAAAAAAAAAAAEAAAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAABAAAAAAAAAAAAAAAAAPA/AAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAAQAAAAAAAAAAAAAAAADwPwAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAcAAAAAAAAAAAAAAAAAJEAAAAAAAAAAAAkAAAAAAAAADAAAAAAAAAADAAAAAAAAAAAAAGjIlxBAgF3rGb1/oT9DAAAAAAAAAAAAAAAAwFxAAAAAAAAAAAAKAAAAAAAAAAsAAAAAAAAACQAAAAAAAAAAAADgRcQCQAAAAAAAAOA/AgAAAAAAAAAAAAAAAAAQQAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAEAAAAAAAAAAAAAAAAAAEAAAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAABAAAAAAAAAAAAAAAAAABAAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAQQAAAAAAAAAAAAAAAMBbQAAAAAAAAAAAlSkAAAAAAAAAaI5oKymBlH2UKGguaDFoMksNSwFLAoeUaDRoNWg2aFhoPohoP0sQdWIN/////////////////69dfqT7C98/KNHALQJ64D8RERERERGBP7y7u7u7u+8/AAAAAAAAAAAAAAAAAADwP1VVVVVVVbU/VVVVVVVV7T8AAAAAAADgPwAAAAAAAOA/AAAAAAAA8D8AAAAAAAAAAAAAAAAAAAAAAAAAAAAA8D8AAAAAAAAAAAAAAAAAAPA/9+uSyodx7z8dgaKtBs+RPwAAAAAAAOA/AAAAAAAA4D8AAAAAAAAAAAAAAAAAAPA/AAAAAAAA8D8AAAAAAAAAAAAAAAAAAPA/AAAAAAAAAACVhgAAAAAAAAB1YmgcaB11YmgKKYGUfZQoaA1oDmgPaBBoEUsKaBJLAmgTSwFoFEcAAAAAAAAAAGgVaCdoFk5oF0o23qQDaBhHAAAAAAAAAABoGU5oGkcAAAAAAAAAAGgbTmhASwxoQksBaENoKymBlH2UKGguaDFoMksChZRoNGg1aDZoWGg+iGg/SxB1YhD/////////////////////AAAAAAAAAAAAAAAAAADwP5VCAAAAAAAAAGhMaFxoSUMIAgAAAAAAAACUhpRSlGhgSwNoYWhkSwxoKymBlH2UKGguaDFoMksBhZRoNGg1aDZoSWg+iGg/SxB1YgT/////AgAAAAAAAACVNgAAAAAAAABLAYeUUpR9lChoEUsFaGtLD2hsaCspgZR9lChoLmgxaDJLD4WUaDRoNWg2aHJoPohoP0sQdWII//////////8BAAAAAAAAAAQAAAAAAAAABQAAAAAAAAAAAAAQzbrmP2KL7Az8898/lgAAAAAAAAAAAAAAAGBtQAEAAAAAAAAAAgAAAAAAAAADAAAAAAAAAAIAAAAAAAAAAAAAsFoAM0BGAHDtsGjdP1AAAAAAAAAAAAAAAADAXkAAAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAAcAAAAAAAAAAAAAAAAAEZAAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAANAAAAAAAAAAAAAAAAMBTQAAAAAAAAAAABQAAAAAAAAAMAAAAAAAAAAQAAAAAAAAAAAAA8OAXMkBEY31orA/bP0YAAAAAAAAAAAAAAAAAXEABAAAAAAAAAAYAAAAAAAAABwAAAAAAAAAJAAAAAAAAAAAAAGDsgAhAiMoMT5HTxT84AAAAAAAAAAAAAAAAQFVAAQAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAALwAAAAAAAAAAAAAAAEBSQAAAAAAAAAAACAAAAAAAAAALAAAAAAAAAAgAAAAAAAAAAAAA0Ivr5T8cx3Ecx3HcPwkAAAAAAAAAAAAAAAAAKEABAAAAAAAAAAkAAAAAAAAACgAAAAAAAAAFAAAAAAAAAAAAALAnJ/w/ehSuR+F61D8FAAAAAAAAAAAAAAAAABRAAQAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAABAAAAAAAAAAAAAAAAAAQQAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAEAAAAAAAAAAAAAAAAA8D8AAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAAEAAAAAAAAAAAAAAAAABxAAAAAAAAAAAANAAAAAAAAAA4AAAAAAAAAAgAAAAAAAAAAAAAYJ1chQCA3m7a4QrI/DgAAAAAAAAAAAAAAAAA7QAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAEAAAAAAAAAAAAAAAAA8D8AAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAANAAAAAAAAAAAAAAAAADpAAAAAAAAAAACVKQAAAAAAAABojmgrKYGUfZQoaC5oMWgySw9LAUsCh5RoNGg1aDZoWGg+iGg/SxB1Yg3/////////////////4VNZikPG3j8PVtM63pzgP4502EiHjeQ/5RZPbvHk1j8AAAAAAAAAAAAAAAAAAPA/AAAAAAAA8D8AAAAAAAAAANu2bdu2bdM/kiRJkiRJ5j8YGBgYGBi4P/38/Pz8/Ow/AAAAAAAAAAAAAAAAAADwP1VVVVVVVeU/VVVVVVVV1T+amZmZmZnJP5qZmZmZmek/AAAAAAAAAAAAAAAAAADwPwAAAAAAAPA/AAAAAAAAAAAAAAAAAADwPwAAAAAAAAAACe0ltJfQ7j9oL6G9hPaiPwAAAAAAAAAAAAAAAAAA8D8AAAAAAADwPwAAAAAAAAAAlYYAAAAAAAAAdWJoHGgddWJoCimBlH2UKGgNaA5oD2gQaBFLCmgSSwJoE0sBaBRHAAAAAAAAAABoFWgnaBZOaBdK8wS1e2gYRwAAAAAAAAAAaBlOaBpHAAAAAAAAAABoG05oQEsMaEJLAWhDaCspgZR9lChoLmgxaDJLAoWUaDRoNWg2aFhoPohoP0sQdWIQ/////////////////////wAAAAAAAAAAAAAAAAAA8D+VQgAAAAAAAABoTGhcaElDCAIAAAAAAAAAlIaUUpRoYEsDaGFoZEsMaCspgZR9lChoLmgxaDJLAYWUaDRoNWg2aEloPohoP0sQdWIE/////wIAAAAAAAAAlTYAAAAAAAAASwGHlFKUfZQoaBFLBWhrSxVobGgrKYGUfZQoaC5oMWgySxWFlGg0aDVoNmhyaD6IaD9LEHViCP//////////AQAAAAAAAAAIAAAAAAAAAAgAAAAAAAAAAAAA4PI+5z/iBHsG2v/fP44AAAAAAAAAAAAAAABgbUABAAAAAAAAAAIAAAAAAAAABwAAAAAAAAACAAAAAAAAAAAAAADpyjRA+u/Ba5c23D9LAAAAAAAAAAAAAAAAQF9AAQAAAAAAAAADAAAAAAAAAAQAAAAAAAAACAAAAAAAAAAAAACg+TTlP2Cu9j6Hz5c/NAAAAAAAAAAAAAAAAEBVQAEAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAC0AAAAAAAAAAAAAAACAUkAAAAAAAAAAAAUAAAAAAAAABgAAAAAAAAALAAAAAAAAAAAAAKDt3ytAtEPgxjIoxT8HAAAAAAAAAAAAAAAAACZAAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAAQAAAAAAAAAAAAAAAADwPwAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAYAAAAAAAAAAAAAAAAAJEAAAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAAXAAAAAAAAAAAAAAAAAERAAAAAAAAAAAAJAAAAAAAAABAAAAAAAAAAAwAAAAAAAAAAAADgSNElQOJ6FK5H4do/QwAAAAAAAAAAAAAAAIBbQAAAAAAAAAAACgAAAAAAAAAPAAAAAAAAAAUAAAAAAAAAAAAAwHWI5j8eC8cV4ZrXPxoAAAAAAAAAAAAAAACAREAAAAAAAAAAAAsAAAAAAAAADgAAAAAAAAAKAAAAAAAAAAAAABBvNxVAtEPgxjIoxT8HAAAAAAAAAAAAAAAAACZAAAAAAAAAAAAMAAAAAAAAAA0AAAAAAAAAAgAAAAAAAAAAAACQEmgtQAAAAAAAANg/AwAAAAAAAAAAAAAAAAAQQAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAEAAAAAAAAAAAAAAAAA8D8AAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAACAAAAAAAAAAAAAAAAAAhAAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAABAAAAAAAAAAAAAAAAAAcQAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAABMAAAAAAAAAAAAAAAAAPkAAAAAAAAAAABEAAAAAAAAAFAAAAAAAAAADAAAAAAAAAAAAABDcwChAoJAuTiLSrD8pAAAAAAAAAAAAAAAAQFFAAAAAAAAAAAASAAAAAAAAABMAAAAAAAAABQAAAAAAAAAAAADwiiTuP4jG+tBYH9o/BQAAAAAAAAAAAAAAAAAcQAEAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAQAAAAAAAAAAAAAAAAAFEAAAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAABAAAAAAAAAAAAAAAAAABAAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAJAAAAAAAAAAAAAAAAABPQAAAAAAAAAAAlSkAAAAAAAAAaI5oKymBlH2UKGguaDFoMksVSwFLAoeUaDRoNWg2aFhoPohoP0sQdWIN/////////////////3NCiQZuEeA/GXvt8iPd3z/LoUW28/3UPxsv3SQGgeU/GBgYGBgYiD+gn5+fn5/vPwAAAAAAAAAAAAAAAAAA8D9GF1100UW3PxdddNFFF+0/AAAAAAAA8D8AAAAAAAAAAAAAAAAAAAAAAAAAAAAA8D8AAAAAAADwPwAAAAAAAAAAZmZmZmZm5j8zMzMzMzPTPzgfg/MxOM8/Mjgfg/Mx6D8XXXTRRRftP0YXXXTRRbc/AAAAAAAA6D8AAAAAAADQPwAAAAAAAAAAAAAAAAAA8D8AAAAAAADwPwAAAAAAAAAAAAAAAAAA8D8AAAAAAAAAAAAAAAAAAAAAAAAAAAAA8D/xM0r8jBLvP9uBuXZgrp0/t23btm3b5j+SJEmSJEnSPwAAAAAAAPA/AAAAAAAAAAAAAAAAAAAAAAAAAAAAAPA/AAAAAAAA8D8AAAAAAAAAAJWGAAAAAAAAAHViaBxoHXViaAopgZR9lChoDWgOaA9oEGgRSwpoEksCaBNLAWgURwAAAAAAAAAAaBVoJ2gWTmgXSj97qBdoGEcAAAAAAAAAAGgZTmgaRwAAAAAAAAAAaBtOaEBLDGhCSwFoQ2grKYGUfZQoaC5oMWgySwKFlGg0aDVoNmhYaD6IaD9LEHViEP////////////////////8AAAAAAAAAAAAAAAAAAPA/lUIAAAAAAAAAaExoXGhJQwgCAAAAAAAAAJSGlFKUaGBLA2hhaGRLDGgrKYGUfZQoaC5oMWgySwGFlGg0aDVoNmhJaD6IaD9LEHViBP////8CAAAAAAAAAJU2AAAAAAAAAEsBh5RSlH2UKGgRSwNoa0sHaGxoKymBlH2UKGguaDFoMksHhZRoNGg1aDZocmg+iGg/SxB1Ygj//////////wEAAAAAAAAABgAAAAAAAAACAAAAAAAAAAAAAGCVCzRAJOJ5I3PK3z+WAAAAAAAAAAAAAAAAYG1AAQAAAAAAAAACAAAAAAAAAAMAAAAAAAAAAAAAAAAAAAAAAAAAAL6ZQAAAAAAAwI8/UwAAAAAAAAAAAAAAAABgQAEAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAFAAAAAAAAAAAAAAAABAX0AAAAAAAAAAAAQAAAAAAAAABQAAAAAAAAABAAAAAAAAAAAAAOBWU0FAHMdxHMdx3D8DAAAAAAAAAAAAAAAAAAhAAQAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAAgAAAAAAAAAAAAAAAAAAQAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAEAAAAAAAAAAAAAAAAA8D8AAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAABDAAAAAAAAAAAAAAAAwFpAAAAAAAAAAACVKQAAAAAAAABojmgrKYGUfZQoaC5oMWgySwdLAUsCh5RoNGg1aDZoWGg+iGg/SxB1Yg3/////////////////3CKgB6tp3T+S7i98KkvhPwAAAAAAAIA/AAAAAADA7z8AAAAAAAAAAAAAAAAAAPA/VVVVVVVV1T9VVVVVVVXlPwAAAAAAAAAAAAAAAAAA8D8AAAAAAADwPwAAAAAAAAAAAAAAAAAA8D8AAAAAAAAAAJWGAAAAAAAAAHViaBxoHXViaAopgZR9lChoDWgOaA9oEGgRSwpoEksCaBNLAWgURwAAAAAAAAAAaBVoJ2gWTmgXSvjFfXdoGEcAAAAAAAAAAGgZTmgaRwAAAAAAAAAAaBtOaEBLDGhCSwFoQ2grKYGUfZQoaC5oMWgySwKFlGg0aDVoNmhYaD6IaD9LEHViEP////////////////////8AAAAAAAAAAAAAAAAAAPA/lUIAAAAAAAAAaExoXGhJQwgCAAAAAAAAAJSGlFKUaGBLA2hhaGRLDGgrKYGUfZQoaC5oMWgySwGFlGg0aDVoNmhJaD6IaD9LEHViBP////8CAAAAAAAAAJU2AAAAAAAAAEsBh5RSlH2UKGgRSwVoa0sPaGxoKymBlH2UKGguaDFoMksPhZRoNGg1aDZocmg+iGg/SxB1Ygj//////////wEAAAAAAAAAAgAAAAAAAAAJAAAAAAAAAAAAACDGvwZALu+LPbv43z+eAAAAAAAAAAAAAAAAYG1AAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAASwAAAAAAAAAAAAAAAEBcQAAAAAAAAAAAAwAAAAAAAAAGAAAAAAAAAAMAAAAAAAAAAAAAAOvrE0DQwUdFSV+/P1MAAAAAAAAAAAAAAACAXkAAAAAAAAAAAAQAAAAAAAAABQAAAAAAAAAIAAAAAAAAAAAAAIgIZ+E/ehSuR+F61D8FAAAAAAAAAAAAAAAAABRAAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAAQAAAAAAAAAAAAAAAADwPwAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAQAAAAAAAAAAAAAAAAAEEAAAAAAAAAAAAcAAAAAAAAADgAAAAAAAAADAAAAAAAAAAAAALCrpCVAyJG16+TnsD9OAAAAAAAAAAAAAAAAQF1AAAAAAAAAAAAIAAAAAAAAAAsAAAAAAAAACwAAAAAAAAAAAACAur5FQNiHxvrQWM8/EQAAAAAAAAAAAAAAAAA8QAAAAAAAAAAACQAAAAAAAAAKAAAAAAAAAAgAAAAAAAAAAAAA0N885T+4HoXrUbjePwQAAAAAAAAAAAAAAAAAFEAAAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAACAAAAAAAAAAAAAAAAAAhAAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAAgAAAAAAAAAAAAAAAAAAQAAAAAAAAAAADAAAAAAAAAANAAAAAAAAAAgAAAAAAAAAAAAAUFYX9z8I0m5rAku1Pw0AAAAAAAAAAAAAAAAAN0ABAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAAMAAAAAAAAAAAAAAAAADZAAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAAQAAAAAAAAAAAAAAAADwPwAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAD0AAAAAAAAAAAAAAABAVkAAAAAAAAAAAJUpAAAAAAAAAGiOaCspgZR9lChoLmgxaDJLD0sBSwKHlGg0aDVoNmhYaD6IaD9LEHViDf////////////////+vXX6k+wvfPyjRwC0CeuA/AAAAAAAAAAAAAAAAAADwP7lkCNbR5u0/O9q8T3HJsD+amZmZmZnJP5qZmZmZmek/AAAAAAAA8D8AAAAAAAAAAAAAAAAAAAAAAAAAAAAA8D9/7ud+7ufuPxIYgREYgaE/27Zt27Zt6z+SJEmSJEnCP5qZmZmZmdk/MzMzMzMz4z8AAAAAAAAAAAAAAAAAAPA/AAAAAAAA8D8AAAAAAAAAAOpNb3rTm+4/ZCELWchCpj8AAAAAAADwPwAAAAAAAAAAAAAAAAAAAAAAAAAAAADwPwAAAAAAAPA/AAAAAAAAAACVhgAAAAAAAAB1YmgcaB11YmgKKYGUfZQoaA1oDmgPaBBoEUsKaBJLAmgTSwFoFEcAAAAAAAAAAGgVaCdoFk5oF0qCLOQLaBhHAAAAAAAAAABoGU5oGkcAAAAAAAAAAGgbTmhASwxoQksBaENoKymBlH2UKGguaDFoMksChZRoNGg1aDZoWGg+iGg/SxB1YhD/////////////////////AAAAAAAAAAAAAAAAAADwP5VCAAAAAAAAAGhMaFxoSUMIAgAAAAAAAACUhpRSlGhgSwNoYWhkSwxoKymBlH2UKGguaDFoMksBhZRoNGg1aDZoSWg+iGg/SxB1YgT/////AgAAAAAAAACVNgAAAAAAAABLAYeUUpR9lChoEUsFaGtLEWhsaCspgZR9lChoLmgxaDJLEYWUaDRoNWg2aHJoPohoP0sQdWII//////////8BAAAAAAAAAAYAAAAAAAAACQAAAAAAAAAAAAAw02kHQLTDT5F1Xt8/lwAAAAAAAAAAAAAAAGBtQAEAAAAAAAAAAgAAAAAAAAADAAAAAAAAAAsAAAAAAAAAAAAAwHgJAkBYFnNquF2wP1AAAAAAAAAAAAAAAABAXkAAAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAABAAAAAAAAAAAAAAAAAABAAAAAAAAAAAAEAAAAAAAAAAUAAAAAAAAAAgAAAAAAAAAAAABQ+iY7QCCghhm866A/TwAAAAAAAAAAAAAAAMBdQAEAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAE0AAAAAAAAAAAAAAABAXUAAAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAACAAAAAAAAAAAAAAAAAABAAAAAAAAAAAAHAAAAAAAAAA4AAAAAAAAACAAAAAAAAAAAAACQdwvlP1YRZCrGPdA/RwAAAAAAAAAAAAAAAIBcQAAAAAAAAAAACAAAAAAAAAANAAAAAAAAAAoAAAAAAAAAAAAAIAzpF0C28i5rp+PfPxYAAAAAAAAAAAAAAAAAQUABAAAAAAAAAAkAAAAAAAAADAAAAAAAAAAHAAAAAAAAAAAAAFiGIDFAkst/SL993T8PAAAAAAAAAAAAAAAAADlAAQAAAAAAAAAKAAAAAAAAAAsAAAAAAAAABAAAAAAAAAAAAADASrEvQLgWCWoqRNs/CQAAAAAAAAAAAAAAAAAqQAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAIAAAAAAAAAAAAAAAAAEEAAAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAAHAAAAAAAAAAAAAAAAACJAAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAABgAAAAAAAAAAAAAAAAAoQAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAcAAAAAAAAAAAAAAAAAIkAAAAAAAAAAAA8AAAAAAAAAEAAAAAAAAAACAAAAAAAAAAAAAEDj7ytAQOF6FK5HmT8xAAAAAAAAAAAAAAAAAFRAAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAAQAAAAAAAAAAAAAAAADwPwAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAADAAAAAAAAAAAAAAAADAU0AAAAAAAAAAAJUpAAAAAAAAAGiOaCspgZR9lChoLmgxaDJLEUsBSwKHlGg0aDVoNmhYaD6IaD9LEHViDf////////////////873pxQooHbP+OQsdcuP+I/kJzma/XsoD83lkGpMPHuPwAAAAAAAPA/AAAAAAAAAAARyDURyDWRP79Rdr9Rdu8/AAAAAAAAAAAAAAAAAADwPwAAAAAAAPA/AAAAAAAAAACms5jOYjrrP2cxncV0FsM/8fDw8PDw4D8eHh4eHh7ePwrXo3A9Ctc/exSuR+F65D92Yid2YifmPxQ7sRM7sdM/AAAAAAAAAAAAAAAAAADwPwAAAAAAAPA/AAAAAAAAAAAAAAAAAAAAAAAAAAAAAPA/AAAAAAAA8D8AAAAAAAAAAJqZmZmZme8/mpmZmZmZiT8AAAAAAAAAAAAAAAAAAPA/AAAAAAAA8D8AAAAAAAAAAJWGAAAAAAAAAHViaBxoHXViaAopgZR9lChoDWgOaA9oEGgRSwpoEksCaBNLAWgURwAAAAAAAAAAaBVoJ2gWTmgXSuQNJVxoGEcAAAAAAAAAAGgZTmgaRwAAAAAAAAAAaBtOaEBLDGhCSwFoQ2grKYGUfZQoaC5oMWgySwKFlGg0aDVoNmhYaD6IaD9LEHViEP////////////////////8AAAAAAAAAAAAAAAAAAPA/lUIAAAAAAAAAaExoXGhJQwgCAAAAAAAAAJSGlFKUaGBLA2hhaGRLDGgrKYGUfZQoaC5oMWgySwGFlGg0aDVoNmhJaD6IaD9LEHViBP////8CAAAAAAAAAJU2AAAAAAAAAEsBh5RSlH2UKGgRSwVoa0sbaGxoKymBlH2UKGguaDFoMksbhZRoNGg1aDZocmg+iGg/SxB1Ygj//////////wEAAAAAAAAAEgAAAAAAAAAKAAAAAAAAAAAAAHC0thNA8Dg2R+7m3z+TAAAAAAAAAAAAAAAAYG1AAQAAAAAAAAACAAAAAAAAAAsAAAAAAAAAAwAAAAAAAAAAAABADyUoQLzdUJ0H7tU/UAAAAAAAAAAAAAAAAMBeQAEAAAAAAAAAAwAAAAAAAAAGAAAAAAAAAAkAAAAAAAAAAAAAAIo+CUAs6dHVE2rEP0IAAAAAAAAAAAAAAADAWUABAAAAAAAAAAQAAAAAAAAABQAAAAAAAAAEAAAAAAAAAAAAAFC8Gz9AoIOgyUSMpT88AAAAAAAAAAAAAAAAQFdAAQAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAOwAAAAAAAAAAAAAAAMBWQAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAEAAAAAAAAAAAAAAAAAAEAAAAAAAAAAAAcAAAAAAAAACAAAAAAAAAADAAAAAAAAAAAAADBXRxFA4noUrkfh2j8GAAAAAAAAAAAAAAAAACRAAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAAQAAAAAAAAAAAAAAAAAAQAAAAAAAAAAACQAAAAAAAAAKAAAAAAAAAAQAAAAAAAAAAAAAyIFzMEAAAAAAAADMPwUAAAAAAAAAAAAAAAAAIEAAAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAABAAAAAAAAAAAAAAAAAPA/AAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAABAAAAAAAAAAAAAAAAAAcQAAAAAAAAAAADAAAAAAAAAANAAAAAAAAAAEAAAAAAAAAAAAAMKLGRkAM16NwPQrHPw4AAAAAAAAAAAAAAAAANEAAAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAABAAAAAAAAAAAAAAAAAPA/AAAAAAAAAAAOAAAAAAAAABEAAAAAAAAAAQAAAAAAAAAAAABAnZNIQIh99ytyh7k/DQAAAAAAAAAAAAAAAAAzQAAAAAAAAAAADwAAAAAAAAAQAAAAAAAAAAAAAAAAAAAAAAAAAACIk0Acx3Ecx3HcPwIAAAAAAAAAAAAAAAAACEAAAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAABAAAAAAAAAAAAAAAAAPA/AAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAAQAAAAAAAAAAAAAAAAAAQAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAsAAAAAAAAAAAAAAAAAMEAAAAAAAAAAABMAAAAAAAAAFgAAAAAAAAACAAAAAAAAAAAAAOAD+jNAAAAAAAAA2D9DAAAAAAAAAAAAAAAAAFxAAAAAAAAAAAAUAAAAAAAAABUAAAAAAAAAAQAAAAAAAAAAAADQs95CQGisD431obE/EAAAAAAAAAAAAAAAAAA8QAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAEAAAAAAAAAAAAAAAAA8D8AAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAAPAAAAAAAAAAAAAAAAADtAAAAAAAAAAAAXAAAAAAAAABoAAAAAAAAABwAAAAAAAAAAAADwwLkLQACm8k44F5g/MwAAAAAAAAAAAAAAAABVQAAAAAAAAAAAGAAAAAAAAAAZAAAAAAAAAAcAAAAAAAAAAAAAIEFxCkCAWKQMPN26PwwAAAAAAAAAAAAAAAAAMkABAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAALAAAAAAAAAAAAAAAAADFAAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAAQAAAAAAAAAAAAAAAADwPwAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAACcAAAAAAAAAAAAAAACAUEAAAAAAAAAAAJUpAAAAAAAAAGiOaCspgZR9lChoLmgxaDJLG0sBSwKHlGg0aDVoNmhYaD6IaD9LEHViDf////////////////9GQA9W0zreP91f+FSW4uA/GZyPwfkYzD/6GJyPwfnoPyM+gVRyXrY/PNhvtTE07T8GFlhggQWWP1A//fTTT+8/AAAAAAAAAAAAAAAAAADwPwAAAAAAAPA/AAAAAAAAAABmZmZmZmbmPzMzMzMzM9M/AAAAAAAAAAAAAAAAAADwPwAAAAAAAOw/AAAAAAAAwD8AAAAAAAAAAAAAAAAAAPA/AAAAAAAA8D8AAAAAAAAAAM3MzMzMzOw/mpmZmZmZuT8AAAAAAAAAAAAAAAAAAPA/DeU1lNdQ7j8or6G8hvKqP1VVVVVVVeU/VVVVVVVV1T8AAAAAAAAAAAAAAAAAAPA/AAAAAAAA8D8AAAAAAAAAAAAAAAAAAPA/AAAAAAAAAAAAAAAAAADoPwAAAAAAANA/kiRJkiRJoj+3bdu2bdvuPwAAAAAAAPA/AAAAAAAAAAAAAAAAAAAAAAAAAAAAAPA/6Hme53me7z8YhmEYhmGIP47jOI7jOO4/HMdxHMdxrD8AAAAAAADwPwAAAAAAAAAAAAAAAAAAAAAAAAAAAADwPwAAAAAAAPA/AAAAAAAAAACVhgAAAAAAAAB1YmgcaB11YmgKKYGUfZQoaA1oDmgPaBBoEUsKaBJLAmgTSwFoFEcAAAAAAAAAAGgVaCdoFk5oF0oyD4gbaBhHAAAAAAAAAABoGU5oGkcAAAAAAAAAAGgbTmhASwxoQksBaENoKymBlH2UKGguaDFoMksChZRoNGg1aDZoWGg+iGg/SxB1YhD/////////////////////AAAAAAAAAAAAAAAAAADwP5VCAAAAAAAAAGhMaFxoSUMIAgAAAAAAAACUhpRSlGhgSwNoYWhkSwxoKymBlH2UKGguaDFoMksBhZRoNGg1aDZoSWg+iGg/SxB1YgT/////AgAAAAAAAACVNgAAAAAAAABLAYeUUpR9lChoEUsGaGtLH2hsaCspgZR9lChoLmgxaDJLH4WUaDRoNWg2aHJoPohoP0sQdWII//////////8BAAAAAAAAABYAAAAAAAAACgAAAAAAAAAAAADwFLgUQLCC4FAh1d8/kwAAAAAAAAAAAAAAAGBtQAEAAAAAAAAAAgAAAAAAAAANAAAAAAAAAAgAAAAAAAAAAAAAINnJ7z/O5xErN67YP1UAAAAAAAAAAAAAAABAYUABAAAAAAAAAAMAAAAAAAAABAAAAAAAAAAHAAAAAAAAAAAAACAfdPk/2IfG+tBYzz88AAAAAAAAAAAAAAAAgFhAAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAAQAAAAAAAAAAAAAAAAAIQAAAAAAAAAAABQAAAAAAAAAKAAAAAAAAAAkAAAAAAAAAAAAAAIo+CUDoV6V7uTXKPzsAAAAAAAAAAAAAAADAV0ABAAAAAAAAAAYAAAAAAAAACQAAAAAAAAAIAAAAAAAAAAAAAGAMadk/AJgpFsj4mD8yAAAAAAAAAAAAAAAAQFRAAAAAAAAAAAAHAAAAAAAAAAgAAAAAAAAAAQAAAAAAAAAAAAAAlYZLQHIcx3Ecx9E/AwAAAAAAAAAAAAAAAAAYQAEAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAIAAAAAAAAAAAAAAAAAFEAAAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAABAAAAAAAAAAAAAAAAAPA/AAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAALwAAAAAAAAAAAAAAAMBSQAAAAAAAAAAACwAAAAAAAAAMAAAAAAAAAAQAAAAAAAAAAAAAmMkDMECIxvrQWB/aPwkAAAAAAAAAAAAAAAAALEAAAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAACAAAAAAAAAAAAAAAAABBAAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAABwAAAAAAAAAAAAAAAAAkQAAAAAAAAAAADgAAAAAAAAARAAAAAAAAAAQAAAAAAAAAAAAAwEjALECuR+F6FK7fPxkAAAAAAAAAAAAAAAAAREAAAAAAAAAAAA8AAAAAAAAAEAAAAAAAAAALAAAAAAAAAAAAACZMPlRAiEkN0ZRYvD8MAAAAAAAAAAAAAAAAADFAAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAAQAAAAAAAAAAAAAAAADwPwAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAsAAAAAAAAAAAAAAAAAMEAAAAAAAAAAABIAAAAAAAAAFQAAAAAAAAAIAAAAAAAAAAAAABBrE/Q/qILSfTxTxD8NAAAAAAAAAAAAAAAAADdAAQAAAAAAAAATAAAAAAAAABQAAAAAAAAABwAAAAAAAAAAAABwim4nQCJwYxmUCtM/BwAAAAAAAAAAAAAAAAAmQAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAIAAAAAAAAAAAAAAAAAAEAAAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAAFAAAAAAAAAAAAAAAAACJAAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAABgAAAAAAAAAAAAAAAAAoQAAAAAAAAAAAFwAAAAAAAAAeAAAAAAAAAAUAAAAAAAAAAAAAICMY9z96T1c3jtXXPz4AAAAAAAAAAAAAAABAWEABAAAAAAAAABgAAAAAAAAAGQAAAAAAAAACAAAAAAAAAAAAAHACPSpA8q3ZHHtI0T82AAAAAAAAAAAAAAAAwFVAAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAACQAAAAAAAAAAAAAAAAAqQAAAAAAAAAAAGgAAAAAAAAAdAAAAAAAAAAMAAAAAAAAAAAAAaMiXEEBg14DnOk2bPy0AAAAAAAAAAAAAAACAUkAAAAAAAAAAABsAAAAAAAAAHAAAAAAAAAAAAAAAAAAAAAAAAAAAYpJAHMdxHMdx3D8CAAAAAAAAAAAAAAAAAAhAAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAAQAAAAAAAAAAAAAAAAAAQAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAEAAAAAAAAAAAAAAAAA8D8AAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAArAAAAAAAAAAAAAAAAwFFAAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAACAAAAAAAAAAAAAAAAAAkQAAAAAAAAAAAlSkAAAAAAAAAaI5oKymBlH2UKGguaDFoMksfSwFLAoeUaDRoNWg2aFhoPohoP0sQdWIN/////////////////6osxSFjr90/q2kdb04o4T8LWchCFrLQP3rTm970puc/kiRJkiRJwj/btm3btm3rPwAAAAAAAPA/AAAAAAAAAABG2rECYaS9P7fEqd9zS+w/4OnW/LBIiT9YpAw83ZrvP1VVVVVVVcU/q6qqqqqq6j8AAAAAAAAAAAAAAAAAAPA/AAAAAAAA8D8AAAAAAAAAAAAAAAAAAAAAAAAAAAAA8D+3bdu2bdvmP5IkSZIkSdI/AAAAAAAAAAAAAAAAAADwPwAAAAAAAPA/AAAAAAAAAACamZmZmZnhP83MzMzMzNw/Hh4eHh4erj8eHh4eHh7uPwAAAAAAAPA/AAAAAAAAAAAAAAAAAAAAAAAAAAAAAPA/05ve9KY37T9kIQtZyEK2Py+66KKLLuo/RhdddNFFxz8AAAAAAAAAAAAAAAAAAPA/AAAAAAAA8D8AAAAAAAAAAAAAAAAAAPA/AAAAAAAAAAD44uoHHRXoPyB0VOCLq88/9JutQ7/Z6j8vkEnxApnEPwAAAAAAAAAAAAAAAAAA8D8V+awbTJHvP9C6wRT5rIs/VVVVVVVV5T9VVVVVVVXVPwAAAAAAAPA/AAAAAAAAAAAAAAAAAAAAAAAAAAAAAPA/AAAAAAAA8D8AAAAAAAAAAAAAAAAAAAAAAAAAAAAA8D+VhgAAAAAAAAB1YmgcaB11YmgKKYGUfZQoaA1oDmgPaBBoEUsKaBJLAmgTSwFoFEcAAAAAAAAAAGgVaCdoFk5oF0qGoiguaBhHAAAAAAAAAABoGU5oGkcAAAAAAAAAAGgbTmhASwxoQksBaENoKymBlH2UKGguaDFoMksChZRoNGg1aDZoWGg+iGg/SxB1YhD/////////////////////AAAAAAAAAAAAAAAAAADwP5VCAAAAAAAAAGhMaFxoSUMIAgAAAAAAAACUhpRSlGhgSwNoYWhkSwxoKymBlH2UKGguaDFoMksBhZRoNGg1aDZoSWg+iGg/SxB1YgT/////AgAAAAAAAACVNgAAAAAAAABLAYeUUpR9lChoEUsDaGtLC2hsaCspgZR9lChoLmgxaDJLC4WUaDRoNWg2aHJoPohoP0sQdWII//////////8BAAAAAAAAAAYAAAAAAAAACQAAAAAAAAAAAABQ35kGQGoNy42kBt8/lgAAAAAAAAAAAAAAAGBtQAEAAAAAAAAAAgAAAAAAAAADAAAAAAAAAAAAAAAAAAAAAAAAAABklEAgpi63P8igP1AAAAAAAAAAAAAAAAAAXkABAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAABAAAAAAAAAAAAAAAAAgFdAAAAAAAAAAAAEAAAAAAAAAAUAAAAAAAAAAQAAAAAAAAAAAACAHmpGQCQPBpxxLcI/EAAAAAAAAAAAAAAAAAA6QAEAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAA8AAAAAAAAAAAAAAAAAOEAAAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAABAAAAAAAAAAAAAAAAAABAAAAAAAAAAAAHAAAAAAAAAAoAAAAAAAAAAgAAAAAAAAAAAABwQ+YyQO7jmaKwY9I/RgAAAAAAAAAAAAAAAMBcQAAAAAAAAAAACAAAAAAAAAAJAAAAAAAAAAEAAAAAAAAAAAAAcGcQREDQBabyTji3PwsAAAAAAAAAAAAAAAAANUAAAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAABAAAAAAAAAAAAAAAAAPA/AAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAACgAAAAAAAAAAAAAAAAA0QAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAADsAAAAAAAAAAAAAAACAV0AAAAAAAAAAAJUpAAAAAAAAAGiOaCspgZR9lChoLmgxaDJLC0sBSwKHlGg0aDVoNmhYaD6IaD9LEHViDf////////////////8DtwjowWraP36k+wufyuI/ERERERERkT93d3d3d3fvPwAAAAAAAAAAAAAAAAAA8D8UO7ETO7GzP57YiZ3Yie0/AAAAAAAAAAAAAAAAAADwPwAAAAAAAPA/AAAAAAAAAACnN73pTW/qP2QhC1nIQsY/GIZhGIZhqD+e53me53nuPwAAAAAAAPA/AAAAAAAAAAAAAAAAAAAAAAAAAAAAAPA/AAAAAAAA8D8AAAAAAAAAAJWGAAAAAAAAAHViaBxoHXViaAopgZR9lChoDWgOaA9oEGgRSwpoEksCaBNLAWgURwAAAAAAAAAAaBVoJ2gWTmgXShR4pytoGEcAAAAAAAAAAGgZTmgaRwAAAAAAAAAAaBtOaEBLDGhCSwFoQ2grKYGUfZQoaC5oMWgySwKFlGg0aDVoNmhYaD6IaD9LEHViEP////////////////////8AAAAAAAAAAAAAAAAAAPA/lUIAAAAAAAAAaExoXGhJQwgCAAAAAAAAAJSGlFKUaGBLA2hhaGRLDGgrKYGUfZQoaC5oMWgySwGFlGg0aDVoNmhJaD6IaD9LEHViBP////8CAAAAAAAAAJU2AAAAAAAAAEsBh5RSlH2UKGgRSwNoa0sJaGxoKymBlH2UKGguaDFoMksJhZRoNGg1aDZocmg+iGg/SxB1Ygj//////////wEAAAAAAAAABAAAAAAAAAAJAAAAAAAAAAAAAFDfmQZA4gR7Btr/3z+WAAAAAAAAAAAAAAAAYG1AAAAAAAAAAAACAAAAAAAAAAMAAAAAAAAACgAAAAAAAAAAAACAVuPGP5AIoqC5caI/SgAAAAAAAAAAAAAAAEBbQAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAEAAAAAAAAAAAAAAAAAAEAAAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAABJAAAAAAAAAAAAAAAAwFpAAAAAAAAAAAAFAAAAAAAAAAgAAAAAAAAAAgAAAAAAAAAAAABwQ+YyQOgSW3x4tMI/TAAAAAAAAAAAAAAAAIBfQAAAAAAAAAAABgAAAAAAAAAHAAAAAAAAAAkAAAAAAAAAAAAAII2ECUC0Q+DGMijFPwgAAAAAAAAAAAAAAAAAJkABAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAAHAAAAAAAAAAAAAAAAACRAAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAAQAAAAAAAAAAAAAAAADwPwAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAEQAAAAAAAAAAAAAAADAXEAAAAAAAAAAAJUpAAAAAAAAAGiOaCspgZR9lChoLmgxaDJLCUsBSwKHlGg0aDVoNmhYaD6IaD9LEHViDf////////////////9zQokGbhHgPxl77fIj3d8/oCyBTfvJkj+b9pMlsGnvPwAAAAAAAPA/AAAAAAAAAAAAAAAAAAAAAAAAAAAAAPA/Xdd1Xdd17T8URVEURVG0P0YXXXTRRbc/F1100UUX7T8AAAAAAAAAAAAAAAAAAPA/AAAAAAAA8D8AAAAAAAAAAAAAAAAAAPA/AAAAAAAAAACVhgAAAAAAAAB1YmgcaB11YmgKKYGUfZQoaA1oDmgPaBBoEUsKaBJLAmgTSwFoFEcAAAAAAAAAAGgVaCdoFk5oF0pI61NzaBhHAAAAAAAAAABoGU5oGkcAAAAAAAAAAGgbTmhASwxoQksBaENoKymBlH2UKGguaDFoMksChZRoNGg1aDZoWGg+iGg/SxB1YhD/////////////////////AAAAAAAAAAAAAAAAAADwP5VCAAAAAAAAAGhMaFxoSUMIAgAAAAAAAACUhpRSlGhgSwNoYWhkSwxoKymBlH2UKGguaDFoMksBhZRoNGg1aDZoSWg+iGg/SxB1YgT/////AgAAAAAAAACVNgAAAAAAAABLAYeUUpR9lChoEUsDaGtLCWhsaCspgZR9lChoLmgxaDJLCYWUaDRoNWg2aHJoPohoP0sQdWII//////////8BAAAAAAAAAAQAAAAAAAAAAgAAAAAAAAAAAAAQ1bM1QEpKH7Kf3t8/nwAAAAAAAAAAAAAAAGBtQAEAAAAAAAAAAgAAAAAAAAADAAAAAAAAAAQAAAAAAAAAAAAA4NAQPUAgPrDjv0CQP1oAAAAAAAAAAAAAAABAX0ABAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAABZAAAAAAAAAAAAAAAAAF9AAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAAQAAAAAAAAAAAAAAAADwPwAAAAAAAAAABQAAAAAAAAAIAAAAAAAAAAgAAAAAAAAAAAAA0GCN1T/ghhfK7HKSP0UAAAAAAAAAAAAAAACAW0AAAAAAAAAAAAYAAAAAAAAABwAAAAAAAAAEAAAAAAAAAAAAAKBZLjRAHMdxHMdx3D8CAAAAAAAAAAAAAAAAAAhAAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAAQAAAAAAAAAAAAAAAAAAQAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAEAAAAAAAAAAAAAAAAA8D8AAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAABDAAAAAAAAAAAAAAAAwFpAAAAAAAAAAACVKQAAAAAAAABojmgrKYGUfZQoaC5oMWgySwlLAUsCh5RoNGg1aDZoWGg+iGg/SxB1Yg3/////////////////eDbqOxv13T/E5ApicgXhP/yp8dJNYoA/WDm0yHa+7z8AAAAAAAAAAAAAAAAAAPA/AAAAAAAA8D8AAAAAAAAAALZvWPuGte8/nhLkKUGegj9VVVVVVVXlP1VVVVVVVdU/AAAAAAAA8D8AAAAAAAAAAAAAAAAAAAAAAAAAAAAA8D8AAAAAAADwPwAAAAAAAAAAlYYAAAAAAAAAdWJoHGgddWJoCimBlH2UKGgNaA5oD2gQaBFLCmgSSwJoE0sBaBRHAAAAAAAAAABoFWgnaBZOaBdKpjinEGgYRwAAAAAAAAAAaBlOaBpHAAAAAAAAAABoG05oQEsMaEJLAWhDaCspgZR9lChoLmgxaDJLAoWUaDRoNWg2aFhoPohoP0sQdWIQ/////////////////////wAAAAAAAAAAAAAAAAAA8D+VQgAAAAAAAABoTGhcaElDCAIAAAAAAAAAlIaUUpRoYEsDaGFoZEsMaCspgZR9lChoLmgxaDJLAYWUaDRoNWg2aEloPohoP0sQdWIE/////wIAAAAAAAAAlTYAAAAAAAAASwGHlFKUfZQoaBFLA2hrSwlobGgrKYGUfZQoaC5oMWgySwmFlGg0aDVoNmhyaD6IaD9LEHViCP//////////AQAAAAAAAAAEAAAAAAAAAAIAAAAAAAAAAAAAsF1yNkCwguBQIdXfP5kAAAAAAAAAAAAAAABgbUABAAAAAAAAAAIAAAAAAAAAAwAAAAAAAAALAAAAAAAAAAAAAMB4CQJAwPWd7/0fkD9YAAAAAAAAAAAAAAAAgF9AAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAAQAAAAAAAAAAAAAAAADwPwAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAFcAAAAAAAAAAAAAAABAX0AAAAAAAAAAAAUAAAAAAAAABgAAAAAAAAAAAAAAAAAAAAAAAAAAfpJAoJoRd9qdkj9BAAAAAAAAAAAAAAAAQFtAAQAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAALAAAAAAAAAAAAAAAAMBSQAAAAAAAAAAABwAAAAAAAAAIAAAAAAAAAAEAAAAAAAAAAAAAoPs9SUDQs5V3WTutPxUAAAAAAAAAAAAAAAAAQUABAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAAUAAAAAAAAAAAAAAAAgEBAAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAAQAAAAAAAAAAAAAAAADwPwAAAAAAAAAAlSkAAAAAAAAAaI5oKymBlH2UKGguaDFoMksJSwFLAoeUaDRoNWg2aFhoPohoP0sQdWIN/////////////////6osxSFjr90/q2kdb04o4T8QBEEQBEGAP/D7vu/7vu8/AAAAAAAA8D8AAAAAAAAAAAAAAAAAAAAAAAAAAAAA8D9O+8kS2LTvP6AsgU37yYI/AAAAAAAA8D8AAAAAAAAAAA8PDw8PD+8/Hh4eHh4enj8AAAAAAADwPwAAAAAAAAAAAAAAAAAAAAAAAAAAAADwP5WGAAAAAAAAAHViaBxoHXViaAopgZR9lChoDWgOaA9oEGgRSwpoEksCaBNLAWgURwAAAAAAAAAAaBVoJ2gWTmgXShFVZQNoGEcAAAAAAAAAAGgZTmgaRwAAAAAAAAAAaBtOaEBLDGhCSwFoQ2grKYGUfZQoaC5oMWgySwKFlGg0aDVoNmhYaD6IaD9LEHViEP////////////////////8AAAAAAAAAAAAAAAAAAPA/lUIAAAAAAAAAaExoXGhJQwgCAAAAAAAAAJSGlFKUaGBLA2hhaGRLDGgrKYGUfZQoaC5oMWgySwGFlGg0aDVoNmhJaD6IaD9LEHViBP////8CAAAAAAAAAJU2AAAAAAAAAEsBh5RSlH2UKGgRSwVoa0sTaGxoKymBlH2UKGguaDFoMksThZRoNGg1aDZocmg+iGg/SxB1Ygj//////////wEAAAAAAAAACgAAAAAAAAADAAAAAAAAAAAAABBTDSZA5lLNU3Jx3z+YAAAAAAAAAAAAAAAAYG1AAQAAAAAAAAACAAAAAAAAAAkAAAAAAAAABAAAAAAAAAAAAAAAX184QCg5amw4Js0/XgAAAAAAAAAAAAAAACBiQAEAAAAAAAAAAwAAAAAAAAAGAAAAAAAAAAgAAAAAAAAAAAAA4A1p0j/IPBhfhOfCP1cAAAAAAAAAAAAAAAAgYUAAAAAAAAAAAAQAAAAAAAAABQAAAAAAAAALAAAAAAAAAAAAAJgu3lRAHMdxHMdx3D8CAAAAAAAAAAAAAAAAAAhAAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAAQAAAAAAAAAAAAAAAADwPwAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAEAAAAAAAAAAAAAAAAAAEAAAAAAAAAAAAcAAAAAAAAACAAAAAAAAAACAAAAAAAAAAAAAAAeyjRAyGl5dwkKwD9VAAAAAAAAAAAAAAAAwGBAAQAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAATgAAAAAAAAAAAAAAAEBfQAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAcAAAAAAAAAAAAAAAAAIkAAAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAAHAAAAAAAAAAAAAAAAACBAAAAAAAAAAAALAAAAAAAAAAwAAAAAAAAABAAAAAAAAAAAAABwFIAnQLwU/MbKXMI/OgAAAAAAAAAAAAAAAIBWQAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAIAAAAAAAAAAAAAAAAACEAAAAAAAAAAAA0AAAAAAAAAEgAAAAAAAAAEAAAAAAAAAAAAAHAPLC5AYJSNRjp1tj84AAAAAAAAAAAAAAAAwFVAAAAAAAAAAAAOAAAAAAAAABEAAAAAAAAACAAAAAAAAAAAAADgkKXnPwAAAAAAANg/CQAAAAAAAAAAAAAAAAAwQAAAAAAAAAAADwAAAAAAAAAQAAAAAAAAAAkAAAAAAAAAAAAAYN07BkAcx3Ecx3HcPwMAAAAAAAAAAAAAAAAAGEABAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAACAAAAAAAAAAAAAAAAABBAAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAAQAAAAAAAAAAAAAAAAAAQAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAYAAAAAAAAAAAAAAAAAJEAAAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAAvAAAAAAAAAAAAAAAAwFFAAAAAAAAAAACVKQAAAAAAAABojmgrKYGUfZQoaC5oMWgySxNLAUsCh5RoNGg1aDZoWGg+iGg/SxB1Yg3/////////////////CejBalrH2z/8C5/KUhziP89bDOm8xcA/DOm8xZDO6z9/3Lq8A460P3CkaIg/bu0/VVVVVVVV5T9VVVVVVVXVPwAAAAAAAAAAAAAAAAAA8D8AAAAAAADwPwAAAAAAAAAAKme38KsxsT8bE+mBytntPwAAAAAAAAAAAAAAAAAA8D8AAAAAAADwPwAAAAAAAAAAAAAAAAAA8D8AAAAAAAAAAC7Ygi3Ygu0/lD7pkz7psz8AAAAAAAAAAAAAAAAAAPA/s3XoN1uH7j/IpHiBTIqnPwAAAAAAAOg/AAAAAAAA0D9VVVVVVVXVP1VVVVVVVeU/AAAAAAAAAAAAAAAAAADwPwAAAAAAAPA/AAAAAAAAAAAAAAAAAADwPwAAAAAAAAAAAAAAAAAA8D8AAAAAAAAAAJWGAAAAAAAAAHViaBxoHXViaAopgZR9lChoDWgOaA9oEGgRSwpoEksCaBNLAWgURwAAAAAAAAAAaBVoJ2gWTmgXSoMp6nJoGEcAAAAAAAAAAGgZTmgaRwAAAAAAAAAAaBtOaEBLDGhCSwFoQ2grKYGUfZQoaC5oMWgySwKFlGg0aDVoNmhYaD6IaD9LEHViEP////////////////////8AAAAAAAAAAAAAAAAAAPA/lUIAAAAAAAAAaExoXGhJQwgCAAAAAAAAAJSGlFKUaGBLA2hhaGRLDGgrKYGUfZQoaC5oMWgySwGFlGg0aDVoNmhJaD6IaD9LEHViBP////8CAAAAAAAAAJU2AAAAAAAAAEsBh5RSlH2UKGgRSwVoa0sPaGxoKymBlH2UKGguaDFoMksPhZRoNGg1aDZocmg+iGg/SxB1Ygj//////////wEAAAAAAAAADgAAAAAAAAACAAAAAAAAAAAAAPBbIzlASkofsp/e3z+XAAAAAAAAAAAAAAAAYG1AAQAAAAAAAAACAAAAAAAAAAkAAAAAAAAAAgAAAAAAAAAAAADQ4c41QDDGrCFzxK4/UgAAAAAAAAAAAAAAACBgQAEAAAAAAAAAAwAAAAAAAAAEAAAAAAAAAAoAAAAAAAAAAAAAgFbjxj8wznrz7j+gP08AAAAAAAAAAAAAAAAAX0AAAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAABAAAAAAAAAAAAAAAAAPA/AAAAAAAAAAAFAAAAAAAAAAYAAAAAAAAAAAAAAAAAAAAAAAAAAHyZQCAfy3zZg5A/TgAAAAAAAAAAAAAAAMBeQAEAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAEsAAAAAAAAAAAAAAADAXUAAAAAAAAAAAAcAAAAAAAAACAAAAAAAAAAFAAAAAAAAAAAAACj+d+g/AAAAAAAA2D8DAAAAAAAAAAAAAAAAABBAAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAAQAAAAAAAAAAAAAAAADwPwAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAIAAAAAAAAAAAAAAAAACEAAAAAAAAAAAAoAAAAAAAAACwAAAAAAAAALAAAAAAAAAAAAAGDi3UlAuB6F61G43j8DAAAAAAAAAAAAAAAAABRAAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAAQAAAAAAAAAAAAAAAADwPwAAAAAAAAAADAAAAAAAAAANAAAAAAAAAAoAAAAAAAAAAAAAyEIjIUAAAAAAAADYPwIAAAAAAAAAAAAAAAAAEEAAAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAABAAAAAAAAAAAAAAAAAAhAAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAAQAAAAAAAAAAAAAAAADwPwAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAEUAAAAAAAAAAAAAAACAWkAAAAAAAAAAAJUpAAAAAAAAAGiOaCspgZR9lChoLmgxaDJLD0sBSwKHlGg0aDVoNmhYaD6IaD9LEHViDf////////////////94Nuo7G/XdP8TkCmJyBeE/8Af8AX/Anz/AH/AH/AHvP4QQQgghhJA/fO+999577z8AAAAAAADwPwAAAAAAAAAApxBoCoGmgD+9X9b7Zb3vPwAAAAAAAAAAAAAAAAAA8D8AAAAAAADQPwAAAAAAAOg/AAAAAAAA8D8AAAAAAAAAAAAAAAAAAAAAAAAAAAAA8D+amZmZmZnZPzMzMzMzM+M/AAAAAAAA8D8AAAAAAAAAAAAAAAAAANA/AAAAAAAA6D8AAAAAAAAAAAAAAAAAAPA/AAAAAAAA8D8AAAAAAAAAAAAAAAAAAPA/AAAAAAAAAACVhgAAAAAAAAB1YmgcaB11YmgKKYGUfZQoaA1oDmgPaBBoEUsKaBJLAmgTSwFoFEcAAAAAAAAAAGgVaCdoFk5oF0pYIjRxaBhHAAAAAAAAAABoGU5oGkcAAAAAAAAAAGgbTmhASwxoQksBaENoKymBlH2UKGguaDFoMksChZRoNGg1aDZoWGg+iGg/SxB1YhD/////////////////////AAAAAAAAAAAAAAAAAADwP5VCAAAAAAAAAGhMaFxoSUMIAgAAAAAAAACUhpRSlGhgSwNoYWhkSwxoKymBlH2UKGguaDFoMksBhZRoNGg1aDZoSWg+iGg/SxB1YgT/////AgAAAAAAAACVNgAAAAAAAABLAYeUUpR9lChoEUsEaGtLCWhsaCspgZR9lChoLmgxaDJLCYWUaDRoNWg2aHJoPohoP0sQdWII//////////8BAAAAAAAAAAgAAAAAAAAAAgAAAAAAAAAAAACQ/8o4QKRo6ymVvt8/jwAAAAAAAAAAAAAAAGBtQAEAAAAAAAAAAgAAAAAAAAADAAAAAAAAAAoAAAAAAAAAAAAAgFbjxj9QFmGjCReuP1MAAAAAAAAAAAAAAACAYEAAAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAABAAAAAAAAAAAAAAAAAABAAAAAAAAAAAAEAAAAAAAAAAUAAAAAAAAAAgAAAAAAAAAAAADQ4c41QCDBDZ3gBZ8/UgAAAAAAAAAAAAAAAEBgQAEAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAE8AAAAAAAAAAAAAAACAX0AAAAAAAAAAAAYAAAAAAAAABwAAAAAAAAAJAAAAAAAAAAAAAGC+zQNAAAAAAAAA4D8DAAAAAAAAAAAAAAAAABBAAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAAQAAAAAAAAAAAAAAAAAAQAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAIAAAAAAAAAAAAAAAAAAEAAAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAA8AAAAAAAAAAAAAAAAwFlAAAAAAAAAAACVKQAAAAAAAABojmgrKYGUfZQoaC5oMWgySwlLAUsCh5RoNGg1aDZoWGg+iGg/SxB1Yg3/////////////////Dhl77fIj3T95c0KJBm7hPwgffPDBB58/CB988MEH7z8AAAAAAADwPwAAAAAAAAAAIPiBH/iBjz8g+IEf+IHvPwAAAAAAAAAAAAAAAAAA8D8AAAAAAADgPwAAAAAAAOA/AAAAAAAAAAAAAAAAAADwPwAAAAAAAPA/AAAAAAAAAAAAAAAAAADwPwAAAAAAAAAAlYYAAAAAAAAAdWJoHGgddWJoCimBlH2UKGgNaA5oD2gQaBFLCmgSSwJoE0sBaBRHAAAAAAAAAABoFWgnaBZOaBdKO6kzd2gYRwAAAAAAAAAAaBlOaBpHAAAAAAAAAABoG05oQEsMaEJLAWhDaCspgZR9lChoLmgxaDJLAoWUaDRoNWg2aFhoPohoP0sQdWIQ/////////////////////wAAAAAAAAAAAAAAAAAA8D+VQgAAAAAAAABoTGhcaElDCAIAAAAAAAAAlIaUUpRoYEsDaGFoZEsMaCspgZR9lChoLmgxaDJLAYWUaDRoNWg2aEloPohoP0sQdWIE/////wIAAAAAAAAAlTYAAAAAAAAASwGHlFKUfZQoaBFLBWhrSxlobGgrKYGUfZQoaC5oMWgySxmFlGg0aDVoNmhyaD6IaD9LEHViCP//////////AQAAAAAAAAAMAAAAAAAAAAMAAAAAAAAAAAAAkFsrJECiTiUQDe7fP5cAAAAAAAAAAAAAAABgbUABAAAAAAAAAAIAAAAAAAAABwAAAAAAAAACAAAAAAAAAAAAALAaRDNA+txU12zx1T9TAAAAAAAAAAAAAAAAgGBAAQAAAAAAAAADAAAAAAAAAAQAAAAAAAAACwAAAAAAAAAAAACgF3AXQIBm2MKmzrY/RQAAAAAAAAAAAAAAAMBaQAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAEAAAAAAAAAAAAAAAAAAEAAAAAAAAAAAAUAAAAAAAAABgAAAAAAAAAEAAAAAAAAAAAAALB+FT5AoPI/XtVrrD9EAAAAAAAAAAAAAAAAQFpAAQAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAQwAAAAAAAAAAAAAAAIBZQAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAEAAAAAAAAAAAAAAAAACEAAAAAAAAAAAAgAAAAAAAAACwAAAAAAAAALAAAAAAAAAAAAAPC1SU9AYDJVMCqpsz8OAAAAAAAAAAAAAAAAADlAAAAAAAAAAAAJAAAAAAAAAAoAAAAAAAAACAAAAAAAAAAAAABwgYvdPwAAAAAAANg/AwAAAAAAAAAAAAAAAAAQQAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAEAAAAAAAAAAAAAAAAA8D8AAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAACAAAAAAAAAAAAAAAAAAhAAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAACwAAAAAAAAAAAAAAAAA1QAAAAAAAAAAADQAAAAAAAAAQAAAAAAAAAAEAAAAAAAAAAAAA0MvrRkAs6dHVE2rEP0QAAAAAAAAAAAAAAADAWUAAAAAAAAAAAA4AAAAAAAAADwAAAAAAAAAAAAAAAAAAAAAAAAAA4pdAiMb60Fgf2j8OAAAAAAAAAAAAAAAAADVAAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAABAAAAAAAAAAAAAAAAAAYQAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAoAAAAAAAAAAAAAAAAALkAAAAAAAAAAABEAAAAAAAAAFgAAAAAAAAAIAAAAAAAAAAAAAJD87fM/0IvK7uALsj82AAAAAAAAAAAAAAAAgFRAAQAAAAAAAAASAAAAAAAAABUAAAAAAAAAAwAAAAAAAAAAAACwq6QlQADp2cq7rJ0/LAAAAAAAAAAAAAAAAABRQAAAAAAAAAAAEwAAAAAAAAAUAAAAAAAAAAsAAAAAAAAAAAAA0NyqREB6FK5H4XrUPwQAAAAAAAAAAAAAAAAAFEAAAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAABAAAAAAAAAAAAAAAAAPA/AAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAAwAAAAAAAAAAAAAAAAAQQAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAACgAAAAAAAAAAAAAAACAT0AAAAAAAAAAABcAAAAAAAAAGAAAAAAAAAADAAAAAAAAAAAAAMBf4StA2IfG+tBYzz8KAAAAAAAAAAAAAAAAACxAAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAAgAAAAAAAAAAAAAAAAAAQAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAgAAAAAAAAAAAAAAAAAKEAAAAAAAAAAAJUpAAAAAAAAAGiOaCspgZR9lChoLmgxaDJLGUsBSwKHlGg0aDVoNmhYaD6IaD9LEHViDf/////////////////22uVHur/gPxRKNHCLgN4/H3zwwQcfzD/44IMPPvjoP+/UtRzc7Kc/saI0PjKB7j8AAAAAAADwPwAAAAAAAAAAHdRBHdRBnT9f8RVf8RXvPwAAAAAAAAAAAAAAAAAA8D8AAAAAAADwPwAAAAAAAAAAuB6F61G47j97FK5H4XqkPwAAAAAAAOg/AAAAAAAA0D8AAAAAAAAAAAAAAAAAAPA/AAAAAAAA8D8AAAAAAAAAAAAAAAAAAPA/AAAAAAAAAAA82G+1MTTtPyM+gVRyXrY/t23btm3b5j+SJEmSJEnSPwAAAAAAAAAAAAAAAAAA8D8AAAAAAADwPwAAAAAAAAAA1K5E7UrU7j+7ErUrUbuiP4iHh4eHh+8/Hh4eHh4ejj+amZmZmZnpP5qZmZmZmck/AAAAAAAAAAAAAAAAAADwPwAAAAAAAPA/AAAAAAAAAAAAAAAAAADwPwAAAAAAAAAA27Zt27Zt6z+SJEmSJEnCPwAAAAAAAAAAAAAAAAAA8D8AAAAAAADwPwAAAAAAAAAAlYYAAAAAAAAAdWJoHGgddWJoCimBlH2UKGgNaA5oD2gQaBFLCmgSSwJoE0sBaBRHAAAAAAAAAABoFWgnaBZOaBdKDagzEGgYRwAAAAAAAAAAaBlOaBpHAAAAAAAAAABoG05oQEsMaEJLAWhDaCspgZR9lChoLmgxaDJLAoWUaDRoNWg2aFhoPohoP0sQdWIQ/////////////////////wAAAAAAAAAAAAAAAAAA8D+VQgAAAAAAAABoTGhcaElDCAIAAAAAAAAAlIaUUpRoYEsDaGFoZEsMaCspgZR9lChoLmgxaDJLAYWUaDRoNWg2aEloPohoP0sQdWIE/////wIAAAAAAAAAlTYAAAAAAAAASwGHlFKUfZQoaBFLBWhrSxtobGgrKYGUfZQoaC5oMWgySxuFlGg0aDVoNmhyaD6IaD9LEHViCP//////////AQAAAAAAAAAQAAAAAAAAAAUAAAAAAAAAAAAAkIKe7D+0w0+RdV7fP5UAAAAAAAAAAAAAAABgbUABAAAAAAAAAAIAAAAAAAAACQAAAAAAAAAIAAAAAAAAAAAAABAO/OY/mpBS1D9r3z9ZAAAAAAAAAAAAAAAAoGFAAQAAAAAAAAADAAAAAAAAAAgAAAAAAAAABwAAAAAAAAAAAABQQGMlQHqIN7wSWt0/LQAAAAAAAAAAAAAAAEBSQAEAAAAAAAAABAAAAAAAAAAHAAAAAAAAAAIAAAAAAAAAAAAAwGs7O0BSZ5f0SuHfPx4AAAAAAAAAAAAAAACASEAAAAAAAAAAAAUAAAAAAAAABgAAAAAAAAAJAAAAAAAAAAAAALC3SglASFD8GHPXwj8OAAAAAAAAAAAAAAAAADlAAQAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAADQAAAAAAAAAAAAAAAAA3QAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAEAAAAAAAAAAAAAAAAAAEAAAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAAQAAAAAAAAAAAAAAAAADhAAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAADwAAAAAAAAAAAAAAAAA4QAAAAAAAAAAACgAAAAAAAAANAAAAAAAAAAgAAAAAAAAAAAAAYMsc+j9Iz1beZe3UPywAAAAAAAAAAAAAAAAAUUABAAAAAAAAAAsAAAAAAAAADAAAAAAAAAAJAAAAAAAAAAAAANBlBAZAJA8GnHEtwj8iAAAAAAAAAAAAAAAAAEpAAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAAwAAAAAAAAAAAAAAAAAQQAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAB8AAAAAAAAAAAAAAAAASEAAAAAAAAAAAA4AAAAAAAAADwAAAAAAAAAKAAAAAAAAAAAAAJiTjxFAAAAAAAAA3j8KAAAAAAAAAAAAAAAAADBAAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAABQAAAAAAAAAAAAAAAAAkQAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAUAAAAAAAAAAAAAAAAAGEAAAAAAAAAAABEAAAAAAAAAGAAAAAAAAAADAAAAAAAAAAAAAABTXShAbD0u0RM11j88AAAAAAAAAAAAAAAAgFdAAQAAAAAAAAASAAAAAAAAABcAAAAAAAAAAgAAAAAAAAAAAABQetM7QFhJFdt+Fr8/MAAAAAAAAAAAAAAAAEBTQAEAAAAAAAAAEwAAAAAAAAAWAAAAAAAAAAEAAAAAAAAAAAAA0NyqRkAgotC5pKubPy4AAAAAAAAAAAAAAABAUkAAAAAAAAAAABQAAAAAAAAAFQAAAAAAAAABAAAAAAAAAAAAAIAeakZAAAAAAAAAvj8JAAAAAAAAAAAAAAAAADBAAQAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAACAAAAAAAAAAAAAAAAAAuQAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAEAAAAAAAAAAAAAAAAA8D8AAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAAlAAAAAAAAAAAAAAAAgExAAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAAgAAAAAAAAAAAAAAAAAQQAAAAAAAAAAAGQAAAAAAAAAaAAAAAAAAAAoAAAAAAAAAAAAAyD3P9D+ISQ3RlFi8PwwAAAAAAAAAAAAAAAAAMUAAAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAABAAAAAAAAAAAAAAAAAPA/AAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAACwAAAAAAAAAAAAAAAAAwQAAAAAAAAAAAlSkAAAAAAAAAaI5oKymBlH2UKGguaDFoMksbSwFLAoeUaDRoNWg2aFhoPohoP0sQdWIN/////////////////zvenFCigds/45Cx1y4/4j9JOKV58SfiP2+PtQwdsNs/tmzZsmXL1j+lSZMmTZrkPz801ofG+uA/g5dT8HIK3j97FK5H4Xq0P3E9CtejcO0/AAAAAAAAAAAAAAAAAADwPwAAAAAAAPA/AAAAAAAAAAAAAAAAAADwPwAAAAAAAAAAAAAAAAAAAAAAAAAAAADwP2lpaWlpaek/WlpaWlpayj+e2Imd2IntPxQ7sRM7sbM/AAAAAAAAAAAAAAAAAADwPwAAAAAAAPA/AAAAAAAAAAAAAAAAAADYPwAAAAAAAOQ/AAAAAAAAAAAAAAAAAADwPwAAAAAAAPA/AAAAAAAAAAByBTG5gpjMP6O+s1Hf2eg/Vn5CnJWfsD81sHdMDeztP+DAgQMHDow//Pjx48eP7z8AAAAAAACwPwAAAAAAAO4/AAAAAAAAAAAAAAAAAADwPwAAAAAAAPA/AAAAAAAAAAAAAAAAAAAAAAAAAAAAAPA/AAAAAAAA8D8AAAAAAAAAAB4eHh4eHu4/Hh4eHh4erj8AAAAAAAAAAAAAAAAAAPA/AAAAAAAA8D8AAAAAAAAAAJWGAAAAAAAAAHViaBxoHXViaAopgZR9lChoDWgOaA9oEGgRSwpoEksCaBNLAWgURwAAAAAAAAAAaBVoJ2gWTmgXSvEg805oGEcAAAAAAAAAAGgZTmgaRwAAAAAAAAAAaBtOaEBLDGhCSwFoQ2grKYGUfZQoaC5oMWgySwKFlGg0aDVoNmhYaD6IaD9LEHViEP////////////////////8AAAAAAAAAAAAAAAAAAPA/lUIAAAAAAAAAaExoXGhJQwgCAAAAAAAAAJSGlFKUaGBLA2hhaGRLDGgrKYGUfZQoaC5oMWgySwGFlGg0aDVoNmhJaD6IaD9LEHViBP////8CAAAAAAAAAJU2AAAAAAAAAEsBh5RSlH2UKGgRSwdoa0sdaGxoKymBlH2UKGguaDFoMksdhZRoNGg1aDZocmg+iGg/SxB1Ygj//////////wEAAAAAAAAAGAAAAAAAAAAIAAAAAAAAAAAAAODq+uQ/cuZQdNyT3z+cAAAAAAAAAAAAAAAAYG1AAAAAAAAAAAACAAAAAAAAABUAAAAAAAAAAwAAAAAAAAAAAADgTx4mQHiLkBR9Gtc/SAAAAAAAAAAAAAAAAIBbQAEAAAAAAAAAAwAAAAAAAAAOAAAAAAAAAAgAAAAAAAAAAAAAQFNc2j9wtvtAhsvAPzgAAAAAAAAAAAAAAABAVUAAAAAAAAAAAAQAAAAAAAAABQAAAAAAAAAAAAAAAAAAAAAAAAAANI9AvMva6fgH1z8JAAAAAAAAAAAAAAAAADFAAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAAQAAAAAAAAAAAAAAAAAAQAAAAAAAAAAABgAAAAAAAAAJAAAAAAAAAAoAAAAAAAAAAAAA0DJQBUDscvuDDJXNPwgAAAAAAAAAAAAAAAAALkAAAAAAAAAAAAcAAAAAAAAACAAAAAAAAAAKAAAAAAAAAAAAADBudPs/AAAAAAAA4D8CAAAAAAAAAAAAAAAAAABAAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAAQAAAAAAAAAAAAAAAADwPwAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAEAAAAAAAAAAAAAAAAA8D8AAAAAAAAAAAoAAAAAAAAADQAAAAAAAAABAAAAAAAAAAAAAFDAZEZAJA8GnHEtwj8GAAAAAAAAAAAAAAAAACpAAAAAAAAAAAALAAAAAAAAAAwAAAAAAAAAAgAAAAAAAAAAAADgtzU5QAAAAAAAANg/AgAAAAAAAAAAAAAAAAAQQAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAEAAAAAAAAAAAAAAAAACEAAAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAABAAAAAAAAAAAAAAAAAPA/AAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAABAAAAAAAAAAAAAAAAAAiQAAAAAAAAAAADwAAAAAAAAASAAAAAAAAAAMAAAAAAAAAAAAAsKukJUDQs5V3WTutPy8AAAAAAAAAAAAAAAAAUUABAAAAAAAAABAAAAAAAAAAEQAAAAAAAAAEAAAAAAAAAAAAAMAQ+jtAIMENneAFnz8tAAAAAAAAAAAAAAAAQFBAAQAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAALAAAAAAAAAAAAAAAAABQQAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAEAAAAAAAAAAAAAAAAA8D8AAAAAAAAAABMAAAAAAAAAFAAAAAAAAAAJAAAAAAAAAAAAAOB0RQZAHMdxHMdx3D8CAAAAAAAAAAAAAAAAAAhAAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAAQAAAAAAAAAAAAAAAAAAQAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAEAAAAAAAAAAAAAAAAA8D8AAAAAAAAAABYAAAAAAAAAFwAAAAAAAAACAAAAAAAAAAAAADCV/jVAehSuR+F61D8QAAAAAAAAAAAAAAAAADlAAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAAgAAAAAAAAAAAAAAAAAUQAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAA4AAAAAAAAAAAAAAAAANEAAAAAAAAAAABkAAAAAAAAAGgAAAAAAAAAJAAAAAAAAAAAAAFDYrAZAeqhtwygI3j9UAAAAAAAAAAAAAAAAQF9AAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAHwAAAAAAAAAAAAAAAIBGQAAAAAAAAAAAGwAAAAAAAAAcAAAAAAAAAAIAAAAAAAAAAAAAcEPmMkDwKFyPwvWoPzUAAAAAAAAAAAAAAAAAVEAAAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAACAAAAAAAAAAAAAAAAAABAAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAMwAAAAAAAAAAAAAAAIBTQAAAAAAAAAAAlSkAAAAAAAAAaI5oKymBlH2UKGguaDFoMksdSwFLAoeUaDRoNWg2aFhoPohoP0sQdWIN/////////////////6T7C5/KUtw/LgJ6sJrW4T9BnhLkKUHOP3BY+4a1b+g/EhISEhISsj++vb29vb3tPx4eHh4eHs4/eHh4eHh46D8AAAAAAADwPwAAAAAAAAAAERERERERwT+8u7u7u7vrPwAAAAAAAOA/AAAAAAAA4D8AAAAAAAAAAAAAAAAAAPA/AAAAAAAA8D8AAAAAAAAAABQ7sRM7sbM/ntiJndiJ7T8AAAAAAADQPwAAAAAAAOg/AAAAAAAAAAAAAAAAAADwPwAAAAAAAPA/AAAAAAAAAAAAAAAAAAAAAAAAAAAAAPA/Hh4eHh4enj8PDw8PDw/vPyD4gR/4gY8/IPiBH/iB7z8AAAAAAAAAAAAAAAAAAPA/AAAAAAAA8D8AAAAAAAAAAFVVVVVVVdU/VVVVVVVV5T8AAAAAAAAAAAAAAAAAAPA/AAAAAAAA8D8AAAAAAAAAAJqZmZmZmek/mpmZmZmZyT8AAAAAAAAAAAAAAAAAAPA/AAAAAAAA8D8AAAAAAAAAACuHFtnO9+M/qvHSTWIQ2D8AAAAAAAAAAAAAAAAAAPA/MzMzMzMz7z+amZmZmZmZPwAAAAAAAAAAAAAAAAAA8D8AAAAAAADwPwAAAAAAAAAAlYYAAAAAAAAAdWJoHGgddWJoCimBlH2UKGgNaA5oD2gQaBFLCmgSSwJoE0sBaBRHAAAAAAAAAABoFWgnaBZOaBdK+aeqYmgYRwAAAAAAAAAAaBlOaBpHAAAAAAAAAABoG05oQEsMaEJLAWhDaCspgZR9lChoLmgxaDJLAoWUaDRoNWg2aFhoPohoP0sQdWIQ/////////////////////wAAAAAAAAAAAAAAAAAA8D+VQgAAAAAAAABoTGhcaElDCAIAAAAAAAAAlIaUUpRoYEsDaGFoZEsMaCspgZR9lChoLmgxaDJLAYWUaDRoNWg2aEloPohoP0sQdWIE/////wIAAAAAAAAAlTYAAAAAAAAASwGHlFKUfZQoaBFLBWhrSw9obGgrKYGUfZQoaC5oMWgySw+FlGg0aDVoNmhyaD6IaD9LEHViCP//////////AQAAAAAAAAAMAAAAAAAAAAMAAAAAAAAAAAAAEIYEJEBii+wM/PPfP5gAAAAAAAAAAAAAAABgbUABAAAAAAAAAAIAAAAAAAAACwAAAAAAAAACAAAAAAAAAAAAABDVszVAhHoay+j+0T9XAAAAAAAAAAAAAAAAQGBAAQAAAAAAAAADAAAAAAAAAAgAAAAAAAAACQAAAAAAAAAAAABAL3sJQBD0P7p87ao/SwAAAAAAAAAAAAAAAMBbQAEAAAAAAAAABAAAAAAAAAAFAAAAAAAAAAIAAAAAAAAAAAAAQIiiKkCQCKKguXGiP0kAAAAAAAAAAAAAAABAW0ABAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAABAAAAAAAAAAAAAAAAAQFdAAAAAAAAAAAAGAAAAAAAAAAcAAAAAAAAAAgAAAAAAAAAAAAAwnxorQAAAAAAAAMw/CQAAAAAAAAAAAAAAAAAwQAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAEAAAAAAAAAAAAAAAAAAEAAAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAAIAAAAAAAAAAAAAAAAACxAAAAAAAAAAAAJAAAAAAAAAAoAAAAAAAAABQAAAAAAAAAAAADoj6/kPwAAAAAAAOA/AgAAAAAAAAAAAAAAAAAAQAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAEAAAAAAAAAAAAAAAAA8D8AAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAABAAAAAAAAAAAAAAAAAPA/AAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAADAAAAAAAAAAAAAAAAAAzQAAAAAAAAAAADQAAAAAAAAAOAAAAAAAAAAkAAAAAAAAAAAAAAMYLBUDQBabyTji3P0EAAAAAAAAAAAAAAABAWkAAAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAAEAAAAAAAAAAAAAAAAABRAAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAPQAAAAAAAAAAAAAAAABZQAAAAAAAAAAAlSkAAAAAAAAAaI5oKymBlH2UKGguaDFoMksPSwFLAoeUaDRoNWg2aFhoPohoP0sQdWIN/////////////////w9W0zrenOA/4VNZikPG3j+WWqmVWqnFP1uplVqpleo/0LrBFPmsmz8q8lk3mCLvP6AsgU37yZI/m/aTJbBp7z8AAAAAAAAAAAAAAAAAAPA/AAAAAAAAwD8AAAAAAADsPwAAAAAAAPA/AAAAAAAAAAAAAAAAAAAAAAAAAAAAAPA/AAAAAAAA4D8AAAAAAADgPwAAAAAAAPA/AAAAAAAAAAAAAAAAAAAAAAAAAAAAAPA/AAAAAAAA8D8AAAAAAAAAAJ7neZ7nee4/GIZhGIZhqD8AAAAAAAAAAAAAAAAAAPA/AAAAAAAA8D8AAAAAAAAAAJWGAAAAAAAAAHViaBxoHXViaAopgZR9lChoDWgOaA9oEGgRSwpoEksCaBNLAWgURwAAAAAAAAAAaBVoJ2gWTmgXSggr+01oGEcAAAAAAAAAAGgZTmgaRwAAAAAAAAAAaBtOaEBLDGhCSwFoQ2grKYGUfZQoaC5oMWgySwKFlGg0aDVoNmhYaD6IaD9LEHViEP////////////////////8AAAAAAAAAAAAAAAAAAPA/lUIAAAAAAAAAaExoXGhJQwgCAAAAAAAAAJSGlFKUaGBLA2hhaGRLDGgrKYGUfZQoaC5oMWgySwGFlGg0aDVoNmhJaD6IaD9LEHViBP////8CAAAAAAAAAJU2AAAAAAAAAEsBh5RSlH2UKGgRSwVoa0sTaGxoKymBlH2UKGguaDFoMksThZRoNGg1aDZocmg+iGg/SxB1Ygj//////////wEAAAAAAAAAEgAAAAAAAAAHAAAAAAAAAAAAAFDRoTdAtMNPkXVe3z+QAAAAAAAAAAAAAAAAYG1AAQAAAAAAAAACAAAAAAAAAAsAAAAAAAAABAAAAAAAAAAAAABAPdIxQAK6/9rF7d8/gQAAAAAAAAAAAAAAAIBqQAEAAAAAAAAAAwAAAAAAAAAIAAAAAAAAAAMAAAAAAAAAAAAAoFZcJUCaAXq2EzbVP08AAAAAAAAAAAAAAAAAX0ABAAAAAAAAAAQAAAAAAAAABQAAAAAAAAAJAAAAAAAAAAAAAFDCMQdAYNO4uoO+tT86AAAAAAAAAAAAAAAAgFZAAQAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAANAAAAAAAAAAAAAAAAABUQAAAAAAAAAAABgAAAAAAAAAHAAAAAAAAAAIAAAAAAAAAAAAASGYkNUC4HoXrUbjePwYAAAAAAAAAAAAAAAAAJEAAAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAADAAAAAAAAAAAAAAAAABhAAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAAwAAAAAAAAAAAAAAAAAQQAAAAAAAAAAACQAAAAAAAAAKAAAAAAAAAAkAAAAAAAAAAAAAAMoNBkDSs5V3WTvdPxUAAAAAAAAAAAAAAAAAQUAAAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAAGAAAAAAAAAAAAAAAAAChAAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAADwAAAAAAAAAAAAAAAAA2QAAAAAAAAAAADAAAAAAAAAARAAAAAAAAAAIAAAAAAAAAAAAA8FsjOUCS03ytnh3QPzIAAAAAAAAAAAAAAAAAVkAAAAAAAAAAAA0AAAAAAAAADgAAAAAAAAABAAAAAAAAAAAAAFD4EENAiEXKwNOt2T8KAAAAAAAAAAAAAAAAADJAAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAAgAAAAAAAAAAAAAAAAAQQAAAAAAAAAAADwAAAAAAAAAQAAAAAAAAAAsAAAAAAAAAAAAAwCFANEBANNaHxvrAPwgAAAAAAAAAAAAAAAAALEAAAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAABAAAAAAAAAAAAAAAAAPA/AAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAABwAAAAAAAAAAAAAAAAAqQAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAACgAAAAAAAAAAAAAAACAUUAAAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAAPAAAAAAAAAAAAAAAAADdAAAAAAAAAAACVKQAAAAAAAABojmgrKYGUfZQoaC5oMWgySxNLAUsCh5RoNGg1aDZoWGg+iGg/SxB1Yg3/////////////////O96cUKKB2z/jkLHXLj/iP5GaYLyVfd4/uLLPITXB4D/XWmuttdbKP0oppZRSSuk/F2zBFmzBpj8/6ZM+6ZPuPwAAAAAAAAAAAAAAAAAA8D+amZmZmZnZPzMzMzMzM+M/AAAAAAAAAAAAAAAAAADwPwAAAAAAAPA/AAAAAAAAAAC1tLS0tLTkP5eWlpaWltY/AAAAAAAAAAAAAAAAAADwPwAAAAAAAPA/AAAAAAAAAABGF1100UXrP+miiy666MI/chzHcRzH0T/HcRzHcRznPwAAAAAAAPA/AAAAAAAAAACSJEmSJEmyP27btm3btu0/AAAAAAAA8D8AAAAAAAAAAAAAAAAAAAAAAAAAAAAA8D8AAAAAAADwPwAAAAAAAAAAAAAAAAAAAAAAAAAAAADwP5WGAAAAAAAAAHViaBxoHXViaAopgZR9lChoDWgOaA9oEGgRSwpoEksCaBNLAWgURwAAAAAAAAAAaBVoJ2gWTmgXSlldFgRoGEcAAAAAAAAAAGgZTmgaRwAAAAAAAAAAaBtOaEBLDGhCSwFoQ2grKYGUfZQoaC5oMWgySwKFlGg0aDVoNmhYaD6IaD9LEHViEP////////////////////8AAAAAAAAAAAAAAAAAAPA/lUIAAAAAAAAAaExoXGhJQwgCAAAAAAAAAJSGlFKUaGBLA2hhaGRLDGgrKYGUfZQoaC5oMWgySwGFlGg0aDVoNmhJaD6IaD9LEHViBP////8CAAAAAAAAAJU2AAAAAAAAAEsBh5RSlH2UKGgRSwNoa0sNaGxoKymBlH2UKGguaDFoMksNhZRoNGg1aDZocmg+iGg/SxB1Ygj//////////wEAAAAAAAAACAAAAAAAAAAKAAAAAAAAAAAAANBhpxRAag3LjaQG3z+dAAAAAAAAAAAAAAAAYG1AAQAAAAAAAAACAAAAAAAAAAUAAAAAAAAACQAAAAAAAAAAAACw+n4IQOiJGOSJ4dI/XAAAAAAAAAAAAAAAAGBhQAEAAAAAAAAAAwAAAAAAAAAEAAAAAAAAAAUAAAAAAAAAAAAA4GT8AkCAxvrQWB+SP0kAAAAAAAAAAAAAAAAAXEABAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAABIAAAAAAAAAAAAAAAAwFtAAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAAQAAAAAAAAAAAAAAAADwPwAAAAAAAAAABgAAAAAAAAAHAAAAAAAAAAMAAAAAAAAAAAAAAOvrE0Dg6db8sEjJPxMAAAAAAAAAAAAAAAAAO0AAAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAACAAAAAAAAAAAAAAAAAAhAAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAEQAAAAAAAAAAAAAAAAA4QAAAAAAAAAAACQAAAAAAAAAMAAAAAAAAAAIAAAAAAAAAAAAAsF1yNkAAAAAAAADYP0EAAAAAAAAAAAAAAAAAWEAAAAAAAAAAAAoAAAAAAAAACwAAAAAAAAAJAAAAAAAAAAAAAOBCyglAYDJVMCqpsz8SAAAAAAAAAAAAAAAAADlAAQAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAEQAAAAAAAAAAAAAAAAA4QAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAEAAAAAAAAAAAAAAAAA8D8AAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAAvAAAAAAAAAAAAAAAAwFFAAAAAAAAAAACVKQAAAAAAAABojmgrKYGUfZQoaC5oMWgySw1LAUsCh5RoNGg1aDZoWGg+iGg/SxB1Yg3/////////////////A7cI6MFq2j9+pPsLn8riP4jiL3KGBcc/Xgd0Y54+6j+SJEmSJEmCP27btm3btu8/AAAAAAAAAAAAAAAAAADwPwAAAAAAAPA/AAAAAAAAAAAcx3Ecx3HsPxzHcRzHcbw/AAAAAAAAAAAAAAAAAADwPwAAAAAAAPA/AAAAAAAAAAAAAAAAAADoPwAAAAAAANA/exSuR+F6pD+4HoXrUbjuPwAAAAAAAAAAAAAAAAAA8D8AAAAAAADwPwAAAAAAAAAAAAAAAAAA8D8AAAAAAAAAAJWGAAAAAAAAAHViaBxoHXViaAopgZR9lChoDWgOaA9oEGgRSwpoEksCaBNLAWgURwAAAAAAAAAAaBVoJ2gWTmgXSjQKARloGEcAAAAAAAAAAGgZTmgaRwAAAAAAAAAAaBtOaEBLDGhCSwFoQ2grKYGUfZQoaC5oMWgySwKFlGg0aDVoNmhYaD6IaD9LEHViEP////////////////////8AAAAAAAAAAAAAAAAAAPA/lUIAAAAAAAAAaExoXGhJQwgCAAAAAAAAAJSGlFKUaGBLA2hhaGRLDGgrKYGUfZQoaC5oMWgySwGFlGg0aDVoNmhJaD6IaD9LEHViBP////8CAAAAAAAAAJU2AAAAAAAAAEsBh5RSlH2UKGgRSwJoa0sFaGxoKymBlH2UKGguaDFoMksFhZRoNGg1aDZocmg+iGg/SxB1Ygj//////////wEAAAAAAAAABAAAAAAAAAACAAAAAAAAAAAAALAaRDNAsILgUCHV3z+cAAAAAAAAAAAAAAAAYG1AAQAAAAAAAAACAAAAAAAAAAMAAAAAAAAABAAAAAAAAAAAAABQvBs/QAAAAAAAgJ8/VgAAAAAAAAAAAAAAAABgQAEAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAFUAAAAAAAAAAAAAAACAX0AAAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAABAAAAAAAAAAAAAAAAAABAAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAARgAAAAAAAAAAAAAAAMBaQAAAAAAAAAAAlSkAAAAAAAAAaI5oKymBlH2UKGguaDFoMksFSwFLAoeUaDRoNWg2aFhoPohoP0sQdWIN/////////////////6osxSFjr90/q2kdb04o4T8AAAAAAACQPwAAAAAAgO8/AAAAAAAAAAAAAAAAAADwPwAAAAAAAPA/AAAAAAAAAAAAAAAAAADwPwAAAAAAAAAAlYYAAAAAAAAAdWJoHGgddWJoCimBlH2UKGgNaA5oD2gQaBFLCmgSSwJoE0sBaBRHAAAAAAAAAABoFWgnaBZOaBdKgdsbO2gYRwAAAAAAAAAAaBlOaBpHAAAAAAAAAABoG05oQEsMaEJLAWhDaCspgZR9lChoLmgxaDJLAoWUaDRoNWg2aFhoPohoP0sQdWIQ/////////////////////wAAAAAAAAAAAAAAAAAA8D+VQgAAAAAAAABoTGhcaElDCAIAAAAAAAAAlIaUUpRoYEsDaGFoZEsMaCspgZR9lChoLmgxaDJLAYWUaDRoNWg2aEloPohoP0sQdWIE/////wIAAAAAAAAAlTYAAAAAAAAASwGHlFKUfZQoaBFLBGhrSw1obGgrKYGUfZQoaC5oMWgySw2FlGg0aDVoNmhyaD6IaD9LEHViCP//////////AQAAAAAAAAAEAAAAAAAAAAQAAAAAAAAAAAAAsGf7MUBy5lB03JPfP48AAAAAAAAAAAAAAABgbUABAAAAAAAAAAIAAAAAAAAAAwAAAAAAAAACAAAAAAAAAAAAAMB/nTRA7shrgLGp0z9cAAAAAAAAAAAAAAAAIGNAAQAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAASQAAAAAAAAAAAAAAAABfQAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAABMAAAAAAAAAAAAAAAAAPUAAAAAAAAAAAAUAAAAAAAAACAAAAAAAAAAIAAAAAAAAAAAAAJBws9o/xLQNRvT8wz8zAAAAAAAAAAAAAAAAgFRAAAAAAAAAAAAGAAAAAAAAAAcAAAAAAAAACQAAAAAAAAAAAABIbkoEQBzHcRzHcdw/AwAAAAAAAAAAAAAAAAAYQAEAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAIAAAAAAAAAAAAAAAAAEEAAAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAABAAAAAAAAAAAAAAAAAABAAAAAAAAAAAAJAAAAAAAAAAwAAAAAAAAAAgAAAAAAAAAAAADQ1twxQHCHGXypabM/MAAAAAAAAAAAAAAAAABTQAAAAAAAAAAACgAAAAAAAAALAAAAAAAAAAoAAAAAAAAAAAAAgFbjxj8AAAAAAADYPwQAAAAAAAAAAAAAAAAAEEAAAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAABAAAAAAAAAAAAAAAAAPA/AAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAAwAAAAAAAAAAAAAAAAAIQAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAACwAAAAAAAAAAAAAAAAAUkAAAAAAAAAAAJUpAAAAAAAAAGiOaCspgZR9lChoLmgxaDJLDUsBSwKHlGg0aDVoNmhYaD6IaD9LEHViDf////////////////+k+wufylLcPy4CerCa1uE/mO1CmO1CyD+aRO+ZRO/pPwAAAAAAAAAAAAAAAAAA8D8AAAAAAADwPwAAAAAAAAAARe1K1K5E7T/blahdidq1P1VVVVVVVdU/VVVVVVVV5T8AAAAAAAAAAAAAAAAAAPA/AAAAAAAA8D8AAAAAAAAAAMprKK+hvO4/XkN5DeU1pD8AAAAAAADQPwAAAAAAAOg/AAAAAAAA8D8AAAAAAAAAAAAAAAAAAAAAAAAAAAAA8D8AAAAAAADwPwAAAAAAAAAAlYYAAAAAAAAAdWJoHGgddWJoCimBlH2UKGgNaA5oD2gQaBFLCmgSSwJoE0sBaBRHAAAAAAAAAABoFWgnaBZOaBdKU+UpL2gYRwAAAAAAAAAAaBlOaBpHAAAAAAAAAABoG05oQEsMaEJLAWhDaCspgZR9lChoLmgxaDJLAoWUaDRoNWg2aFhoPohoP0sQdWIQ/////////////////////wAAAAAAAAAAAAAAAAAA8D+VQgAAAAAAAABoTGhcaElDCAIAAAAAAAAAlIaUUpRoYEsDaGFoZEsMaCspgZR9lChoLmgxaDJLAYWUaDRoNWg2aEloPohoP0sQdWIE/////wIAAAAAAAAAlTYAAAAAAAAASwGHlFKUfZQoaBFLBWhrSxNobGgrKYGUfZQoaC5oMWgySxOFlGg0aDVoNmhyaD6IaD9LEHViCP//////////AQAAAAAAAAAMAAAAAAAAAAgAAAAAAAAAAAAAwPIV5z+wguBQIdXfP5YAAAAAAAAAAAAAAABgbUABAAAAAAAAAAIAAAAAAAAABQAAAAAAAAAJAAAAAAAAAAAAAJBwMwhAApSTrgme2z9OAAAAAAAAAAAAAAAAwF9AAQAAAAAAAAADAAAAAAAAAAQAAAAAAAAAAgAAAAAAAAAAAABQma8/QACm8k44F5g/NQAAAAAAAAAAAAAAAABVQAEAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAADQAAAAAAAAAAAAAAADAVEAAAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAABAAAAAAAAAAAAAAAAAPA/AAAAAAAAAAAGAAAAAAAAAAcAAAAAAAAACwAAAAAAAAAAAAC4N6IwQAyyyohEmcU/GQAAAAAAAAAAAAAAAIBFQAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAEAAAAAAAAAAAAAAAAACEAAAAAAAAAAAAgAAAAAAAAACQAAAAAAAAAHAAAAAAAAAAAAABBYORhA8Chcj8L1qD8YAAAAAAAAAAAAAAAAAERAAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAADAAAAAAAAAAAAAAAAAA1QAAAAAAAAAAACgAAAAAAAAALAAAAAAAAAAIAAAAAAAAAAAAAuO7HLUCIffcrcoe5PwwAAAAAAAAAAAAAAAAAM0AAAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAABAAAAAAAAAAAAAAAAAPA/AAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAACwAAAAAAAAAAAAAAAAAyQAAAAAAAAAAADQAAAAAAAAAQAAAAAAAAAAUAAAAAAAAAAAAAoCJ58T8qA0+35ofdP0gAAAAAAAAAAAAAAAAAW0ABAAAAAAAAAA4AAAAAAAAADwAAAAAAAAACAAAAAAAAAAAAAOhnzTFAdrwdhZ1h0D81AAAAAAAAAAAAAAAAQFJAAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAACQAAAAAAAAAAAAAAAAAmQAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAACwAAAAAAAAAAAAAAAAAT0AAAAAAAAAAABEAAAAAAAAAEgAAAAAAAAADAAAAAAAAAAAAAGBmNS1AehSuR+F61D8TAAAAAAAAAAAAAAAAgEFAAQAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAADwAAAAAAAAAAAAAAAAA8QAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAQAAAAAAAAAAAAAAAAAHEAAAAAAAAAAAJUpAAAAAAAAAGiOaCspgZR9lChoLmgxaDJLE0sBSwKHlGg0aDVoNmhYaD6IaD9LEHViDf////////////////+qLMUhY6/dP6tpHW9OKOE/CoVCoVAo1D97vV6v1+vlPxiGYRiGYYg/6Hme53me7z8AAAAAAAAAAAAAAAAAAPA/AAAAAAAA8D8AAAAAAAAAAEFf0Bf0Be0/9AV9QV/Qtz8AAAAAAAAAAAAAAAAAAPA/MzMzMzMz7z+amZmZmZmZPwAAAAAAAPA/AAAAAAAAAAAN5TWU11DuPyivobyG8qo/AAAAAAAAAAAAAAAAAADwPwAAAAAAAPA/AAAAAAAAAAAcx3Ecx3HkP8dxHMdxHNc/2bJly5Yt6z+aNGnSpEnDPwAAAAAAAAAAAAAAAAAA8D8AAAAAAADwPwAAAAAAAAAAmpmZmZmZyT+amZmZmZnpPwAAAAAAAAAAAAAAAAAA8D8AAAAAAADwPwAAAAAAAAAAlYYAAAAAAAAAdWJoHGgddWJoCimBlH2UKGgNaA5oD2gQaBFLCmgSSwJoE0sBaBRHAAAAAAAAAABoFWgnaBZOaBdKW9izPWgYRwAAAAAAAAAAaBlOaBpHAAAAAAAAAABoG05oQEsMaEJLAWhDaCspgZR9lChoLmgxaDJLAoWUaDRoNWg2aFhoPohoP0sQdWIQ/////////////////////wAAAAAAAAAAAAAAAAAA8D+VQgAAAAAAAABoTGhcaElDCAIAAAAAAAAAlIaUUpRoYEsDaGFoZEsMaCspgZR9lChoLmgxaDJLAYWUaDRoNWg2aEloPohoP0sQdWIE/////wIAAAAAAAAAlTYAAAAAAAAASwGHlFKUfZQoaBFLBWhrSw9obGgrKYGUfZQoaC5oMWgySw+FlGg0aDVoNmhyaD6IaD9LEHViCP//////////AQAAAAAAAAAMAAAAAAAAAAMAAAAAAAAAAAAAEFMNJkDmUs1TcnHfP5YAAAAAAAAAAAAAAABgbUABAAAAAAAAAAIAAAAAAAAABQAAAAAAAAAFAAAAAAAAAAAAAKBqg+E/1r/1ka5p0j9gAAAAAAAAAAAAAAAAYGNAAAAAAAAAAAADAAAAAAAAAAQAAAAAAAAAAgAAAAAAAAAAAABwWWAqQJKcGUOd094/HQAAAAAAAAAAAAAAAIBHQAEAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAABEAAAAAAAAAAAAAAAAAPEAAAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAAMAAAAAAAAAAAAAAAAADNAAAAAAAAAAAAGAAAAAAAAAAsAAAAAAAAABAAAAAAAAAAAAAAAX184QNw+la/sjsE/QwAAAAAAAAAAAAAAAABbQAEAAAAAAAAABwAAAAAAAAAKAAAAAAAAAAsAAAAAAAAAAAAA0J4GSEAAZl444PSsP0AAAAAAAAAAAAAAAADAWUAAAAAAAAAAAAgAAAAAAAAACQAAAAAAAAAAAAAAAAAAAAAAAAAAKpFArlP6x/YE0T8NAAAAAAAAAAAAAAAAADNAAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAAgAAAAAAAAAAAAAAAAAIQAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAsAAAAAAAAAAAAAAAAAMEAAAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAAzAAAAAAAAAAAAAAAAAFVAAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAAwAAAAAAAAAAAAAAAAAUQAAAAAAAAAAADQAAAAAAAAAOAAAAAAAAAAkAAAAAAAAAAAAA8PaXBUAAAAAAAAC+PzYAAAAAAAAAAAAAAAAAVEAAAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAADAAAAAAAAAAAAAAAAABRAAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAMwAAAAAAAAAAAAAAAMBSQAAAAAAAAAAAlSkAAAAAAAAAaI5oKymBlH2UKGguaDFoMksPSwFLAoeUaDRoNWg2aFhoPohoP0sQdWIN/////////////////wnowWpax9s//AufylIc4j9Mlr9k+UvGP20a0KYBbeo/Z6O+s1Hf2T9MriAmVxDjPwAAAAAAAAAAAAAAAAAA8D8AAAAAAADwPwAAAAAAAAAAaC+hvYT2sj8T2ktoL6HtP4T9VhtD050/FEgl52UR7z9eQ3kN5TXEPyivobyG8uo/AAAAAAAA8D8AAAAAAAAAAAAAAAAAAAAAAAAAAAAA8D8AAAAAAAAAAAAAAAAAAPA/AAAAAAAA8D8AAAAAAAAAAAAAAAAAAO4/AAAAAAAAsD8AAAAAAAAAAAAAAAAAAPA/AAAAAAAA8D8AAAAAAAAAAJWGAAAAAAAAAHViaBxoHXViaAopgZR9lChoDWgOaA9oEGgRSwpoEksCaBNLAWgURwAAAAAAAAAAaBVoJ2gWTmgXSm7VrXBoGEcAAAAAAAAAAGgZTmgaRwAAAAAAAAAAaBtOaEBLDGhCSwFoQ2grKYGUfZQoaC5oMWgySwKFlGg0aDVoNmhYaD6IaD9LEHViEP////////////////////8AAAAAAAAAAAAAAAAAAPA/lUIAAAAAAAAAaExoXGhJQwgCAAAAAAAAAJSGlFKUaGBLA2hhaGRLDGgrKYGUfZQoaC5oMWgySwGFlGg0aDVoNmhJaD6IaD9LEHViBP////8CAAAAAAAAAJU2AAAAAAAAAEsBh5RSlH2UKGgRSwRoa0sNaGxoKymBlH2UKGguaDFoMksNhZRoNGg1aDZocmg+iGg/SxB1Ygj//////////wEAAAAAAAAACAAAAAAAAAADAAAAAAAAAAAAALCrpCVAok4lEA3u3z+RAAAAAAAAAAAAAAAAYG1AAQAAAAAAAAACAAAAAAAAAAMAAAAAAAAACAAAAAAAAAAAAADgDWnSP1BOiaFUJ9A/VwAAAAAAAAAAAAAAAOBgQAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAEAAAAAAAAAAAAAAAAACEAAAAAAAAAAAAQAAAAAAAAABwAAAAAAAAACAAAAAAAAAAAAABDVszVAsM1V0z25zD9WAAAAAAAAAAAAAAAAgGBAAQAAAAAAAAAFAAAAAAAAAAYAAAAAAAAACwAAAAAAAAAAAAAAAAAaQEBt0dDCgJE/SgAAAAAAAAAAAAAAAABdQAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAEAAAAAAAAAAAAAAAAA8D8AAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAABJAAAAAAAAAAAAAAAAwFxAAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAADAAAAAAAAAAAAAAAAAAwQAAAAAAAAAAACQAAAAAAAAAMAAAAAAAAAAQAAAAAAAAAAAAAAGScMEBIUPwYc9fCPzoAAAAAAAAAAAAAAAAAWUAAAAAAAAAAAAoAAAAAAAAACwAAAAAAAAAAAAAAAAAAAAAAAAAAYpFAWKQMPN2a3z8NAAAAAAAAAAAAAAAAADJAAQAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAACAAAAAAAAAAAAAAAAAAkQAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAUAAAAAAAAAAAAAAAAAIEAAAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAAtAAAAAAAAAAAAAAAAgFRAAAAAAAAAAACVKQAAAAAAAABojmgrKYGUfZQoaC5oMWgySw1LAUsCh5RoNGg1aDZoWGg+iGg/SxB1Yg3/////////////////FEo0cIuA3j/22uVHur/gP2gvob2E9sI/JrSX0F5C6z8AAAAAAADwPwAAAAAAAAAAfPDBBx98wD/hgw8++ODrP5Z7GmG5p4E/EpZ7GmG57z8AAAAAAADwPwAAAAAAAAAAAAAAAAAAAAAAAAAAAADwPwAAAAAAAPA/AAAAAAAAAABxPQrXo3DtP3sUrkfherQ/chzHcRzH4T8cx3Ecx3HcPwAAAAAAAPA/AAAAAAAAAAAAAAAAAAAAAAAAAAAAAPA/AAAAAAAA8D8AAAAAAAAAAJWGAAAAAAAAAHViaBxoHXViaAopgZR9lChoDWgOaA9oEGgRSwpoEksCaBNLAWgURwAAAAAAAAAAaBVoJ2gWTmgXSrtb6i5oGEcAAAAAAAAAAGgZTmgaRwAAAAAAAAAAaBtOaEBLDGhCSwFoQ2grKYGUfZQoaC5oMWgySwKFlGg0aDVoNmhYaD6IaD9LEHViEP////////////////////8AAAAAAAAAAAAAAAAAAPA/lUIAAAAAAAAAaExoXGhJQwgCAAAAAAAAAJSGlFKUaGBLA2hhaGRLDGgrKYGUfZQoaC5oMWgySwGFlGg0aDVoNmhJaD6IaD9LEHViBP////8CAAAAAAAAAJU2AAAAAAAAAEsBh5RSlH2UKGgRSwRoa0sPaGxoKymBlH2UKGguaDFoMksPhZRoNGg1aDZocmg+iGg/SxB1Ygj//////////wEAAAAAAAAACgAAAAAAAAAEAAAAAAAAAAAAALBn+zFAok4lEA3u3z+PAAAAAAAAAAAAAAAAYG1AAQAAAAAAAAACAAAAAAAAAAcAAAAAAAAACQAAAAAAAAAAAABwVXYIQLrVb2ji59U/WgAAAAAAAAAAAAAAAEBiQAEAAAAAAAAAAwAAAAAAAAAGAAAAAAAAAAQAAAAAAAAAAAAAQHeSJkCglRoSmc2hP0YAAAAAAAAAAAAAAABAXEAAAAAAAAAAAAQAAAAAAAAABQAAAAAAAAAJAAAAAAAAAAAAAED2vQZA3D6Vr+yOwT8RAAAAAAAAAAAAAAAAADtAAQAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAEAAAAAAAAAAAAAAAAAA5QAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAEAAAAAAAAAAAAAAAAAAEAAAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAA1AAAAAAAAAAAAAAAAgFVAAAAAAAAAAAAIAAAAAAAAAAkAAAAAAAAABwAAAAAAAAAAAACggEY4QLRD4MYyKMU/FAAAAAAAAAAAAAAAAIBAQAEAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAABEAAAAAAAAAAAAAAAAAPkAAAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAADAAAAAAAAAAAAAAAAAAhAAAAAAAAAAAALAAAAAAAAAA4AAAAAAAAAAgAAAAAAAAAAAADwWyM5QMSFJecQRcc/NQAAAAAAAAAAAAAAAEBWQAAAAAAAAAAADAAAAAAAAAANAAAAAAAAAAoAAAAAAAAAAAAA0DpyHkAAAAAAAADYPwgAAAAAAAAAAAAAAAAAKEABAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAAFAAAAAAAAAAAAAAAAACJAAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAAwAAAAAAAAAAAAAAAAAIQAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAC0AAAAAAAAAAAAAAABAU0AAAAAAAAAAAJUpAAAAAAAAAGiOaCspgZR9lChoLmgxaDJLD0sBSwKHlGg0aDVoNmhYaD6IaD9LEHViDf////////////////8USjRwi4DeP/ba5Ue6v+A/4MCBAwcOzD/Ijx8/fvzoP3j7IYG3H5I/JPD2QwJv7z9oL6G9hPayPxPaS2gvoe0/AAAAAAAAAAAAAAAAAADwPwAAAAAAAPA/AAAAAAAAAAAAAAAAAAAAAAAAAAAAAPA/F1100UUX7T9GF1100UW3PwAAAAAAAPA/AAAAAAAAAAAAAAAAAAAAAAAAAAAAAPA/zGEOc5jD7D+e8YxnPOO5PwAAAAAAANA/AAAAAAAA6D8AAAAAAAAAAAAAAAAAAPA/AAAAAAAA8D8AAAAAAAAAAAAAAAAAAPA/AAAAAAAAAACVhgAAAAAAAAB1YmgcaB11YmgKKYGUfZQoaA1oDmgPaBBoEUsKaBJLAmgTSwFoFEcAAAAAAAAAAGgVaCdoFk5oF0rG5T0faBhHAAAAAAAAAABoGU5oGkcAAAAAAAAAAGgbTmhASwxoQksBaENoKymBlH2UKGguaDFoMksChZRoNGg1aDZoWGg+iGg/SxB1YhD/////////////////////AAAAAAAAAAAAAAAAAADwP5VCAAAAAAAAAGhMaFxoSUMIAgAAAAAAAACUhpRSlGhgSwNoYWhkSwxoKymBlH2UKGguaDFoMksBhZRoNGg1aDZoSWg+iGg/SxB1YgT/////AgAAAAAAAACVNgAAAAAAAABLAYeUUpR9lChoEUsGaGtLD2hsaCspgZR9lChoLmgxaDJLD4WUaDRoNWg2aHJoPohoP0sQdWII//////////8BAAAAAAAAAAQAAAAAAAAACQAAAAAAAAAAAAAgiasGQLgehetRuN4/kgAAAAAAAAAAAAAAAGBtQAAAAAAAAAAAAgAAAAAAAAADAAAAAAAAAAoAAAAAAAAAAAAA4JnF1T+g2x9kqOyQP0gAAAAAAAAAAAAAAAAAXkAAAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAABAAAAAAAAAAAAAAAAAPA/AAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAARwAAAAAAAAAAAAAAAMBdQAAAAAAAAAAABQAAAAAAAAAOAAAAAAAAAAcAAAAAAAAAAAAAAG8BOECGdo1UcM3TP0oAAAAAAAAAAAAAAADAXEABAAAAAAAAAAYAAAAAAAAABwAAAAAAAAADAAAAAAAAAAAAAPAuzAlAtDf4wmSqwD9DAAAAAAAAAAAAAAAAAFlAAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAAgAAAAAAAAAAAAAAAAAUQAAAAAAAAAAACAAAAAAAAAANAAAAAAAAAAkAAAAAAAAAAAAAUOc/DEAAcg2mohqlP0EAAAAAAAAAAAAAAADAV0ABAAAAAAAAAAkAAAAAAAAADAAAAAAAAAAKAAAAAAAAAAAAAGATTQ9A4LDKSzKOlT9AAAAAAAAAAAAAAAAAgFdAAAAAAAAAAAAKAAAAAAAAAAsAAAAAAAAAAgAAAAAAAAAAAAAIz24xQIBYpAw83bo/DgAAAAAAAAAAAAAAAAAyQAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAEAAAAAAAAAAAAAAAAA8D8AAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAANAAAAAAAAAAAAAAAAADFAAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAMgAAAAAAAAAAAAAAAABTQAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAEAAAAAAAAAAAAAAAAA8D8AAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAAHAAAAAAAAAAAAAAAAAC5AAAAAAAAAAACVKQAAAAAAAABojmgrKYGUfZQoaC5oMWgySw9LAUsCh5RoNGg1aDZoWGg+iGg/SxB1Yg3/////////////////mpmZmZmZ2T8zMzMzMzPjPxEREREREYE/vLu7u7u77z8AAAAAAADwPwAAAAAAAAAAAAAAAAAAAAAAAAAAAADwP54jULTV4Ok/iHG/Lql8yD/D9Shcj8LtP+xRuB6F67E/AAAAAAAAAAAAAAAAAADwPzn1e26JU+8/7ViBMNKOlT+/s1Hf2ajvP1cQkyuIyYU/juM4juM47j8cx3Ecx3GsPwAAAAAAAAAAAAAAAAAA8D8AAAAAAADwPwAAAAAAAAAAAAAAAAAA8D8AAAAAAAAAAAAAAAAAAAAAAAAAAAAA8D8AAAAAAAAAAAAAAAAAAPA/lYYAAAAAAAAAdWJoHGgddWJoCimBlH2UKGgNaA5oD2gQaBFLCmgSSwJoE0sBaBRHAAAAAAAAAABoFWgnaBZOaBdKq70oHGgYRwAAAAAAAAAAaBlOaBpHAAAAAAAAAABoG05oQEsMaEJLAWhDaCspgZR9lChoLmgxaDJLAoWUaDRoNWg2aFhoPohoP0sQdWIQ/////////////////////wAAAAAAAAAAAAAAAAAA8D+VQgAAAAAAAABoTGhcaElDCAIAAAAAAAAAlIaUUpRoYEsDaGFoZEsMaCspgZR9lChoLmgxaDJLAYWUaDRoNWg2aEloPohoP0sQdWIE/////wIAAAAAAAAAlTYAAAAAAAAASwGHlFKUfZQoaBFLBWhrSxlobGgrKYGUfZQoaC5oMWgySxmFlGg0aDVoNmhyaD6IaD9LEHViCP//////////AQAAAAAAAAAOAAAAAAAAAAkAAAAAAAAAAAAAMNNpB0COW6oCSUrfP5IAAAAAAAAAAAAAAABgbUABAAAAAAAAAAIAAAAAAAAACQAAAAAAAAAEAAAAAAAAAAAAAGDvqDRAAHFQk5hCpz9PAAAAAAAAAAAAAAAAIGBAAQAAAAAAAAADAAAAAAAAAAQAAAAAAAAAAQAAAAAAAAAAAABAsppOQMD1ne/9H5A/TAAAAAAAAAAAAAAAAIBfQAEAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAADwAAAAAAAAAAAAAAAAAWUAAAAAAAAAAAAUAAAAAAAAACAAAAAAAAAAIAAAAAAAAAAAAAPB+9dw/IKXbV1bvsj8QAAAAAAAAAAAAAAAAADpAAAAAAAAAAAAGAAAAAAAAAAcAAAAAAAAAAAAAAAAAAAAAAAAAAMyMQAAAAAAAAOA/AgAAAAAAAAAAAAAAAAAAQAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAEAAAAAAAAAAAAAAAAA8D8AAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAABAAAAAAAAAAAAAAAAAPA/AAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAADgAAAAAAAAAAAAAAAAA4QAAAAAAAAAAACgAAAAAAAAALAAAAAAAAAAsAAAAAAAAAAAAAwCFANEAcx3Ecx3HcPwMAAAAAAAAAAAAAAAAACEAAAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAABAAAAAAAAAAAAAAAAAPA/AAAAAAAAAAAMAAAAAAAAAA0AAAAAAAAACwAAAAAAAAAAAAAAnNhJQAAAAAAAAOA/AgAAAAAAAAAAAAAAAAAAQAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAEAAAAAAAAAAAAAAAAA8D8AAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAABAAAAAAAAAAAAAAAAAPA/AAAAAAAAAAAPAAAAAAAAABYAAAAAAAAACgAAAAAAAAAAAACguWETQLCoLSPu48M/QwAAAAAAAAAAAAAAAIBaQAAAAAAAAAAAEAAAAAAAAAATAAAAAAAAAAgAAAAAAAAAAAAA8HAe5T+kDDzdmh/WPxYAAAAAAAAAAAAAAAAAQkAAAAAAAAAAABEAAAAAAAAAEgAAAAAAAAABAAAAAAAAAAAAADD+7ktAyHEcx3Ec3z8IAAAAAAAAAAAAAAAAAChAAQAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAABQAAAAAAAAAAAAAAAAAcQAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAMAAAAAAAAAAAAAAAAAFEAAAAAAAAAAABQAAAAAAAAAFQAAAAAAAAACAAAAAAAAAAAAAEDj7ytAIMdxHMdxtD8OAAAAAAAAAAAAAAAAADhAAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAAQAAAAAAAAAAAAAAAADwPwAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAA0AAAAAAAAAAAAAAAAAN0AAAAAAAAAAABcAAAAAAAAAGAAAAAAAAAACAAAAAAAAAAAAACA4ui9AYOPAvdTWnD8tAAAAAAAAAAAAAAAAgFFAAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAAQAAAAAAAAAAAAAAAADwPwAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAACwAAAAAAAAAAAAAAABAUUAAAAAAAAAAAJUpAAAAAAAAAGiOaCspgZR9lChoLmgxaDJLGUsBSwKHlGg0aDVoNmhYaD6IaD9LEHViDf////////////////9t1Hc26jvbP8oVxOQKYuI/9AV9QV/Qlz/QF/QFfUHvPxAEQRAEQYA/8Pu+7/u+7z8AAAAAAAAAAAAAAAAAAPA/FDuxEzuxoz9P7MRO7MTuPwAAAAAAAOA/AAAAAAAA4D8AAAAAAAAAAAAAAAAAAPA/AAAAAAAA8D8AAAAAAAAAAAAAAAAAAAAAAAAAAAAA8D9VVVVVVVXlP1VVVVVVVdU/AAAAAAAA8D8AAAAAAAAAAAAAAAAAAOA/AAAAAAAA4D8AAAAAAAAAAAAAAAAAAPA/AAAAAAAA8D8AAAAAAAAAAAXjrexzSO0/2eeQmmC8tT85juM4juPoPxzHcRzHccw/q6qqqqqq2j+rqqqqqqriPwAAAAAAAAAAAAAAAAAA8D8AAAAAAADwPwAAAAAAAAAAq6qqqqqq7j9VVVVVVVWlPwAAAAAAAAAAAAAAAAAA8D8AAAAAAADwPwAAAAAAAAAAsPiKr/iK7z8d1EEd1EGNPwAAAAAAAAAAAAAAAAAA8D8AAAAAAADwPwAAAAAAAAAAlYYAAAAAAAAAdWJoHGgddWJoCimBlH2UKGgNaA5oD2gQaBFLCmgSSwJoE0sBaBRHAAAAAAAAAABoFWgnaBZOaBdK/OnDfmgYRwAAAAAAAAAAaBlOaBpHAAAAAAAAAABoG05oQEsMaEJLAWhDaCspgZR9lChoLmgxaDJLAoWUaDRoNWg2aFhoPohoP0sQdWIQ/////////////////////wAAAAAAAAAAAAAAAAAA8D+VQgAAAAAAAABoTGhcaElDCAIAAAAAAAAAlIaUUpRoYEsDaGFoZEsMaCspgZR9lChoLmgxaDJLAYWUaDRoNWg2aEloPohoP0sQdWIE/////wIAAAAAAAAAlTYAAAAAAAAASwGHlFKUfZQoaBFLB2hrSyVobGgrKYGUfZQoaC5oMWgySyWFlGg0aDVoNmhyaD6IaD9LEHViCP//////////AQAAAAAAAAAiAAAAAAAAAAcAAAAAAAAAAAAAUNGhN0Au74s9u/jfP5MAAAAAAAAAAAAAAABgbUABAAAAAAAAAAIAAAAAAAAABwAAAAAAAAAIAAAAAAAAAAAAAGAXoOM/7ut+hL/I3z9/AAAAAAAAAAAAAAAA4GlAAAAAAAAAAAADAAAAAAAAAAYAAAAAAAAAAgAAAAAAAAAAAABQEzM4QPrQWB8a69s/NAAAAAAAAAAAAAAAAABVQAEAAAAAAAAABAAAAAAAAAAFAAAAAAAAAAAAAAAAAAAAAAAAAAASmUAAX4hAzFmhPyQAAAAAAAAAAAAAAAAATUABAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAAjAAAAAAAAAAAAAAAAgExAAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAAQAAAAAAAAAAAAAAAADwPwAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAABAAAAAAAAAAAAAAAAAAOkAAAAAAAAAAAAgAAAAAAAAAEwAAAAAAAAAKAAAAAAAAAAAAADAa6QRAMP4izOBT2z9LAAAAAAAAAAAAAAAAwF5AAAAAAAAAAAAJAAAAAAAAAAwAAAAAAAAABwAAAAAAAAAAAACQmVkEQNC0PqKTQ9I/EQAAAAAAAAAAAAAAAAA9QAAAAAAAAAAACgAAAAAAAAALAAAAAAAAAAQAAAAAAAAAAAAAcPv3M0AAAAAAAADgPwQAAAAAAAAAAAAAAAAAGEAAAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAACAAAAAAAAAAAAAAAAAAhAAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAAgAAAAAAAAAAAAAAAAAIQAAAAAAAAAAADQAAAAAAAAAQAAAAAAAAAAEAAAAAAAAAAAAAILtwS0CogtJ9PFPEPw0AAAAAAAAAAAAAAAAAN0ABAAAAAAAAAA4AAAAAAAAADwAAAAAAAAAEAAAAAAAAAAAAAHCi5z1A0AWm8k44tz8LAAAAAAAAAAAAAAAAADVAAQAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAACgAAAAAAAAAAAAAAAAA0QAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAEAAAAAAAAAAAAAAAAA8D8AAAAAAAAAABEAAAAAAAAAEgAAAAAAAAAKAAAAAAAAAAAAABBmqfs/AAAAAAAA4D8CAAAAAAAAAAAAAAAAAABAAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAAQAAAAAAAAAAAAAAAADwPwAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAEAAAAAAAAAAAAAAAAA8D8AAAAAAAAAABQAAAAAAAAAFwAAAAAAAAAHAAAAAAAAAAAAAOinRgBAghzKMHs50D86AAAAAAAAAAAAAAAAgFdAAAAAAAAAAAAVAAAAAAAAABYAAAAAAAAACgAAAAAAAAAAAADAu6IVQAAAAAAAANg/AgAAAAAAAAAAAAAAAAAQQAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAEAAAAAAAAAAAAAAAAA8D8AAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAABAAAAAAAAAAAAAAAAAAhAAAAAAAAAAAAYAAAAAAAAAB0AAAAAAAAAAwAAAAAAAAAAAADAPh4fQCxzSQP2dss/OAAAAAAAAAAAAAAAAIBWQAAAAAAAAAAAGQAAAAAAAAAcAAAAAAAAAAEAAAAAAAAAAAAA0KMQSkDYh8b60FjPPwcAAAAAAAAAAAAAAAAAHEAAAAAAAAAAABoAAAAAAAAAGwAAAAAAAAAJAAAAAAAAAAAAAMCq1AdAAAAAAAAA4D8CAAAAAAAAAAAAAAAAAABAAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAAQAAAAAAAAAAAAAAAADwPwAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAEAAAAAAAAAAAAAAAAA8D8AAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAAFAAAAAAAAAAAAAAAAABRAAAAAAAAAAAAeAAAAAAAAAB8AAAAAAAAACAAAAAAAAAAAAABggMz4PyAsVSw//Lw/MQAAAAAAAAAAAAAAAMBUQAEAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAACEAAAAAAAAAAAAAAACAS0AAAAAAAAAAACAAAAAAAAAAIQAAAAAAAAACAAAAAAAAAAAAANBeyjVAsj401ofG0j8QAAAAAAAAAAAAAAAAADxAAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAABAAAAAAAAAAAAAAAAAAUQAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAwAAAAAAAAAAAAAAAAAN0AAAAAAAAAAACMAAAAAAAAAJAAAAAAAAAADAAAAAAAAAAAAAOBiYilAQDTWh8b6wD8UAAAAAAAAAAAAAAAAADxAAQAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAEwAAAAAAAAAAAAAAAAA6QAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAEAAAAAAAAAAAAAAAAAAEAAAAAAAAAAAJUpAAAAAAAAAGiOaCspgZR9lChoLmgxaDJLJUsBSwKHlGg0aDVoNmhYaD6IaD9LEHViDf////////////////+vXX6k+wvfPyjRwC0CeuA/ajbs72JQ4T8rkycgOl/dPyVJkiRJktQ/btu2bdu25T+WexphuaeRPyMs9zTCcu8/AAAAAAAAAAAAAAAAAADwPwAAAAAAAPA/AAAAAAAAAAAAAAAAAADwPwAAAAAAAAAAHTbSYSMd5j/Gk1s8ucXTP3waYbmnEcY/YbmnEZZ76j8AAAAAAADgPwAAAAAAAOA/AAAAAAAAAAAAAAAAAADwPwAAAAAAAPA/AAAAAAAAAABkIQtZyEK2P9Ob3vSmN+0/GIZhGIZhqD+e53me53nuPwAAAAAAAAAAAAAAAAAA8D8AAAAAAADwPwAAAAAAAAAAAAAAAAAA4D8AAAAAAADgPwAAAAAAAAAAAAAAAAAA8D8AAAAAAADwPwAAAAAAAAAAbdR3Nuo76z9MriAmVxDDPwAAAAAAANA/AAAAAAAA6D8AAAAAAADwPwAAAAAAAAAAAAAAAAAAAAAAAAAAAADwP2zBFmzBFuw/n/RJn/RJvz+SJEmSJEnCP9u2bdu2bes/AAAAAAAA4D8AAAAAAADgPwAAAAAAAAAAAAAAAAAA8D8AAAAAAADwPwAAAAAAAAAAAAAAAAAAAAAAAAAAAADwP/eQy4qBEu4/lPBGU+fXrj8AAAAAAADwPwAAAAAAAAAAkiRJkiRJ6j+3bdu2bdvGPwAAAAAAAAAAAAAAAAAA8D8AAAAAAADwPwAAAAAAAAAAkiRJkiRJsj9u27Zt27btPwAAAAAAAAAAAAAAAAAA8D8AAAAAAADwPwAAAAAAAAAAlYYAAAAAAAAAdWJoHGgddWJoCimBlH2UKGgNaA5oD2gQaBFLCmgSSwJoE0sBaBRHAAAAAAAAAABoFWgnaBZOaBdKB0NMVWgYRwAAAAAAAAAAaBlOaBpHAAAAAAAAAABoG05oQEsMaEJLAWhDaCspgZR9lChoLmgxaDJLAoWUaDRoNWg2aFhoPohoP0sQdWIQ/////////////////////wAAAAAAAAAAAAAAAAAA8D+VQgAAAAAAAABoTGhcaElDCAIAAAAAAAAAlIaUUpRoYEsDaGFoZEsMaCspgZR9lChoLmgxaDJLAYWUaDRoNWg2aEloPohoP0sQdWIE/////wIAAAAAAAAAlTYAAAAAAAAASwGHlFKUfZQoaBFLBWhrSxNobGgrKYGUfZQoaC5oMWgySxOFlGg0aDVoNmhyaD6IaD9LEHViCP//////////AQAAAAAAAAAIAAAAAAAAAAUAAAAAAAAAAAAA8NB55z+OW6oCSUrfP5MAAAAAAAAAAAAAAABgbUABAAAAAAAAAAIAAAAAAAAABwAAAAAAAAACAAAAAAAAAAAAALBaADNA/MZzfed73z9OAAAAAAAAAAAAAAAAgF9AAAAAAAAAAAADAAAAAAAAAAQAAAAAAAAAAgAAAAAAAAAAAADwWkcrQIBorA+N9aE/HQAAAAAAAAAAAAAAAABMQAEAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAABgAAAAAAAAAAAAAAACASEAAAAAAAAAAAAUAAAAAAAAABgAAAAAAAAAKAAAAAAAAAAAAAGiixyFA2IfG+tBYzz8FAAAAAAAAAAAAAAAAABxAAQAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAABAAAAAAAAAAAAAAAAAAYQAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAEAAAAAAAAAAAAAAAAA8D8AAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAAxAAAAAAAAAAAAAAAAgFFAAAAAAAAAAAAJAAAAAAAAABAAAAAAAAAACgAAAAAAAAAAAACAcGcQQH61MXWZ/tg/RQAAAAAAAAAAAAAAAEBbQAEAAAAAAAAACgAAAAAAAAALAAAAAAAAAAkAAAAAAAAAAAAAQChHB0DgS02bXRzIPykAAAAAAAAAAAAAAACATEABAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAAhAAAAAAAAAAAAAAAAgEdAAAAAAAAAAAAMAAAAAAAAAA0AAAAAAAAABQAAAAAAAAAAAACQl6jtP7gehetRuN4/CAAAAAAAAAAAAAAAAAAkQAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAIAAAAAAAAAAAAAAAAACEAAAAAAAAAAAA4AAAAAAAAADwAAAAAAAAADAAAAAAAAAAAAAJCPFx5A2IfG+tBYzz8GAAAAAAAAAAAAAAAAABxAAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAAQAAAAAAAAAAAAAAAADwPwAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAUAAAAAAAAAAAAAAAAAGEAAAAAAAAAAABEAAAAAAAAAEgAAAAAAAAADAAAAAAAAAAAAAGBHQCVApttXVu+S3z8cAAAAAAAAAAAAAAAAAEpAAQAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAEQAAAAAAAAAAAAAAAAA9QAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAsAAAAAAAAAAAAAAAAAN0AAAAAAAAAAAJUpAAAAAAAAAGiOaCspgZR9lChoLmgxaDJLE0sBSwKHlGg0aDVoNmhYaD6IaD9LEHViDf////////////////9t1Hc26jvbP8oVxOQKYuI/giAIgiAI4j/8vu/7vu/bP5IkSZIkSZI/27Zt27Zt7z8AAAAAAAAAAAAAAAAAAPA/kiRJkiRJwj/btm3btm3rPwAAAAAAAAAAAAAAAAAA8D8AAAAAAADwPwAAAAAAAAAAAAAAAAAA8D8AAAAAAAAAAHEQPb4LB9E/yHfhIHp85z8or6G8hvK6PxvKayivoew/AAAAAAAAAAAAAAAAAADwPzMzMzMzM+M/mpmZmZmZ2T8AAAAAAAAAAAAAAAAAAPA/27Zt27Zt6z+SJEmSJEnCPwAAAAAAAAAAAAAAAAAA8D8AAAAAAADwPwAAAAAAAAAA7MRO7MRO3D+KndiJndjhPwAAAAAAAAAAAAAAAAAA8D8AAAAAAADwPwAAAAAAAAAAlYYAAAAAAAAAdWJoHGgddWJoCimBlH2UKGgNaA5oD2gQaBFLCmgSSwJoE0sBaBRHAAAAAAAAAABoFWgnaBZOaBdKrq/NCGgYRwAAAAAAAAAAaBlOaBpHAAAAAAAAAABoG05oQEsMaEJLAWhDaCspgZR9lChoLmgxaDJLAoWUaDRoNWg2aFhoPohoP0sQdWIQ/////////////////////wAAAAAAAAAAAAAAAAAA8D+VQgAAAAAAAABoTGhcaElDCAIAAAAAAAAAlIaUUpRoYEsDaGFoZEsMaCspgZR9lChoLmgxaDJLAYWUaDRoNWg2aEloPohoP0sQdWIE/////wIAAAAAAAAAlTYAAAAAAAAASwGHlFKUfZQoaBFLBGhrSxVobGgrKYGUfZQoaC5oMWgySxWFlGg0aDVoNmhyaD6IaD9LEHViCP//////////AQAAAAAAAAAOAAAAAAAAAAQAAAAAAAAAAAAA4IFrMUCwguBQIdXfP4sAAAAAAAAAAAAAAABgbUABAAAAAAAAAAIAAAAAAAAABwAAAAAAAAAEAAAAAAAAAAAAADDzkClABE+sbzkl0z9ZAAAAAAAAAAAAAAAAwGFAAQAAAAAAAAADAAAAAAAAAAQAAAAAAAAAAwAAAAAAAAAAAADg+JclQOB9+cZM8Zo/LQAAAAAAAAAAAAAAAMBSQAEAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAACoAAAAAAAAAAAAAAABAUUAAAAAAAAAAAAUAAAAAAAAABgAAAAAAAAAHAAAAAAAAAAAAALAKtilAchzHcRzH0T8DAAAAAAAAAAAAAAAAABhAAQAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAAgAAAAAAAAAAAAAAAAAUQAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAEAAAAAAAAAAAAAAAAA8D8AAAAAAAAAAAgAAAAAAAAACwAAAAAAAAABAAAAAAAAAAAAAMBHXEtAzhpaNJrw3T8sAAAAAAAAAAAAAAAAwFBAAQAAAAAAAAAJAAAAAAAAAAoAAAAAAAAAAgAAAAAAAAAAAABA2Tk5QIjLueptncI/GwAAAAAAAAAAAAAAAABDQAEAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAABkAAAAAAAAAAAAAAACAQUAAAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAACAAAAAAAAAAAAAAAAAAhAAAAAAAAAAAAMAAAAAAAAAA0AAAAAAAAAAgAAAAAAAAAAAAAItvg0QD6b8stScNc/EQAAAAAAAAAAAAAAAAA9QAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAYAAAAAAAAAAAAAAAAAHEAAAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAALAAAAAAAAAAAAAAAAADZAAAAAAAAAAAAPAAAAAAAAABIAAAAAAAAAAwAAAAAAAAAAAABwvfofQLzIcgonkcg/MgAAAAAAAAAAAAAAAEBXQAAAAAAAAAAAEAAAAAAAAAARAAAAAAAAAAUAAAAAAAAAAAAAwBrk1D8AAAAAAADMPwUAAAAAAAAAAAAAAAAAIEAAAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAABAAAAAAAAAAAAAAAAAPA/AAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAABAAAAAAAAAAAAAAAAAAcQAAAAAAAAAAAEwAAAAAAAAAUAAAAAAAAAAkAAAAAAAAAAAAAoJIpBUBA5IYpzG6xPy0AAAAAAAAAAAAAAABAVUAAAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAACAAAAAAAAAAAAAAAAAAhAAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAKwAAAAAAAAAAAAAAAIBUQAAAAAAAAAAAlSkAAAAAAAAAaI5oKymBlH2UKGguaDFoMksVSwFLAoeUaDRoNWg2aFhoPohoP0sQdWIN/////////////////6osxSFjr90/q2kdb04o4T/57VJPxm/HP4JEK2wOJOo/TxvotIFOiz+TXyz5xZLvPwAAAAAAAAAAAAAAAAAA8D9VVVVVVVXFP6uqqqqqquo/AAAAAAAAAAAAAAAAAADwPwAAAAAAAPA/AAAAAAAAAABJD1TObuHXP1z41ZhID+Q/XkN5DeU1tD+U11BeQ3ntPwAAAAAAAAAAAAAAAAAA8D8AAAAAAADwPwAAAAAAAAAA7mmE5Z5G6D9HWO5phOXOPwAAAAAAAAAAAAAAAAAA8D8AAAAAAADwPwAAAAAAAAAAjzzyyCOP7D+HG2644Ya7PwAAAAAAAMA/AAAAAAAA7D8AAAAAAADwPwAAAAAAAAAAAAAAAAAAAAAAAAAAAADwP9/e3t7e3u4/EhISEhISoj8AAAAAAAAAAAAAAAAAAPA/AAAAAAAA8D8AAAAAAAAAAJWGAAAAAAAAAHViaBxoHXViaAopgZR9lChoDWgOaA9oEGgRSwpoEksCaBNLAWgURwAAAAAAAAAAaBVoJ2gWTmgXSiKgYSxoGEcAAAAAAAAAAGgZTmgaRwAAAAAAAAAAaBtOaEBLDGhCSwFoQ2grKYGUfZQoaC5oMWgySwKFlGg0aDVoNmhYaD6IaD9LEHViEP////////////////////8AAAAAAAAAAAAAAAAAAPA/lUIAAAAAAAAAaExoXGhJQwgCAAAAAAAAAJSGlFKUaGBLA2hhaGRLDGgrKYGUfZQoaC5oMWgySwGFlGg0aDVoNmhJaD6IaD9LEHViBP////8CAAAAAAAAAJU2AAAAAAAAAEsBh5RSlH2UKGgRSwJoa0sFaGxoKymBlH2UKGguaDFoMksFhZRoNGg1aDZocmg+iGg/SxB1Ygj//////////wEAAAAAAAAABAAAAAAAAAACAAAAAAAAAAAAAECaIjhAag3LjaQG3z+ZAAAAAAAAAAAAAAAAYG1AAQAAAAAAAAACAAAAAAAAAAMAAAAAAAAABAAAAAAAAAAAAADQF+c8QPBK/BhUCKw/XAAAAAAAAAAAAAAAAMBhQAEAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAFkAAAAAAAAAAAAAAABAYUAAAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAADAAAAAAAAAAAAAAAAABBAAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAPQAAAAAAAAAAAAAAAEBXQAAAAAAAAAAAlSkAAAAAAAAAaI5oKymBlH2UKGguaDFoMksFSwFLAoeUaDRoNWg2aFhoPohoP0sQdWIN/////////////////wO3COjBato/fqT7C5/K4j8LmwOJVticPyjjt0s9Ge8/AAAAAAAAAAAAAAAAAADwPwAAAAAAAPA/AAAAAAAAAAAAAAAAAADwPwAAAAAAAAAAlYYAAAAAAAAAdWJoHGgddWJoCimBlH2UKGgNaA5oD2gQaBFLCmgSSwJoE0sBaBRHAAAAAAAAAABoFWgnaBZOaBdKzTjJaGgYRwAAAAAAAAAAaBlOaBpHAAAAAAAAAABoG05oQEsMaEJLAWhDaCspgZR9lChoLmgxaDJLAoWUaDRoNWg2aFhoPohoP0sQdWIQ/////////////////////wAAAAAAAAAAAAAAAAAA8D+VQgAAAAAAAABoTGhcaElDCAIAAAAAAAAAlIaUUpRoYEsDaGFoZEsMaCspgZR9lChoLmgxaDJLAYWUaDRoNWg2aEloPohoP0sQdWIE/////wIAAAAAAAAAlTYAAAAAAAAASwGHlFKUfZQoaBFLAmhrSwVobGgrKYGUfZQoaC5oMWgySwWFlGg0aDVoNmhyaD6IaD9LEHViCP//////////AQAAAAAAAAAEAAAAAAAAAAIAAAAAAAAAAAAAYJULNEBii+wM/PPfP5UAAAAAAAAAAAAAAABgbUABAAAAAAAAAAIAAAAAAAAAAwAAAAAAAAAEAAAAAAAAAAAAAODQED1AAAAAAADgtj9PAAAAAAAAAAAAAAAAAGBAAQAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAATgAAAAAAAAAAAAAAAIBeQAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAEAAAAAAAAAAAAAAAAAGEAAAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAABGAAAAAAAAAAAAAAAAwFpAAAAAAAAAAACVKQAAAAAAAABojmgrKYGUfZQoaC5oMWgySwVLAUsCh5RoNGg1aDZoWGg+iGg/SxB1Yg3/////////////////4VNZikPG3j8PVtM63pzgPwAAAAAAAKg/AAAAAACA7j8AAAAAAAAAAAAAAAAAAPA/AAAAAAAA8D8AAAAAAAAAAAAAAAAAAPA/AAAAAAAAAACVhgAAAAAAAAB1YmgcaB11YmgKKYGUfZQoaA1oDmgPaBBoEUsKaBJLAmgTSwFoFEcAAAAAAAAAAGgVaCdoFk5oF0pQjBxkaBhHAAAAAAAAAABoGU5oGkcAAAAAAAAAAGgbTmhASwxoQksBaENoKymBlH2UKGguaDFoMksChZRoNGg1aDZoWGg+iGg/SxB1YhD/////////////////////AAAAAAAAAAAAAAAAAADwP5VCAAAAAAAAAGhMaFxoSUMIAgAAAAAAAACUhpRSlGhgSwNoYWhkSwxoKymBlH2UKGguaDFoMksBhZRoNGg1aDZoSWg+iGg/SxB1YgT/////AgAAAAAAAACVNgAAAAAAAABLAYeUUpR9lChoEUsFaGtLFWhsaCspgZR9lChoLmgxaDJLFYWUaDRoNWg2aHJoPohoP0sQdWII//////////8BAAAAAAAAAAYAAAAAAAAACQAAAAAAAAAAAAAwrsMGQMrqVtJJo98/kQAAAAAAAAAAAAAAAGBtQAAAAAAAAAAAAgAAAAAAAAADAAAAAAAAAAUAAAAAAAAAAAAAUALD8j+ANg5Iy1qRP0gAAAAAAAAAAAAAAABAXUABAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAA2AAAAAAAAAAAAAAAAgFZAAAAAAAAAAAAEAAAAAAAAAAUAAAAAAAAACwAAAAAAAAAAAACAbREmQCA3m7a4QrI/EgAAAAAAAAAAAAAAAAA7QAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAEAAAAAAAAAAAAAAAAA8D8AAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAARAAAAAAAAAAAAAAAAADpAAAAAAAAAAAAHAAAAAAAAAAoAAAAAAAAACgAAAAAAAAAAAACAoiIDQPBevRnyxMo/SQAAAAAAAAAAAAAAAIBdQAAAAAAAAAAACAAAAAAAAAAJAAAAAAAAAAcAAAAAAAAAAAAAKJdvIEAAAAAAAADYPwUAAAAAAAAAAAAAAAAAIEAAAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAABAAAAAAAAAAAAAAAAAABAAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAABAAAAAAAAAAAAAAAAAAYQAAAAAAAAAAACwAAAAAAAAAQAAAAAAAAAAUAAAAAAAAAAAAAsPYO5T8stH8rnkPBP0QAAAAAAAAAAAAAAACAW0ABAAAAAAAAAAwAAAAAAAAADwAAAAAAAAAKAAAAAAAAAAAAAJD3TRRAIMENneAFnz8qAAAAAAAAAAAAAAAAQFBAAAAAAAAAAAANAAAAAAAAAA4AAAAAAAAACgAAAAAAAAAAAADgyDISQIjKDlOX278/CgAAAAAAAAAAAAAAAAAuQAEAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAkAAAAAAAAAAAAAAAAALEAAAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAABAAAAAAAAAAAAAAAAAPA/AAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAIAAAAAAAAAAAAAAAAABJQAAAAAAAAAAAEQAAAAAAAAAUAAAAAAAAAAgAAAAAAAAAAAAAwEcq5T/k6g76VtDQPxoAAAAAAAAAAAAAAACARkAAAAAAAAAAABIAAAAAAAAAEwAAAAAAAAAEAAAAAAAAAAAAAMBKsS9AhsoOU5fb3z8HAAAAAAAAAAAAAAAAAC5AAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAAwAAAAAAAAAAAAAAAAAcQAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAQAAAAAAAAAAAAAAAAAIEAAAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAATAAAAAAAAAAAAAAAAAD5AAAAAAAAAAACVKQAAAAAAAABojmgrKYGUfZQoaC5oMWgySxVLAUsCh5RoNGg1aDZoWGg+iGg/SxB1Yg3/////////////////cgUxuYKY3D9HfWejvrPhPxIYgREYgYE/oPu5n/u57z8AAAAAAAAAAAAAAAAAAPA/aC+hvYT2oj8J7SW0l9DuPwAAAAAAAPA/AAAAAAAAAAAAAAAAAAAAAAAAAAAAAPA/dV8eWxE07D9XBA0ndV++PwAAAAAAANA/AAAAAAAA6D8AAAAAAADwPwAAAAAAAAAAAAAAAAAAAAAAAAAAAADwP6x9w9o3rO0/nhLkKUGesj8g+IEf+IHvPyD4gR/4gY8/3t3d3d3d7T8RERERERGxPwAAAAAAAPA/AAAAAAAAAAAAAAAAAAAAAAAAAAAAAPA/AAAAAAAA8D8AAAAAAAAAAFuwBVuwBes/lD7pkz7pwz8RERERERHhP97d3d3d3d0/AAAAAAAAAAAAAAAAAADwPwAAAAAAAPA/AAAAAAAAAAAAAAAAAADwPwAAAAAAAAAAlYYAAAAAAAAAdWJoHGgddWJoCimBlH2UKGgNaA5oD2gQaBFLCmgSSwJoE0sBaBRHAAAAAAAAAABoFWgnaBZOaBdKo2c/QmgYRwAAAAAAAAAAaBlOaBpHAAAAAAAAAABoG05oQEsMaEJLAWhDaCspgZR9lChoLmgxaDJLAoWUaDRoNWg2aFhoPohoP0sQdWIQ/////////////////////wAAAAAAAAAAAAAAAAAA8D+VQgAAAAAAAABoTGhcaElDCAIAAAAAAAAAlIaUUpRoYEsDaGFoZEsMaCspgZR9lChoLmgxaDJLAYWUaDRoNWg2aEloPohoP0sQdWIE/////wIAAAAAAAAAlTYAAAAAAAAASwGHlFKUfZQoaBFLAmhrSwVobGgrKYGUfZQoaC5oMWgySwWFlGg0aDVoNmhyaD6IaD9LEHViCP//////////AQAAAAAAAAAEAAAAAAAAAAIAAAAAAAAAAAAAIPfeM0DmUs1TcnHfP5QAAAAAAAAAAAAAAABgbUABAAAAAAAAAAIAAAAAAAAAAwAAAAAAAAAEAAAAAAAAAAAAALB+FT5A0Nrp+AcXpj9UAAAAAAAAAAAAAAAAAGFAAQAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAUgAAAAAAAAAAAAAAAKBgQAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAIAAAAAAAAAAAAAAAAACEAAAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAABAAAAAAAAAAAAAAAAAwFhAAAAAAAAAAACVKQAAAAAAAABojmgrKYGUfZQoaC5oMWgySwVLAUsCh5RoNGg1aDZoWGg+iGg/SxB1Yg3/////////////////CejBalrH2z/8C5/KUhziP5eWlpaWlpY/S0tLS0tL7z8AAAAAAAAAAAAAAAAAAPA/AAAAAAAA8D8AAAAAAAAAAAAAAAAAAPA/AAAAAAAAAACVhgAAAAAAAAB1YmgcaB11YmgKKYGUfZQoaA1oDmgPaBBoEUsKaBJLAmgTSwFoFEcAAAAAAAAAAGgVaCdoFk5oF0oxBqcuaBhHAAAAAAAAAABoGU5oGkcAAAAAAAAAAGgbTmhASwxoQksBaENoKymBlH2UKGguaDFoMksChZRoNGg1aDZoWGg+iGg/SxB1YhD/////////////////////AAAAAAAAAAAAAAAAAADwP5VCAAAAAAAAAGhMaFxoSUMIAgAAAAAAAACUhpRSlGhgSwNoYWhkSwxoKymBlH2UKGguaDFoMksBhZRoNGg1aDZoSWg+iGg/SxB1YgT/////AgAAAAAAAACVNgAAAAAAAABLAYeUUpR9lChoEUsFaGtLC2hsaCspgZR9lChoLmgxaDJLC4WUaDRoNWg2aHJoPohoP0sQdWII//////////8BAAAAAAAAAAIAAAAAAAAACQAAAAAAAAAAAABQ35kGQKRo6ymVvt8/igAAAAAAAAAAAAAAAGBtQAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAEMAAAAAAAAAAAAAAABAXUAAAAAAAAAAAAMAAAAAAAAACgAAAAAAAAAIAAAAAAAAAAAAAPBwHuU/fAS7OcejxT9HAAAAAAAAAAAAAAAAgF1AAAAAAAAAAAAEAAAAAAAAAAkAAAAAAAAAAwAAAAAAAAAAAACwq6QlQCB7wZ1lDdU/HQAAAAAAAAAAAAAAAIBKQAAAAAAAAAAABQAAAAAAAAAIAAAAAAAAAAQAAAAAAAAAAAAAoDvTKUDSAN4CCYrfPwwAAAAAAAAAAAAAAAAAOUABAAAAAAAAAAYAAAAAAAAABwAAAAAAAAAEAAAAAAAAAAAAADDR6yZA5DiO4ziOwz8HAAAAAAAAAAAAAAAAAChAAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAAQAAAAAAAAAAAAAAAADwPwAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAYAAAAAAAAAAAAAAAAAJkAAAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAAFAAAAAAAAAAAAAAAAACpAAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAEQAAAAAAAAAAAAAAAAA8QAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAACoAAAAAAAAAAAAAAABAUEAAAAAAAAAAAJUpAAAAAAAAAGiOaCspgZR9lChoLmgxaDJLC0sBSwKHlGg0aDVoNmhYaD6IaD9LEHViDf////////////////8OGXvt8iPdP3lzQokGbuE/AAAAAAAAAAAAAAAAAADwP0rdl8dWBO0/shVBw0ndtz9+DqkJxlvpPwrGW9nnkMo/7FG4HoXr4T8pXI/C9SjcP1VVVVVVVbU/VVVVVVVV7T8AAAAAAADwPwAAAAAAAAAAAAAAAAAAAAAAAAAAAADwPwAAAAAAAPA/AAAAAAAAAAAAAAAAAADwPwAAAAAAAAAAAAAAAAAA8D8AAAAAAAAAAJWGAAAAAAAAAHViaBxoHXViaAopgZR9lChoDWgOaA9oEGgRSwpoEksCaBNLAWgURwAAAAAAAAAAaBVoJ2gWTmgXSmcPmyloGEcAAAAAAAAAAGgZTmgaRwAAAAAAAAAAaBtOaEBLDGhCSwFoQ2grKYGUfZQoaC5oMWgySwKFlGg0aDVoNmhYaD6IaD9LEHViEP////////////////////8AAAAAAAAAAAAAAAAAAPA/lUIAAAAAAAAAaExoXGhJQwgCAAAAAAAAAJSGlFKUaGBLA2hhaGRLDGgrKYGUfZQoaC5oMWgySwGFlGg0aDVoNmhJaD6IaD9LEHViBP////8CAAAAAAAAAJU2AAAAAAAAAEsBh5RSlH2UKGgRSwRoa0sJaGxoKymBlH2UKGguaDFoMksJhZRoNGg1aDZocmg+iGg/SxB1Ygj//////////wEAAAAAAAAAAgAAAAAAAAABAAAAAAAAAAAAANATz0JAYovsDPzz3z+UAAAAAAAAAAAAAAAAYG1AAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAADgAAAAAAAAAAAAAAAAA3QAAAAAAAAAAAAwAAAAAAAAAIAAAAAAAAAAIAAAAAAAAAAAAAQJoiOEAqrhGuWkXfP4YAAAAAAAAAAAAAAACAakABAAAAAAAAAAQAAAAAAAAABwAAAAAAAAAFAAAAAAAAAAAAABAv2dI/IB/LfNmDkD9QAAAAAAAAAAAAAAAAwF5AAAAAAAAAAAAFAAAAAAAAAAYAAAAAAAAACAAAAAAAAAAAAADoJb/lPxzHcRzHcdw/AwAAAAAAAAAAAAAAAAAIQAEAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAIAAAAAAAAAAAAAAAAAAEAAAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAABAAAAAAAAAAAAAAAAAPA/AAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAATQAAAAAAAAAAAAAAAABeQAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAADYAAAAAAAAAAAAAAABAVkAAAAAAAAAAAJUpAAAAAAAAAGiOaCspgZR9lChoLmgxaDJLCUsBSwKHlGg0aDVoNmhYaD6IaD9LEHViDf/////////////////hU1mKQ8bePw9W0zrenOA/AAAAAAAA8D8AAAAAAAAAANAhNcF4K9s/GG9ln0Nq4j+nEGgKgaaAP71f1vtlve8/VVVVVVVV1T9VVVVVVVXlPwAAAAAAAAAAAAAAAAAA8D8AAAAAAADwPwAAAAAAAAAAAAAAAAAAAAAAAAAAAADwPwAAAAAAAPA/AAAAAAAAAACVhgAAAAAAAAB1YmgcaB11YmgKKYGUfZQoaA1oDmgPaBBoEUsKaBJLAmgTSwFoFEcAAAAAAAAAAGgVaCdoFk5oF0qDXV9BaBhHAAAAAAAAAABoGU5oGkcAAAAAAAAAAGgbTmhASwxoQksBaENoKymBlH2UKGguaDFoMksChZRoNGg1aDZoWGg+iGg/SxB1YhD/////////////////////AAAAAAAAAAAAAAAAAADwP5VCAAAAAAAAAGhMaFxoSUMIAgAAAAAAAACUhpRSlGhgSwNoYWhkSwxoKymBlH2UKGguaDFoMksBhZRoNGg1aDZoSWg+iGg/SxB1YgT/////AgAAAAAAAACVNgAAAAAAAABLAYeUUpR9lChoEUsGaGtLEWhsaCspgZR9lChoLmgxaDJLEYWUaDRoNWg2aHJoPohoP0sQdWII//////////8BAAAAAAAAAA4AAAAAAAAABAAAAAAAAAAAAABwf2kxQGgA6IBgHt8/lwAAAAAAAAAAAAAAAGBtQAEAAAAAAAAAAgAAAAAAAAALAAAAAAAAAAMAAAAAAAAAAAAAoFZcJUDMeAoI3TLQP1sAAAAAAAAAAAAAAACAYkABAAAAAAAAAAMAAAAAAAAACgAAAAAAAAAFAAAAAAAAAAAAADC1A+A/qG0DKCddsz9LAAAAAAAAAAAAAAAAwF9AAAAAAAAAAAAEAAAAAAAAAAUAAAAAAAAACgAAAAAAAAAAAABgl2UPQDYYWUWZdNA/FAAAAAAAAAAAAAAAAIBAQAEAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAA0AAAAAAAAAAAAAAAAAN0AAAAAAAAAAAAYAAAAAAAAABwAAAAAAAAAKAAAAAAAAAAAAALAnFRJAAAAAAAAA4D8HAAAAAAAAAAAAAAAAACRAAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAAgAAAAAAAAAAAAAAAAAIQAAAAAAAAAAACAAAAAAAAAAJAAAAAAAAAAEAAAAAAAAAAAAAYN7PS0CIxvrQWB/aPwUAAAAAAAAAAAAAAAAAHEABAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAADAAAAAAAAAAAAAAAAABRAAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAAgAAAAAAAAAAAAAAAAAAQAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAADcAAAAAAAAAAAAAAACAV0AAAAAAAAAAAAwAAAAAAAAADQAAAAAAAAABAAAAAAAAAAAAACDYDUpA8IRzgam80z8QAAAAAAAAAAAAAAAAADVAAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAAwAAAAAAAAAAAAAAAAAQQAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAA0AAAAAAAAAAAAAAAAAMUAAAAAAAAAAAA8AAAAAAAAAEAAAAAAAAAAJAAAAAAAAAAAAAEAwqANAjAw9Q3xGzD88AAAAAAAAAAAAAAAAwFVAAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAACgAAAAAAAAAAAAAAAAAmQAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAADIAAAAAAAAAAAAAAAAAU0AAAAAAAAAAAJUpAAAAAAAAAGiOaCspgZR9lChoLmgxaDJLEUsBSwKHlGg0aDVoNmhYaD6IaD9LEHViDf/////////////////RwC0CerDaP5cf6f7Cp+I/bzBFPusGwz/ks24wRT7rPwqFQqFQKKQ/r9fr9Xq97j9lk0022WTDPyebbLLJJus/AAAAAAAAAAAAAAAAAADwPwAAAAAAAOA/AAAAAAAA4D8AAAAAAADwPwAAAAAAAAAAkiRJkiRJ0j+3bdu2bdvmPwAAAAAAAAAAAAAAAAAA8D8AAAAAAADwPwAAAAAAAAAAAAAAAAAAAAAAAAAAAADwP3qe53me5+k/GIZhGIZhyD8AAAAAAAAAAAAAAAAAAPA/AAAAAAAA8D8AAAAAAAAAAK5Dv9k69Os/SvECmRQvwD8AAAAAAAAAAAAAAAAAAPA/AAAAAAAA8D8AAAAAAAAAAJWGAAAAAAAAAHViaBxoHXViaAopgZR9lChoDWgOaA9oEGgRSwpoEksCaBNLAWgURwAAAAAAAAAAaBVoJ2gWTmgXSgFMzE9oGEcAAAAAAAAAAGgZTmgaRwAAAAAAAAAAaBtOaEBLDGhCSwFoQ2grKYGUfZQoaC5oMWgySwKFlGg0aDVoNmhYaD6IaD9LEHViEP////////////////////8AAAAAAAAAAAAAAAAAAPA/lUIAAAAAAAAAaExoXGhJQwgCAAAAAAAAAJSGlFKUaGBLA2hhaGRLDGgrKYGUfZQoaC5oMWgySwGFlGg0aDVoNmhJaD6IaD9LEHViBP////8CAAAAAAAAAJU2AAAAAAAAAEsBh5RSlH2UKGgRSwVoa0sLaGxoKymBlH2UKGguaDFoMksLhZRoNGg1aDZocmg+iGg/SxB1Ygj//////////wEAAAAAAAAAAgAAAAAAAAAJAAAAAAAAAAAAAFDfmQZAJOJ5I3PK3z+PAAAAAAAAAAAAAAAAYG1AAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAARAAAAAAAAAAAAAAAAEBcQAAAAAAAAAAAAwAAAAAAAAAKAAAAAAAAAAcAAAAAAAAAAAAAwFThOUBYAm55gwHKP0sAAAAAAAAAAAAAAACAXkABAAAAAAAAAAQAAAAAAAAABQAAAAAAAAACAAAAAAAAAAAAAGBLaypAAFxzRgantT9GAAAAAAAAAAAAAAAAQFxAAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAAgAAAAAAAAAAAAAAAAAQQAAAAAAAAAAABgAAAAAAAAAJAAAAAAAAAAIAAAAAAAAAAAAAcEPmMkCgmhF32p2SP0QAAAAAAAAAAAAAAABAW0AAAAAAAAAAAAcAAAAAAAAACAAAAAAAAAABAAAAAAAAAAAAAHBnEERAAAAAAAAA2D8CAAAAAAAAAAAAAAAAABBAAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAAQAAAAAAAAAAAAAAAAAIQAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAEAAAAAAAAAAAAAAAAA8D8AAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAABCAAAAAAAAAAAAAAAAQFpAAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAABQAAAAAAAAAAAAAAAAAiQAAAAAAAAAAAlSkAAAAAAAAAaI5oKymBlH2UKGguaDFoMksLSwFLAoeUaDRoNWg2aFhoPohoP0sQdWIN/////////////////9wioAerad0/ku4vfCpL4T8AAAAAAAAAAAAAAAAAAPA/Q7CONu9T7D/nfYpLhmC9P1tY6amFle4/VnpqYaWnpj8AAAAAAAAAAAAAAAAAAPA/TvvJEti07z+gLIFN+8mCPwAAAAAAAOg/AAAAAAAA0D8AAAAAAADwPwAAAAAAAAAAAAAAAAAAAAAAAAAAAADwPwAAAAAAAPA/AAAAAAAAAAAAAAAAAAAAAAAAAAAAAPA/lYYAAAAAAAAAdWJoHGgddWJoCimBlH2UKGgNaA5oD2gQaBFLCmgSSwJoE0sBaBRHAAAAAAAAAABoFWgnaBZOaBdK/QPXbGgYRwAAAAAAAAAAaBlOaBpHAAAAAAAAAABoG05oQEsMaEJLAWhDaCspgZR9lChoLmgxaDJLAoWUaDRoNWg2aFhoPohoP0sQdWIQ/////////////////////wAAAAAAAAAAAAAAAAAA8D+VQgAAAAAAAABoTGhcaElDCAIAAAAAAAAAlIaUUpRoYEsDaGFoZEsMaCspgZR9lChoLmgxaDJLAYWUaDRoNWg2aEloPohoP0sQdWIE/////wIAAAAAAAAAlTYAAAAAAAAASwGHlFKUfZQoaBFLBWhrSxdobGgrKYGUfZQoaC5oMWgySxeFlGg0aDVoNmhyaD6IaD9LEHViCP//////////AQAAAAAAAAAMAAAAAAAAAAQAAAAAAAAAAAAAINqJMEDuK1M6qv7fP5gAAAAAAAAAAAAAAABgbUABAAAAAAAAAAIAAAAAAAAABwAAAAAAAAAJAAAAAAAAAAAAALD6fghAdAsV8Teu0j9VAAAAAAAAAAAAAAAAAF9AAQAAAAAAAAADAAAAAAAAAAQAAAAAAAAACwAAAAAAAAAAAACQwl92QECO4ziO46Q/QgAAAAAAAAAAAAAAAABYQAEAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAD0AAAAAAAAAAAAAAACAVkAAAAAAAAAAAAUAAAAAAAAABgAAAAAAAAACAAAAAAAAAAAAAACnmzVAHMdxHMdx3D8FAAAAAAAAAAAAAAAAABhAAQAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAAwAAAAAAAAAAAAAAAAAQQAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAIAAAAAAAAAAAAAAAAAAEAAAAAAAAAAAAgAAAAAAAAACwAAAAAAAAADAAAAAAAAAAAAADC+gyNAiMb60Fgf2j8TAAAAAAAAAAAAAAAAADxAAAAAAAAAAAAJAAAAAAAAAAoAAAAAAAAACgAAAAAAAAAAAADw+T8WQODp1vywSMk/BgAAAAAAAAAAAAAAAAAiQAEAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAUAAAAAAAAAAAAAAAAAIEAAAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAABAAAAAAAAAAAAAAAAAPA/AAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAADQAAAAAAAAAAAAAAAAAzQAAAAAAAAAAADQAAAAAAAAAQAAAAAAAAAAoAAAAAAAAAAAAA8P2gEEBgynSrRDfMP0MAAAAAAAAAAAAAAADAW0AAAAAAAAAAAA4AAAAAAAAADwAAAAAAAAACAAAAAAAAAAAAAGCtBDRASp44Fv/q3D8TAAAAAAAAAAAAAAAAAD1AAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAACAAAAAAAAAAAAAAAAAAkQAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAsAAAAAAAAAAAAAAAAAM0AAAAAAAAAAABEAAAAAAAAAEgAAAAAAAAAIAAAAAAAAAAAAAGDL8NM/4JoXld3Btz8wAAAAAAAAAAAAAAAAgFRAAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAAQAAAAAAAAAAAAAAAADwPwAAAAAAAAAAEwAAAAAAAAAUAAAAAAAAAAgAAAAAAAAAAAAAALAk+j8gN5u2uEKyPy8AAAAAAAAAAAAAAABAVEABAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAAlAAAAAAAAAAAAAAAAQFBAAAAAAAAAAAAVAAAAAAAAABYAAAAAAAAAAgAAAAAAAAAAAAAgSs80QAAAAAAAgNM/CgAAAAAAAAAAAAAAAAAwQAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAEAAAAAAAAAAAAAAAAACEAAAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAAJAAAAAAAAAAAAAAAAACpAAAAAAAAAAACVKQAAAAAAAABojmgrKYGUfZQoaC5oMWgySxdLAUsCh5RoNGg1aDZoWGg+iGg/SxB1Yg3/////////////////WsebE0o04D9LccjYa5ffP7bWWmuttcY/U0oppZRS6j9VVVVVVVWVP1VVVVVVVe8/AAAAAAAAAAAAAAAAAADwP1VVVVVVVdU/VVVVVVVV5T8AAAAAAAAAAAAAAAAAAPA/AAAAAAAA8D8AAAAAAAAAALdt27Zt2+Y/kiRJkiRJ0j8cx3Ecx3G8PxzHcRzHcew/AAAAAAAAAAAAAAAAAADwPwAAAAAAAPA/AAAAAAAAAAAAAAAAAADwPwAAAAAAAAAAbL+jV8b26z9OAnGh5iTAP8JyTyMs9+Q/fBphuacR1j8AAAAAAAAAAAAAAAAAAPA/AAAAAAAA8D8AAAAAAAAAAHA+BudjcO4/+hicj8H5qD8AAAAAAAAAAAAAAAAAAPA/Ce0ltJfQ7j9oL6G9hPaiPwAAAAAAAPA/AAAAAAAAAAAAAAAAAADqPwAAAAAAAMg/AAAAAAAAAAAAAAAAAADwPwAAAAAAAPA/AAAAAAAAAACVhgAAAAAAAAB1YmgcaB11YmgKKYGUfZQoaA1oDmgPaBBoEUsKaBJLAmgTSwFoFEcAAAAAAAAAAGgVaCdoFk5oF0qFLSMFaBhHAAAAAAAAAABoGU5oGkcAAAAAAAAAAGgbTmhASwxoQksBaENoKymBlH2UKGguaDFoMksChZRoNGg1aDZoWGg+iGg/SxB1YhD/////////////////////AAAAAAAAAAAAAAAAAADwP5VCAAAAAAAAAGhMaFxoSUMIAgAAAAAAAACUhpRSlGhgSwNoYWhkSwxoKymBlH2UKGguaDFoMksBhZRoNGg1aDZoSWg+iGg/SxB1YgT/////AgAAAAAAAACVNgAAAAAAAABLAYeUUpR9lChoEUsGaGtLF2hsaCspgZR9lChoLmgxaDJLF4WUaDRoNWg2aHJoPohoP0sQdWII//////////8BAAAAAAAAABIAAAAAAAAACgAAAAAAAAAAAACQgNMVQOZSzVNycd8/igAAAAAAAAAAAAAAAGBtQAEAAAAAAAAAAgAAAAAAAAAFAAAAAAAAAAEAAAAAAAAAAAAAYM16SkBILv8h/fbVP1kAAAAAAAAAAAAAAADAYkABAAAAAAAAAAMAAAAAAAAABAAAAAAAAAACAAAAAAAAAAAAAGCVCzRA5DiO4ziOwz8xAAAAAAAAAAAAAAAAAFVAAQAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAALQAAAAAAAAAAAAAAAEBTQAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAQAAAAAAAAAAAAAAAAAHEAAAAAAAAAAAAYAAAAAAAAACwAAAAAAAAAEAAAAAAAAAAAAABCZ2ixArpruyWWP3j8oAAAAAAAAAAAAAAAAgFBAAQAAAAAAAAAHAAAAAAAAAAgAAAAAAAAACgAAAAAAAAAAAABgpvkPQFCWTHT8PKo/FwAAAAAAAAAAAAAAAABDQAEAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAABQAAAAAAAAAAAAAAAAAQUAAAAAAAAAAAAkAAAAAAAAACgAAAAAAAAAFAAAAAAAAAAAAAMgHOeY/AAAAAAAA2D8DAAAAAAAAAAAAAAAAABBAAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAAQAAAAAAAAAAAAAAAADwPwAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAIAAAAAAAAAAAAAAAAACEAAAAAAAAAAAAwAAAAAAAAAEQAAAAAAAAAIAAAAAAAAAAAAACCpquQ/IBrrQ2N9yD8RAAAAAAAAAAAAAAAAADxAAAAAAAAAAAANAAAAAAAAABAAAAAAAAAAAAAAAAAAAAAAAAAAACSRQBzHcRzHcdw/BgAAAAAAAAAAAAAAAAAiQAEAAAAAAAAADgAAAAAAAAAPAAAAAAAAAAIAAAAAAAAAAAAAphuxM0DYh8b60FjPPwUAAAAAAAAAAAAAAAAAHEAAAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAABAAAAAAAAAAAAAAAAAPA/AAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAABAAAAAAAAAAAAAAAAAAYQAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAEAAAAAAAAAAAAAAAAAAEAAAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAALAAAAAAAAAAAAAAAAADNAAAAAAAAAAAATAAAAAAAAABQAAAAAAAAAAwAAAAAAAAAAAAAwicweQPh8AYYKj9M/MQAAAAAAAAAAAAAAAEBVQAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAkAAAAAAAAAAAAAAAAALEAAAAAAAAAAABUAAAAAAAAAFgAAAAAAAAACAAAAAAAAAAAAANDh7DJA8Er8GFQIrD8oAAAAAAAAAAAAAAAAwFFAAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAAQAAAAAAAAAAAAAAAAAAQAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAACcAAAAAAAAAAAAAAABAUUAAAAAAAAAAAJUpAAAAAAAAAGiOaCspgZR9lChoLmgxaDJLF0sBSwKHlGg0aDVoNmhYaD6IaD9LEHViDf////////////////8J6MFqWsfbP/wLn8pSHOI/KVyPwvUozD/2KFyPwvXoP1VVVVVVVbU/VVVVVVVV7T8AAAAAAAAAAAAAAAAAAPA/AAAAAAAA8D8AAAAAAAAAADbZZJNNNtk/ZZNNNtlk4z8or6G8hvKaP4fyGsprKO8/AAAAAAAAAAAAAAAAAADwPwAAAAAAANA/AAAAAAAA6D8AAAAAAADwPwAAAAAAAAAAAAAAAAAAAAAAAAAAAADwPyVJkiRJkuw/27Zt27Ztuz9VVVVVVVXlP1VVVVVVVdU/27Zt27Zt6z+SJEmSJEnCPwAAAAAAAAAAAAAAAAAA8D8AAAAAAADwPwAAAAAAAAAAAAAAAAAAAAAAAAAAAADwPwAAAAAAAPA/AAAAAAAAAAD6+fn5+fnpPxgYGBgYGMg/AAAAAAAAAAAAAAAAAADwPyjjt0s9Ge8/C5sDiVbYnD8AAAAAAAAAAAAAAAAAAPA/AAAAAAAA8D8AAAAAAAAAAJWGAAAAAAAAAHViaBxoHXViaAopgZR9lChoDWgOaA9oEGgRSwpoEksCaBNLAWgURwAAAAAAAAAAaBVoJ2gWTmgXSjWqOzVoGEcAAAAAAAAAAGgZTmgaRwAAAAAAAAAAaBtOaEBLDGhCSwFoQ2grKYGUfZQoaC5oMWgySwKFlGg0aDVoNmhYaD6IaD9LEHViEP////////////////////8AAAAAAAAAAAAAAAAAAPA/lUIAAAAAAAAAaExoXGhJQwgCAAAAAAAAAJSGlFKUaGBLA2hhaGRLDGgrKYGUfZQoaC5oMWgySwGFlGg0aDVoNmhJaD6IaD9LEHViBP////8CAAAAAAAAAJU2AAAAAAAAAEsBh5RSlH2UKGgRSwZoa0sXaGxoKymBlH2UKGguaDFoMksXhZRoNGg1aDZocmg+iGg/SxB1Ygj//////////wEAAAAAAAAACgAAAAAAAAABAAAAAAAAAAAAAAAnI0tAYovsDPzz3z+UAAAAAAAAAAAAAAAAYG1AAQAAAAAAAAACAAAAAAAAAAkAAAAAAAAAAgAAAAAAAAAAAACwKHM2QNwr3dcwmdo/VQAAAAAAAAAAAAAAACBgQAEAAAAAAAAAAwAAAAAAAAAGAAAAAAAAAAEAAAAAAAAAAAAAABk7QkAQi5kbc6a0Pz4AAAAAAAAAAAAAAADAV0AAAAAAAAAAAAQAAAAAAAAABQAAAAAAAAALAAAAAAAAAAAAAOwfqnBAAAAAAAAA3j8DAAAAAAAAAAAAAAAAACBAAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAAQAAAAAAAAAAAAAAAAAIQAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAIAAAAAAAAAAAAAAAAAFEAAAAAAAAAAAAcAAAAAAAAACAAAAAAAAAAKAAAAAAAAAAAAAIBW48Y/oOC98gdFlz87AAAAAAAAAAAAAAAAwFVAAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAAQAAAAAAAAAAAAAAAADwPwAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAADoAAAAAAAAAAAAAAACAVUAAAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAAXAAAAAAAAAAAAAAAAAEFAAAAAAAAAAAALAAAAAAAAABYAAAAAAAAAAwAAAAAAAAAAAACQ7TUlQBa1ZcR9fNo/PwAAAAAAAAAAAAAAAIBaQAAAAAAAAAAADAAAAAAAAAAVAAAAAAAAAAEAAAAAAAAAAAAAsPZ7UEAiQQ5lmL3cPx0AAAAAAAAAAAAAAACAR0ABAAAAAAAAAA0AAAAAAAAAEAAAAAAAAAAFAAAAAAAAAAAAAABWOuM/0J9bO1Wo3z8RAAAAAAAAAAAAAAAAAD1AAAAAAAAAAAAOAAAAAAAAAA8AAAAAAAAAAAAAAAAAAAAAAAAAANiQQEA01ofG+sA/BwAAAAAAAAAAAAAAAAAsQAEAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAYAAAAAAAAAAAAAAAAAKkAAAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAABAAAAAAAAAAAAAAAAAPA/AAAAAAAAAAARAAAAAAAAABIAAAAAAAAACAAAAAAAAAAAAAAARHvZP3oUrkfhetQ/CgAAAAAAAAAAAAAAAAAuQAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAEAAAAAAAAAAAAAAAAAAEAAAAAAAAAAABMAAAAAAAAAFAAAAAAAAAAAAAAAAAAAAAAAAAAA4JBAJA8GnHEtwj8JAAAAAAAAAAAAAAAAACpAAQAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAACAAAAAAAAAAAAAAAAAAoQAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAEAAAAAAAAAAAAAAAAA8D8AAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAAMAAAAAAAAAAAAAAAAADJAAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAIgAAAAAAAAAAAAAAAIBNQAAAAAAAAAAAlSkAAAAAAAAAaI5oKymBlH2UKGguaDFoMksXSwFLAoeUaDRoNWg2aFhoPohoP0sQdWIN/////////////////+FTWYpDxt4/D1bTOt6c4D+3pC1pS9rSP6UtaUvakuY/7ViBMNKOpT9x6vfcEqfuPwAAAAAAANg/AAAAAAAA5D8AAAAAAADwPwAAAAAAAAAAAAAAAAAAAAAAAAAAAADwP8ikeIFMioc/bR36zdah7z8AAAAAAADwPwAAAAAAAAAAAAAAAAAAAAAAAAAAAADwPwAAAAAAAPA/AAAAAAAAAACC8Vb2OaTmP/scUhOMt9I/VxCTK4jJ1T/UdzbqOxvlP5Z7GmG5p+E/1AjLPY2w3D9u27Zt27btP5IkSZIkSbI/AAAAAAAA8D8AAAAAAAAAAAAAAAAAAAAAAAAAAAAA8D+amZmZmZnJP5qZmZmZmek/AAAAAAAA8D8AAAAAAAAAABQ7sRM7sbM/ntiJndiJ7T8AAAAAAAAAAAAAAAAAAPA/AAAAAAAA8D8AAAAAAAAAAAAAAAAAAAAAAAAAAAAA8D8AAAAAAADwPwAAAAAAAAAAlYYAAAAAAAAAdWJoHGgddWJoCimBlH2UKGgNaA5oD2gQaBFLCmgSSwJoE0sBaBRHAAAAAAAAAABoFWgnaBZOaBdKaTT1C2gYRwAAAAAAAAAAaBlOaBpHAAAAAAAAAABoG05oQEsMaEJLAWhDaCspgZR9lChoLmgxaDJLAoWUaDRoNWg2aFhoPohoP0sQdWIQ/////////////////////wAAAAAAAAAAAAAAAAAA8D+VQgAAAAAAAABoTGhcaElDCAIAAAAAAAAAlIaUUpRoYEsDaGFoZEsMaCspgZR9lChoLmgxaDJLAYWUaDRoNWg2aEloPohoP0sQdWIE/////wIAAAAAAAAAlTYAAAAAAAAASwGHlFKUfZQoaBFLBWhrSxdobGgrKYGUfZQoaC5oMWgySxeFlGg0aDVoNmhyaD6IaD9LEHViCP//////////AQAAAAAAAAASAAAAAAAAAAoAAAAAAAAAAAAAYLaaGkAk4nkjc8rfP5oAAAAAAAAAAAAAAABgbUABAAAAAAAAAAIAAAAAAAAACwAAAAAAAAAJAAAAAAAAAAAAAODfdghAtrpfTvfc2z93AAAAAAAAAAAAAAAAQGZAAQAAAAAAAAADAAAAAAAAAAQAAAAAAAAACQAAAAAAAAAAAACQjZgGQOCaF5Xdwbc/UgAAAAAAAAAAAAAAAMBeQAEAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAEcAAAAAAAAAAAAAAAAAWkAAAAAAAAAAAAUAAAAAAAAACAAAAAAAAAAAAAAAAAAAAAAAAAAAvI5A+sf2BBGo2z8LAAAAAAAAAAAAAAAAADNAAAAAAAAAAAAGAAAAAAAAAAcAAAAAAAAABQAAAAAAAAAAAADAdiMGQHIcx3Ecx9E/BAAAAAAAAAAAAAAAAAAYQAEAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAMAAAAAAAAAAAAAAAAAFEAAAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAABAAAAAAAAAAAAAAAAAPA/AAAAAAAAAAAJAAAAAAAAAAoAAAAAAAAABAAAAAAAAAAAAABA8F84QCQPBpxxLcI/BwAAAAAAAAAAAAAAAAAqQAEAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAYAAAAAAAAAAAAAAAAAKEAAAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAABAAAAAAAAAAAAAAAAAPA/AAAAAAAAAAAMAAAAAAAAABEAAAAAAAAABwAAAAAAAAAAAAAw3dQ7QCy0fyueQ8E/JQAAAAAAAAAAAAAAAIBLQAEAAAAAAAAADQAAAAAAAAAQAAAAAAAAAAQAAAAAAAAAAAAAQPt6LkDoJj2pd5eyPyQAAAAAAAAAAAAAAACASkAAAAAAAAAAAA4AAAAAAAAADwAAAAAAAAAEAAAAAAAAAAAAAHCTripAHMdxHMdx3D8EAAAAAAAAAAAAAAAAABhAAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAAgAAAAAAAAAAAAAAAAAQQAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAIAAAAAAAAAAAAAAAAAAEAAAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAAgAAAAAAAAAAAAAAAAgEdAAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAAQAAAAAAAAAAAAAAAAAAQAAAAAAAAAAAEwAAAAAAAAAUAAAAAAAAAAsAAAAAAAAAAAAAQHIIQ0DgS02bXRzIPyMAAAAAAAAAAAAAAACATEAAAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAACAAAAAAAAAAAAAAAAABBAAAAAAAAAAAAVAAAAAAAAABYAAAAAAAAABQAAAAAAAAAAAADAXOP/P+gmPal3l7I/IQAAAAAAAAAAAAAAAIBKQAEAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAACAAAAAAAAAAAAAAAACASUAAAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAABAAAAAAAAAAAAAAAAAABAAAAAAAAAAACVKQAAAAAAAABojmgrKYGUfZQoaC5oMWgySxdLAUsCh5RoNGg1aDZoWGg+iGg/SxB1Yg3/////////////////3CKgB6tp3T+S7i98KkvhP0g/+tGPftQ/XOACF7jA5T/6GJyPwfmoP3A+BudjcO4/AAAAAAAAAAAAAAAAAADwP15DeQ3lNdQ/UV5DeQ3l5T+rqqqqqqrqP1VVVVVVVcU/AAAAAAAA8D8AAAAAAAAAAAAAAAAAAAAAAAAAAAAA8D8UO7ETO7GzP57YiZ3Yie0/AAAAAAAAAAAAAAAAAADwPwAAAAAAAPA/AAAAAAAAAACsfcPaN6ztP54S5ClBnrI/dEhNMN7K7j/BeCv7HFKjP1VVVVVVVeU/VVVVVVVV1T8AAAAAAADwPwAAAAAAAAAAAAAAAAAAAAAAAAAAAADwPwAAAAAAAPA/AAAAAAAAAAAAAAAAAAAAAAAAAAAAAPA/G8prKK+h7D8or6G8hvK6PwAAAAAAAAAAAAAAAAAA8D90SE0w3sruP8F4K/scUqM/AAAAAAAA8D8AAAAAAAAAAAAAAAAAAAAAAAAAAAAA8D+VhgAAAAAAAAB1YmgcaB11YmgKKYGUfZQoaA1oDmgPaBBoEUsKaBJLAmgTSwFoFEcAAAAAAAAAAGgVaCdoFk5oF0oDz1QRaBhHAAAAAAAAAABoGU5oGkcAAAAAAAAAAGgbTmhASwxoQksBaENoKymBlH2UKGguaDFoMksChZRoNGg1aDZoWGg+iGg/SxB1YhD/////////////////////AAAAAAAAAAAAAAAAAADwP5VCAAAAAAAAAGhMaFxoSUMIAgAAAAAAAACUhpRSlGhgSwNoYWhkSwxoKymBlH2UKGguaDFoMksBhZRoNGg1aDZoSWg+iGg/SxB1YgT/////AgAAAAAAAACVNgAAAAAAAABLAYeUUpR9lChoEUsGaGtLF2hsaCspgZR9lChoLmgxaDJLF4WUaDRoNWg2aHJoPohoP0sQdWII//////////8BAAAAAAAAABQAAAAAAAAACgAAAAAAAAAAAADAfpkaQGKL7Az8898/kQAAAAAAAAAAAAAAAGBtQAEAAAAAAAAAAgAAAAAAAAALAAAAAAAAAAkAAAAAAAAAAAAA4N92CEA4D15zXWXbP3MAAAAAAAAAAAAAAADAZUABAAAAAAAAAAMAAAAAAAAABAAAAAAAAAAKAAAAAAAAAAAAACDa19Q/yJG16+TnsD9OAAAAAAAAAAAAAAAAQF1AAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAAQAAAAAAAAAAAAAAAAAIQAAAAAAAAAAABQAAAAAAAAAKAAAAAAAAAAUAAAAAAAAAAAAAgKTz3T/AUnXfrM6RP00AAAAAAAAAAAAAAACAXEAAAAAAAAAAAAYAAAAAAAAACQAAAAAAAAAIAAAAAAAAAAAAAKDsctk/KDtMXW5/sD8UAAAAAAAAAAAAAAAAAD5AAAAAAAAAAAAHAAAAAAAAAAgAAAAAAAAABwAAAAAAAAAAAADo4tYaQBzHcRzHcdw/AgAAAAAAAAAAAAAAAAAIQAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAEAAAAAAAAAAAAAAAAAAEAAAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAABAAAAAAAAAAAAAAAAAPA/AAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAEgAAAAAAAAAAAAAAAAA7QAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAADkAAAAAAAAAAAAAAAAAVUAAAAAAAAAAAAwAAAAAAAAAEwAAAAAAAAAJAAAAAAAAAAAAAFCxLgxArOHQNeWTyz8lAAAAAAAAAAAAAAAAgExAAQAAAAAAAAANAAAAAAAAAA4AAAAAAAAABAAAAAAAAAAAAAAAy0MuQLRD4MYyKMU/JAAAAAAAAAAAAAAAAIBLQAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAMAAAAAAAAAAAAAAAAAEEAAAAAAAAAAAA8AAAAAAAAAEgAAAAAAAAAEAAAAAAAAAAAAALAEmy9AwB2C5kqvoz8hAAAAAAAAAAAAAAAAgElAAAAAAAAAAAAQAAAAAAAAABEAAAAAAAAACwAAAAAAAAAAAADU1wZIQAAAAAAAANg/AwAAAAAAAAAAAAAAAAAQQAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAEAAAAAAAAAAAAAAAAA8D8AAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAACAAAAAAAAAAAAAAAAAAhAAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAHgAAAAAAAAAAAAAAAIBHQAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAEAAAAAAAAAAAAAAAAAAEAAAAAAAAAAABUAAAAAAAAAFgAAAAAAAAACAAAAAAAAAAAAAIC03ShAkF0w+Yo8sD8eAAAAAAAAAAAAAAAAgE5AAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAAgAAAAAAAAAAAAAAAAAAQAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAABwAAAAAAAAAAAAAAACATUAAAAAAAAAAAJUpAAAAAAAAAGiOaCspgZR9lChoLmgxaDJLF0sBSwKHlGg0aDVoNmhYaD6IaD9LEHViDf/////////////////hU1mKQ8bePw9W0zrenOA/Ccs9jbDc0z98GmG5pxHmPxIYgREYgaE/f+7nfu7n7j8AAAAAAADwPwAAAAAAAAAAcB/BfQT3gT+C+wjuI7jvPxEREREREaE/7+7u7u7u7j9VVVVVVVXVP1VVVVVVVeU/AAAAAAAAAAAAAAAAAADwPwAAAAAAAPA/AAAAAAAAAAAAAAAAAAAAAAAAAAAAAPA/AAAAAAAAAAAAAAAAAADwPx/BfQT3Eew/BPcR3Edwvz8XXXTRRRftP0YXXXTRRbc/AAAAAAAAAAAAAAAAAADwP19fX19fX+8/FBQUFBQUlD8AAAAAAADoPwAAAAAAANA/AAAAAAAAAAAAAAAAAADwPwAAAAAAAPA/AAAAAAAAAAAAAAAAAADwPwAAAAAAAAAAAAAAAAAAAAAAAAAAAADwP1wyBOto8+4/O9q8T3HJoD8AAAAAAAAAAAAAAAAAAPA/AAAAAAAA8D8AAAAAAAAAAJWGAAAAAAAAAHViaBxoHXViaAopgZR9lChoDWgOaA9oEGgRSwpoEksCaBNLAWgURwAAAAAAAAAAaBVoJ2gWTmgXSjWfUi9oGEcAAAAAAAAAAGgZTmgaRwAAAAAAAAAAaBtOaEBLDGhCSwFoQ2grKYGUfZQoaC5oMWgySwKFlGg0aDVoNmhYaD6IaD9LEHViEP////////////////////8AAAAAAAAAAAAAAAAAAPA/lUIAAAAAAAAAaExoXGhJQwgCAAAAAAAAAJSGlFKUaGBLA2hhaGRLDGgrKYGUfZQoaC5oMWgySwGFlGg0aDVoNmhJaD6IaD9LEHViBP////8CAAAAAAAAAJU2AAAAAAAAAEsBh5RSlH2UKGgRSwRoa0sXaGxoKymBlH2UKGguaDFoMksXhZRoNGg1aDZocmg+iGg/SxB1Ygj//////////wEAAAAAAAAAEAAAAAAAAAAEAAAAAAAAAAAAAEDkDDJACHoDokr83z+WAAAAAAAAAAAAAAAAYG1AAQAAAAAAAAACAAAAAAAAAAkAAAAAAAAAAQAAAAAAAAAAAAAAJyNLQAxwEvbdr9Y/XwAAAAAAAAAAAAAAAABjQAEAAAAAAAAAAwAAAAAAAAAGAAAAAAAAAAgAAAAAAAAAAAAAkKV51D/kOI7jOE7BPz8AAAAAAAAAAAAAAAAAWEAAAAAAAAAAAAQAAAAAAAAABQAAAAAAAAAAAAAAAAAAAAAAAAAARpZAHMdxHMdx3D8CAAAAAAAAAAAAAAAAABhAAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAAQAAAAAAAAAAAAAAAAAAQAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAEAAAAAAAAAAAAAAAAAEEAAAAAAAAAAAAcAAAAAAAAACAAAAAAAAAACAAAAAAAAAAAAALBbGzZAgFikDDzduj89AAAAAAAAAAAAAAAAgFZAAQAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAOQAAAAAAAAAAAAAAAEBVQAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAQAAAAAAAAAAAAAAAAAFEAAAAAAAAAAAAoAAAAAAAAADQAAAAAAAAAKAAAAAAAAAAAAAJCETw5AAAAAAAAA4D8gAAAAAAAAAAAAAAAAAExAAAAAAAAAAAALAAAAAAAAAAwAAAAAAAAAAQAAAAAAAAAAAABgpKlLQAjSbmsCS7U/DgAAAAAAAAAAAAAAAAA3QAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAEAAAAAAAAAAAAAAAAA8D8AAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAANAAAAAAAAAAAAAAAAADZAAAAAAAAAAAAOAAAAAAAAAA8AAAAAAAAAAgAAAAAAAAAAAAA4LcsuQCJwYxmUCtM/EgAAAAAAAAAAAAAAAIBAQAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAMAAAAAAAAAAAAAAAAAGEAAAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAAPAAAAAAAAAAAAAAAAADtAAAAAAAAAAAARAAAAAAAAABIAAAAAAAAABwAAAAAAAAAAAAAwicH9P1CRqkJO1rE/NwAAAAAAAAAAAAAAAMBUQAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAEAAAAAAAAAAAAAAAAA8D8AAAAAAAAAABMAAAAAAAAAFAAAAAAAAAAAAAAAAAAAAAAAAAAAnJVA8NlZks9dqD82AAAAAAAAAAAAAAAAgFRAAQAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAKgAAAAAAAAAAAAAAAIBNQAAAAAAAAAAAFQAAAAAAAAAWAAAAAAAAAAAAAAAAAAAAAAAAAAAEmECogtJ9PFPEPwwAAAAAAAAAAAAAAAAAN0AAAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAAACAAAAAAAAAAAAAAAAAABAAAAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAACgAAAAAAAAAAAAAAAAA1QAAAAAAAAAAAlSkAAAAAAAAAaI5oKymBlH2UKGguaDFoMksXSwFLAoeUaDRoNWg2aFhoPohoP0sQdWIN/////////////////31no76zUd8/QUyuICZX4D+U11BeQ3nNPxvKayivoeg/q6qqqqqqsj+rqqqqqqrtP1VVVVVVVdU/VVVVVVVV5T8AAAAAAADwPwAAAAAAAAAAAAAAAAAAAAAAAAAAAADwPxzHcRzHcaw/juM4juM47j8AAAAAAAAAAAAAAAAAAPA/AAAAAAAA8D8AAAAAAAAAAAAAAAAAAOA/AAAAAAAA4D9kIQtZyEKmP+pNb3rTm+4/AAAAAAAA8D8AAAAAAAAAAAAAAAAAAAAAAAAAAAAA8D8vuuiiiy7qP0YXXXTRRcc/AAAAAAAAAAAAAAAAAADwPwAAAAAAAPA/AAAAAAAAAACU8EZT59fuP7/2kMuKgaI/AAAAAAAAAAAAAAAAAADwPzgfg/MxOO8/+hicj8H5mD8AAAAAAADwPwAAAAAAAAAA05ve9KY37T9kIQtZyEK2PwAAAAAAAAAAAAAAAAAA8D8AAAAAAADwPwAAAAAAAAAAlYYAAAAAAAAAdWJoHGgddWJoCimBlH2UKGgNaA5oD2gQaBFLCmgSSwJoE0sBaBRHAAAAAAAAAABoFWgnaBZOaBdK3CUECGgYRwAAAAAAAAAAaBlOaBpHAAAAAAAAAABoG05oQEsMaEJLAWhDaCspgZR9lChoLmgxaDJLAoWUaDRoNWg2aFhoPohoP0sQdWIQ/////////////////////wAAAAAAAAAAAAAAAAAA8D+VQgAAAAAAAABoTGhcaElDCAIAAAAAAAAAlIaUUpRoYEsDaGFoZEsMaCspgZR9lChoLmgxaDJLAYWUaDRoNWg2aEloPohoP0sQdWIE/////wIAAAAAAAAAlTYAAAAAAAAASwGHlFKUfZQoaBFLAmhrSwVobGgrKYGUfZQoaC5oMWgySwWFlGg0aDVoNmhyaD6IaD9LEHViCP//////////AQAAAAAAAAAEAAAAAAAAAAIAAAAAAAAAAAAAIKImNEAwFjVkh7HfP5cAAAAAAAAAAAAAAABgbUABAAAAAAAAAAIAAAAAAAAAAwAAAAAAAAAEAAAAAAAAAAAAALB+FT5AQPX6QTHKnj9VAAAAAAAAAAAAAAAAYGBAAQAAAAAAAAD//////////////////////v////////8AAAAAAAAAwAAAAAAAAAAAVAAAAAAAAAAAAAAAACBgQAAAAAAAAAAA//////////////////////7/////////AAAAAAAAAMAAAAAAAAAAAAEAAAAAAAAAAAAAAAAAAEAAAAAAAAAAAP/////////////////////+/////////wAAAAAAAADAAAAAAAAAAABCAAAAAAAAAAAAAAAAAFpAAAAAAAAAAACVKQAAAAAAAABojmgrKYGUfZQoaC5oMWgySwVLAUsCh5RoNGg1aDZoWGg+iGg/SxB1Yg3/////////////////QA9W0zre3D9g+FSW4pDhP3FCSp5lRI8/9taGae6C7z8AAAAAAAAAAAAAAAAAAPA/AAAAAAAA8D8AAAAAAAAAAAAAAAAAAPA/AAAAAAAAAACVjAEAAAAAAAB1YmgcaB11YmVoHGgddWKMDGZlYXR1cmVfY29sc5RdlCiMDlN0cmlkZV9UaW1lX21zlIwLQ2FkZW5jZV9TUE2UjBBMb2FkX0ZsZXhpb25fZGVnlIwOTG9hZF9WYXJ1c19kZWeUjA1Ub3RhbF9ST01fZGVnlIwTVHJhbnNtaXNzaWJpbGl0eV9UcpSMDFJpc2VfVGltZV9tc5SMEkxvYWRfTGF0X0ZvcmNlX21zMpSMFFdvYmJsZV9WZWxvY2l0eV9kZWdzlIwTU3dpbmdfUGVha19WZWxfZGVnc5SMD0ZsZXhpb25fU3RkX0RldpSME1N0cmlkZV9UaW1lX1N0ZF9EZXaUZYwbc2FtcGxpbmdfcmF0ZV9hc3N1bXB0aW9uX2h6lEdAOQAAAAAAAIwNY2xhc3NfbWVhbmluZ5R9lChLAIwLTm9ybWFsIGdhaXSUSwGMNkxvY2tlZC1rbmVlIGFibm9ybWFsIGdhaXQgKHByb3RvdHlwZTsgTk9UIGNsaW5pY2FsIE9BKZR1dS4="

INTEGRATED_GAIT_MODEL_OBJECT, INTEGRATED_GAIT_MODEL_FEATURES = load_integrated_gait_model()


def predict_integrated_gait(samples):
    """Return live gait-pattern probability/features from calibrated ESP32 data."""
    if INTEGRATED_GAIT_MODEL_OBJECT is None:
        return None

    f = extract_integrated_gait_features(samples)
    if f.empty:
        return None

    cols = list(INTEGRATED_GAIT_MODEL_FEATURES)
    if not all(c in f.columns for c in cols):
        return None

    X = f[cols].replace([np.inf, -np.inf], np.nan).fillna(0)
    probs = INTEGRATED_GAIT_MODEL_OBJECT.predict_proba(X)[:, 1]

    positive_fraction = float(np.mean(probs >= 0.5)) if len(probs) else 0.0
    agreement = max(positive_fraction, 1.0 - positive_fraction) if len(probs) else 0.0
    return {
        "score": float(np.median(probs)),
        "mean": float(np.mean(probs)),
        "median": float(np.median(probs)),
        "agreement": float(agreement),
        "probability": float(np.median(probs)),
        "mean_probability": float(np.mean(probs)),
        "window_agreement": float(agreement),
        "stride_count": int(len(f)),
        "features": f
    }


class Dashboard:
    def __init__(self, root):
        self.root = root
        root.title("AI Knee OA | Personal Gait Screening")
        root.geometry("1240x800")
        root.minsize(1080,720)

        self.dark_mode = False
        self.lang = "English"
        self.q = queue.Queue()
        self.running = False
        self._alive = True
        self._after_ids = []
        self.test_active = False
        self.samples = []
        self.scores = []
        self.last_t = None
        self.registered_email = ""
        self.patient_email = ""
        self.research_items = []
        self.research_online = False
        self.model_agreement = tk.StringVar(value="--")
        self.trend_text = tk.StringVar(value="Baseline test")

        self.patient_id = tk.StringVar(value=next_patient_id())
        self.name = tk.StringVar()
        self.age = tk.StringVar()
        self.sex = tk.StringVar(value="Select")

        self.connection = tk.StringVar(value="● DISCONNECTED")
        self.status = tk.StringVar(value="Local AI model ready • Internet research is context-only")
        self.result = tk.StringVar(value="READY FOR TEST")
        self.risk = tk.StringVar(value="--")
        self.duration = tk.StringVar(value="0.0 s")
        self.nsamples = tk.StringVar(value="0")
        self.nwindows = tk.StringVar(value="0")
        self.steps = tk.StringVar(value="0")
        self.cadence = tk.StringVar(value="--")
        self.thigh_rms = tk.StringVar(value="--")
        self.shin_rms = tk.StringVar(value="--")
        self.ratio = tk.StringVar(value="--")

        self.colors = {}
        self.build_ui()

        # Navigation is added only AFTER the complete dashboard UI exists.
        # This prevents the dashboard from being accidentally cleared.
        nav = tk.Frame(self.root, bg=self.colors.get("bg", "#eef2f7"))
        nav.place(relx=1.0, x=-24, y=10, anchor="ne")
        tk.Button(nav, text="← Back", relief="flat", bg="#f2f4f7",
                  fg="#344054", command=self._nav_patient).pack(side="left", padx=3)
        tk.Button(nav, text="⌂ Home", relief="flat", bg="#f2f4f7",
                  fg="#344054", command=self._nav_login).pack(side="left", padx=3)
        tk.Button(nav, text="Logout", relief="flat", bg="#fee4e2",
                  fg="#b42318", command=self._nav_login).pack(side="left", padx=3)

        self.apply_theme()

        self._after_ids.append(self.root.after(100,self.process_queue))
        self._after_ids.append(self.root.after(300,self.connection_monitor))
        self._after_ids.append(self._schedule_graph())
        start_email_queue_worker(self.root)

    def t(self,key):
        return LANG[self.lang].get(key,key)

    # ---------------- UI ----------------

    def build_ui(self):
        self.header = tk.Frame(self.root)
        self.header.pack(fill="x",padx=24,pady=(52,8))

        self.left_head = tk.Frame(self.header)
        self.left_head.pack(side="left")

        self.title_label = tk.Label(
            self.left_head,text=self.t("title"),
            font=("Segoe UI",22,"bold")
        )
        self.title_label.pack(anchor="w")

        self.subtitle_label = tk.Label(
            self.left_head,text=self.t("subtitle"),
            font=("Segoe UI",10)
        )
        self.subtitle_label.pack(anchor="w",pady=(3,0))

        controls = tk.Frame(self.header)
        controls.pack(side="right",anchor="ne")

        self.lang_label=tk.Label(controls,text=self.t("language"),
                                 font=("Segoe UI",9,"bold"))
        self.lang_label.grid(row=0,column=0,padx=4)

        self.lang_box=ttk.Combobox(
            controls,values=list(LANG.keys()),state="readonly",width=12
        )
        self.lang_box.set("English")
        self.lang_box.grid(row=0,column=1,padx=4)
        self.lang_box.bind("<<ComboboxSelected>>",self.change_language)

        self.theme_btn=tk.Button(
            controls,text="☾",font=("Segoe UI",11,"bold"),
            width=3,command=self.toggle_theme
        )
        self.theme_btn.grid(row=0,column=2,padx=5)

        self.connection_label=tk.Label(
            controls,textvariable=self.connection,
            font=("Segoe UI",11,"bold")
        )
        self.connection_label.grid(row=1,column=0,columnspan=3,
                                   sticky="e",pady=(8,0))

        self.status_label=tk.Label(
            controls,textvariable=self.status,font=("Segoe UI",9)
        )
        self.status_label.grid(row=2,column=0,columnspan=3,
                               sticky="e",pady=(2,0))

        # Patient profile
        self.profile=tk.Frame(self.root,highlightthickness=1)
        self.profile.pack(fill="x",padx=24,pady=8)

        self.profile_title=tk.Label(self.profile,text=self.t("profile"),
                                    font=("Segoe UI",10,"bold"))
        self.profile_title.grid(row=0,column=0,columnspan=8,
                                sticky="w",padx=18,pady=(13,8))

        # IMPORTANT: fields are on their own row, so they are visible.
        self.labels={}
        self.entries={}

        fields=[("patient_id",0,True,14),
                ("name",2,False,22),
                ("age",4,False,10)]

        for key,col,readonly,width in fields:
            self.labels[key]=tk.Label(self.profile,text=self.t(key),
                                      font=("Segoe UI",9,"bold"))
            self.labels[key].grid(row=1,column=col,
                                  sticky="w",padx=(18 if col==0 else 10,3))

            self.entries[key]=ttk.Entry(
                self.profile,textvariable=getattr(self,key),
                width=width,state="readonly" if readonly else "normal"
            )
            self.entries[key].grid(row=2,column=col,
                                   padx=(18 if col==0 else 10,12),
                                   pady=(3,14),sticky="w")

        self.labels["sex"]=tk.Label(self.profile,text=self.t("sex"),
                                    font=("Segoe UI",9,"bold"))
        self.labels["sex"].grid(row=1,column=6,sticky="w",padx=(10,3))

        self.sex_box=ttk.Combobox(
            self.profile,textvariable=self.sex,
            values=[self.t("select"),self.t("male"),
                    self.t("female"),self.t("other")],
            state="readonly",width=14
        )
        self.sex_box.set(self.t("select"))
        self.sex_box.grid(row=2,column=6,padx=(10,18),
                          pady=(3,14),sticky="w")

        # Buttons are on row 3, below the fields.
        self.buttons=tk.Frame(self.profile)
        self.buttons.grid(row=3,column=0,columnspan=8,
                          sticky="w",padx=18,pady=(0,14))

        self.connect_btn=ttk.Button(self.buttons,
                                     text=self.t("connect"),
                                     command=self.connect)
        self.connect_btn.pack(side="left",padx=(0,8))

        self.start_btn=ttk.Button(self.buttons,text=self.t("start"),
                                  command=self.start_test)
        self.start_btn.pack(side="left",padx=4)

        self.end_btn=ttk.Button(self.buttons,text=self.t("end"),
                                command=self.end_test)
        self.end_btn.pack(side="left",padx=4)
        self.end_btn.state(["disabled"])

        self.new_btn=ttk.Button(self.buttons,text=self.t("new"),
                                command=self.new_profile)
        self.new_btn.pack(side="left",padx=8)

        # Result cards
        self.cards=tk.Frame(self.root)
        self.cards.pack(fill="x",padx=24,pady=8)

        self.card_frames=[]
        self.card_labels=[]
        for i,(key,var) in enumerate([
            ("risk",self.risk),("screen",self.result),
            ("duration",self.duration),("samples",self.nsamples)
        ]):
            frame=tk.Frame(self.cards,highlightthickness=1,height=110)
            frame.grid(row=0,column=i,padx=5,sticky="nsew")
            self.cards.grid_columnconfigure(i,weight=1)
            frame.pack_propagate(False)

            lab=tk.Label(frame,text=self.t(key),
                         font=("Segoe UI",9,"bold"))
            lab.pack(pady=(15,2))

            val=tk.Label(frame,textvariable=var,
                         font=("Segoe UI",17,"bold"),wraplength=240)
            val.pack(pady=5)

            self.card_frames.append(frame)
            self.card_labels.append(lab)
            if key=="screen":
                self.result_card_value=val

        # Bottom
        self.bottom=tk.Frame(self.root)
        self.bottom.pack(fill="both",expand=True,padx=24,pady=(3,18))

        self.summary=tk.Frame(self.bottom,highlightthickness=1,width=370)
        self.summary.pack(side="left",fill="y",padx=(0,10))
        self.summary.pack_propagate(False)

        self.summary_title=tk.Label(self.summary,text=self.t("summary"),
                                    font=("Segoe UI",10,"bold"))
        self.summary_title.pack(anchor="w",padx=18,pady=(15,10))

        self.summary_vars=[
            ("windows",self.nwindows),("steps",self.steps),
            ("cadence",self.cadence),("thigh",self.thigh_rms),
            ("shin",self.shin_rms),("ratio",self.ratio)
        ]
        self.summary_rows=[]
        for key,var in self.summary_vars:
            row=tk.Frame(self.summary)
            row.pack(fill="x",padx=18,pady=7)
            l=tk.Label(row,text=self.t(key),font=("Segoe UI",9))
            l.pack(side="left")
            v=tk.Label(row,textvariable=var,font=("Segoe UI",10,"bold"))
            v.pack(side="right")
            self.summary_rows.append((l,v))

        self.note=tk.Label(
            self.summary,text=self.t("note"),
            font=("Segoe UI",9),justify="left",
            padx=12,pady=10
        )
        self.note.pack(fill="x",padx=14,pady=(18,0))

        self.graphbox=tk.Frame(self.bottom,highlightthickness=1)
        self.graphbox.pack(side="left",fill="both",expand=True)

        self.signal_title=tk.Label(self.graphbox,text=self.t("signal"),
                                   font=("Segoe UI",10,"bold"))
        self.signal_title.pack(anchor="w",padx=16,pady=(15,4))

        legend=tk.Frame(self.graphbox)
        legend.pack(anchor="w",padx=16)

        self.thigh_legend=tk.Label(legend,text=self.t("thigh_leg"),
                                   font=("Segoe UI",9,"bold"))
        self.thigh_legend.pack(side="left",padx=(0,18))

        self.shin_legend=tk.Label(legend,text=self.t("shin_leg"),
                                  font=("Segoe UI",9,"bold"))
        self.shin_legend.pack(side="left")

        self.canvas=tk.Canvas(self.graphbox,highlightthickness=0)
        self.canvas.pack(fill="both",expand=True,padx=12,pady=10)

    # ---------------- THEME ----------------

    def _shutdown_dashboard(self):
        self._alive = False
        self.running = False
        self.test_active = False
        for aid in getattr(self, "_after_ids", []):
            try:
                self.root.after_cancel(aid)
            except Exception:
                pass
        self._after_ids = []

    def _nav_patient(self):
        self._shutdown_dashboard()
        _dashboard_nav_patient(self)

    def _nav_login(self):
        self._shutdown_dashboard()
        _dashboard_nav_login(self)

    def apply_theme(self):
        if self.dark_mode:
            bg="#101828"; panel="#182230"; text="#f2f4f7"
            muted="#98a2b3"; grid="#344054"; graph="#111927"
        else:
            bg="#eef2f7"; panel="#ffffff"; text="#101828"
            muted="#667085"; grid="#e6eaf0"; graph="#fcfdff"

        self.colors=dict(bg=bg,panel=panel,text=text,muted=muted,
                          grid=grid,graph=graph)

        self.root.configure(bg=bg)

        for f in [self.header,self.left_head,self.profile,self.buttons,
                  self.cards,self.bottom,self.summary,self.graphbox]:
            f.configure(bg=bg if f in [self.header,self.left_head,
                                       self.cards,self.bottom] else panel)

        for w in [
            self.title_label,self.subtitle_label,self.lang_label,
            self.connection_label,self.status_label,self.profile_title,
            *self.labels.values(),self.summary_title,self.note,
            self.signal_title,self.thigh_legend,self.shin_legend
        ]:
            w.configure(bg=bg if w in [
                self.title_label,self.subtitle_label,self.lang_label,
                self.connection_label,self.status_label
            ] else panel,fg=text if w not in [
                self.subtitle_label,self.status_label,self.note
            ] else muted)

        for f in self.card_frames:
            f.configure(bg=panel,highlightbackground="#344054" if self.dark_mode else "#d8dee8")
        for l in self.card_labels:
            l.configure(bg=panel,fg=muted)
        for v in self.card_labels:
            pass
        for row in self.summary_rows:
            row[0].configure(bg=panel,fg=muted)
            row[1].configure(bg=panel,fg=text)
        self.summary.configure(highlightbackground="#344054" if self.dark_mode else "#d8dee8")
        self.graphbox.configure(highlightbackground="#344054" if self.dark_mode else "#d8dee8")
        self.profile.configure(highlightbackground="#344054" if self.dark_mode else "#d8dee8")
        self.note.configure(bg="#202b3a" if self.dark_mode else "#f8fafc",
                            fg=muted)
        self.canvas.configure(bg=graph)
        self.theme_btn.configure(
            bg="#253247" if self.dark_mode else "#ffffff",
            fg="#f2f4f7" if self.dark_mode else "#344054",
            activebackground="#344054" if self.dark_mode else "#e8eef7"
        )
        self.result_card_value.configure(
            fg=("#16a34a" if self.result.get()=="HEALTHY-LIKE"
                else "#dc2626" if self.result.get()=="OA-RISK PATTERN"
                else text),
            bg=panel
        )

    def toggle_theme(self):
        self.dark_mode=not self.dark_mode
        self.theme_btn.configure(text="☀" if self.dark_mode else "☾")
        self.apply_theme()

    # ---------------- LANGUAGE ----------------

    def change_language(self,event=None):
        self.lang=self.lang_box.get()

        # Keep selected sex semantically unchanged.
        current_sex=self.sex.get()
        reverse={
            "Male":"male","Female":"female","Other":"other",
            "पुरुष":"male","महिला":"female","अन्य":"other",
            "পুৰুষ":"male","মহিলা":"female","অন্যান্য":"other",
            "পুরুষ":"male","মহিলা":"female","অন্যান্য":"other"
        }
        sex_key=reverse.get(current_sex,"select")

        self.title_label.configure(text=self.t("title"))
        self.subtitle_label.configure(text=self.t("subtitle"))
        self.lang_label.configure(text=self.t("language"))
        self.profile_title.configure(text=self.t("profile"))

        for key,label in self.labels.items():
            label.configure(text=self.t(key))

        self.sex_box.configure(values=[
            self.t("select"),self.t("male"),
            self.t("female"),self.t("other")
        ])
        self.sex.set(self.t(sex_key))

        self.connect_btn.configure(text=self.t("connect"))
        self.start_btn.configure(text=self.t("start"))
        self.end_btn.configure(text=self.t("end"))
        self.new_btn.configure(text=self.t("new"))

        keys=["risk","screen","duration","samples"]
        for i,key in enumerate(keys):
            self.card_labels[i].configure(text=self.t(key))

        self.summary_title.configure(text=self.t("summary"))
        for (key,_),(lab,_) in zip(self.summary_vars,self.summary_rows):
            lab.configure(text=self.t(key))

        self.note.configure(text=self.t("note"))
        self.signal_title.configure(text=self.t("signal"))
        self.thigh_legend.configure(text=self.t("thigh_leg"))
        self.shin_legend.configure(text=self.t("shin_leg"))

    # ---------------- CONNECTION ----------------

    def connect(self):
        threading.Thread(target=self.check_connection,daemon=True).start()

    def check_connection(self):
        try:
            with urllib.request.urlopen(f"http://{ESP32_IP}/info",timeout=2) as r:
                json.loads(r.read().decode())
            self.q.put(("connection",True))
            self.q.put(("status","ESP32 ready • calibrated"))
        except Exception:
            self.q.put(("connection",False))
            self.q.put(("status","Connect PC to Gait_ML_Collector Wi-Fi"))

    def connection_monitor(self):
        if not getattr(self, "_alive", True):
            return
        self.connect()
        self.root.after(1200,self.connection_monitor)

    # ---------------- TEST ----------------

    def start_test(self):
        if self.test_active:
            return

        if self.connection.get() != "● CONNECTED" and self.lang=="English":
            messagebox.showwarning(
                "ESP32 Not Connected",
                "Connect your PC to:\nGait_ML_Collector\n\n"
                "Password: password123\n\n"
                "Then open http://192.168.4.1/info"
            )
            return
        elif "CONNECTED" not in self.connection.get() and self.lang!="English":
            messagebox.showwarning("ESP32","Please connect the PC to ESP32 Wi-Fi.")
            return

        if not self.name.get().strip():
            messagebox.showwarning(self.t("name"),"Please enter the patient's name.")
            return

        if not self.age.get().strip().isdigit():
            messagebox.showwarning(self.t("age"),"Please enter a valid age.")
            return

        if self.sex.get() == self.t("select"):
            messagebox.showwarning(self.t("sex"),"Please select sex.")
            return

        self.samples=[]; self.scores=[]; self.last_t=None
        self.test_active=True; self.running=True

        self.risk.set("--"); self.result.set("TESTING...")
        self.duration.set("0.0 s"); self.nsamples.set("0")
        self.nwindows.set("0"); self.steps.set("0")
        self.cadence.set("--"); self.thigh_rms.set("--")
        self.shin_rms.set("--"); self.ratio.set("--")

        self.status.set("Walking test in progress...")
        self.start_btn.state(["disabled"])
        self.end_btn.state(["!disabled"])
        self.apply_theme()

        threading.Thread(target=self.collect_data,daemon=True).start()

    def collect_data(self):
        while self.running:
            try:
                with urllib.request.urlopen(f"http://{ESP32_IP}/data",timeout=1) as r:
                    d=json.loads(r.read().decode())

                t=d["t"]
                if t==self.last_t:
                    continue
                self.last_t=t

                # Only save active walking frames reported by ESP32.
                if d["w"]==1:
                    row=[t]+d["d"]
                    self.samples.append(row)

                    # AI prediction is performed at the end of the session by
                    # predict_integrated_gait(), using the embedded 12-feature model.

                self.q.put(("update",None))
            except Exception:
                self.q.put(("connection",False))
                self.q.put(("status","Wireless connection lost"))

    def end_test(self):
        if not self.test_active:
            return
        self.running=False
        self.test_active=False
        self.start_btn.state(["!disabled"])
        self.end_btn.state(["disabled"])
        self.status.set("Processing complete gait session...")
        self.root.after(300,self.finish_test)

    def finish_test(self):
        if not getattr(self, "_alive", True):
            return
        if len(self.samples)<WINDOW:
            self.result.set("INSUFFICIENT DATA")
            self.status.set("Test incomplete")
            self.apply_theme()
            messagebox.showwarning(
                "Insufficient Data",
                "Not enough active walking data.\n\n"
                "Perform a 30–60 second walking test."
            )
            return

        a=np.asarray(self.samples,dtype=float)
        elapsed=max(.001,(a[-1,0]-a[0,0])/1000)

        self.duration.set(f"{elapsed:.1f} s")
        self.nsamples.set(str(len(a)))
        self.nwindows.set(str(len(self.scores)))

        ta=mag(a[:,1],a[:,2],a[:,3])
        sa=mag(a[:,7],a[:,8],a[:,9])

        trms=float(np.sqrt(np.mean(ta**2)))
        srms=float(np.sqrt(np.mean(sa**2)))
        ratio=float(np.mean(ta/(sa+1e-8)))

        self.thigh_rms.set(f"{trms:.2f} m/s²")
        self.shin_rms.set(f"{srms:.2f} m/s²")
        self.ratio.set(f"{ratio:.3f}")

        threshold=np.mean(sa)+.5*np.std(sa)
        peaks=[]; last=-999
        for i in range(1,len(sa)-1):
            if (sa[i]>sa[i-1] and sa[i]>=sa[i+1] and
                sa[i]>threshold and i-last>15):
                peaks.append(i); last=i

        steps=len(peaks)
        cadence=steps/elapsed*60
        self.steps.set(str(steps))
        self.cadence.set(f"{cadence:.1f} /min")

        # PRIMARY AI: integrated 12-feature gait Random Forest.
        # The ESP32 already performs calibration; Python does not recalibrate.
        model_result = predict_integrated_gait(self.samples)

        if model_result:
            avg = float(model_result["score"])
            med = float(model_result["median"])
            self.model_agreement.set(f"{model_result['agreement']*100:.0f}%")
            self.risk.set(f"{avg*100:.1f}%")
            self.result.set(
                "OA-RISK PATTERN" if avg >= 0.50 else "HEALTHY-LIKE"
            )
            self.nwindows.set(str(model_result["stride_count"]))
            self.status.set(
                f"Gait AI analyzed {model_result['stride_count']} detected strides"
            )
        else:
            avg = med = float("nan")
            self.model_agreement.set("--")
            self.risk.set("--")
            self.result.set("INSUFFICIENT GAIT FEATURES")
            messagebox.showwarning(
                "Gait Features Not Detected",
                "The test contains insufficient detectable strides for the "
                "12-feature gait AI model.\n\n"
                "Please repeat a 30–60 second walking test with normal steps."
            )

        # Online research is context only; the local AI result above
        # remains the actual screening score.
        self.research_items, self.research_online = fetch_current_research()

        self.apply_theme()

        # Read previous tests for this patient before adding the new result.
        previous_tests=[]
        for item in os.listdir("."):
            if item.startswith("profile_") and item.endswith("_"):
                pass
        trend = {"direction":"baseline","delta":0.0,"text":"Baseline test — no previous patient test available."}

        # For a newly generated Patient ID, search previous profiles with same ID.
        prefix=f"profile_{self.patient_id.get()}_"
        previous_scores=[]
        for folder_name in os.listdir("."):
            if os.path.isdir(folder_name) and folder_name.startswith(prefix):
                sf=os.path.join(folder_name,"Test_Summary.csv")
                if os.path.exists(sf):
                    try:
                        with open(sf,encoding="utf-8") as ff:
                            for row in csv.reader(ff):
                                if len(row)>=2 and row[0]=="Average OA Risk Score":
                                    previous_scores.append(float(row[1]))
                    except Exception:
                        pass
        if np.isfinite(avg) and previous_scores:
            prev=previous_scores[-1]
            delta=avg-prev
            direction="increased" if delta>0.03 else "decreased" if delta<-0.03 else "stable"
            trend={"direction":direction,"delta":delta,
                   "text":f"Previous {prev*100:.1f}% → Latest {avg*100:.1f}% ({direction})."}

        folder=self.save_profile(
            a,avg,med,steps,cadence,elapsed,trms,srms,ratio,
            model_result=model_result,trend=trend,
            evidence=self.research_items,research_online=self.research_online
        )
        self.status.set(self.t("saved"))

        # Automatically email the completed report to the registered account.
        email_message = ""
        try:
            sent = send_report_email(
                self.patient_email,
                self.name.get(),
                self.patient_id.get(),
                folder
            )
            if sent:
                email_message = (
                    f"\n\nPDF report emailed to patient:\n{self.patient_email}"
                )
            else:
                queue_report_for_email(
                    self.patient_email,
                    self.name.get(),
                    self.patient_id.get(),
                    folder
                )
                email_message = (
                    "\n\nEmail could not be sent. "
                    "The PDF report is saved locally and queued safely.\n"
                    "It will be sent automatically when network access returns."
                )
        except Exception as email_error:
            queue_report_for_email(
                self.patient_email,
                self.name.get(),
                self.patient_id.get(),
                folder
            )
            email_message = (
                "\n\nEmail could not be sent. "
                "The PDF report is saved locally and queued safely.\n"
                "It will be sent automatically when network access returns."
            )

        messagebox.showinfo(
            "Patient Profile Created",
            f"Patient ID: {self.patient_id.get()}\n"
            f"Name: {self.name.get()}\n"
            f"Age: {self.age.get()}\n"
            f"Sex: {self.sex.get()}\n\n"
            f"Result: {self.result.get()}\n"
            f"Average OA Risk: {self.risk.get()}\n"
            f"Steps: {steps}\n"
            f"Cadence: {cadence:.1f} steps/min\n\n"
            f"Profile saved to:\n{folder}" + email_message
        )

    def create_ppt_report(self, folder, avg, med, steps, cadence, elapsed,
                          trms, srms, ratio, model_result=None, trend=None):
        """Create a real one-page PDF report. Kept under the old method name
        so the existing application flow does not need to change."""
        try:
            from reportlab.lib import colors
            from reportlab.lib.pagesizes import A4
            from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
            from reportlab.lib.enums import TA_CENTER
            from reportlab.lib.units import mm
            from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle

            pdf_path = os.path.join(
                os.path.abspath(folder),
                "AI_Knee_OA_Gait_Screening_Report.pdf"
            )

            doc = SimpleDocTemplate(
                pdf_path,
                pagesize=A4,
                rightMargin=18*mm,
                leftMargin=18*mm,
                topMargin=14*mm,
                bottomMargin=14*mm
            )

            styles = getSampleStyleSheet()
            title = ParagraphStyle(
                "ReportTitle", parent=styles["Title"],
                fontName="Helvetica-Bold", fontSize=18,
                leading=22, alignment=TA_CENTER, spaceAfter=4
            )
            subtitle = ParagraphStyle(
                "ReportSubtitle", parent=styles["Normal"],
                fontSize=8.5, textColor=colors.grey,
                alignment=TA_CENTER, spaceAfter=12
            )
            section = ParagraphStyle(
                "Section", parent=styles["Heading2"],
                fontName="Helvetica-Bold", fontSize=11,
                leading=14, spaceBefore=5, spaceAfter=6
            )
            body = ParagraphStyle(
                "Body", parent=styles["BodyText"],
                fontSize=8.5, leading=12
            )
            cell = ParagraphStyle(
                "Cell", parent=styles["BodyText"],
                fontSize=8, leading=10
            )
            cell_bold = ParagraphStyle(
                "CellBold", parent=cell, fontName="Helvetica-Bold"
            )

            story = []
            story.append(Paragraph("AI KNEE OA GAIT SCREENING REPORT", title))
            story.append(Paragraph(
                "Wearable IMU-based proof-of-concept screening", subtitle
            ))

            def make_table(data, widths):
                converted = []
                for row in data:
                    converted.append([
                        Paragraph(str(v), cell_bold if j == 0 else cell)
                        for j, v in enumerate(row)
                    ])
                t = Table(converted, colWidths=widths, hAlign="LEFT")
                t.setStyle(TableStyle([
                    ("GRID", (0,0), (-1,-1), 0.35, colors.HexColor("#d9d9d9")),
                    ("BACKGROUND", (0,0), (0,-1), colors.HexColor("#f2f2f2")),
                    ("VALIGN", (0,0), (-1,-1), "MIDDLE"),
                    ("LEFTPADDING", (0,0), (-1,-1), 5),
                    ("RIGHTPADDING", (0,0), (-1,-1), 5),
                    ("TOPPADDING", (0,0), (-1,-1), 4),
                    ("BOTTOMPADDING", (0,0), (-1,-1), 4),
                ]))
                return t

            page_width = A4[0] - 36*mm

            story.append(Paragraph("Patient Information", section))
            story.append(make_table([
                ["Patient ID", self.patient_id.get()],
                ["Name", self.name.get()],
                ["Age", self.age.get()],
                ["Sex", self.sex.get()],
                ["Test Date", datetime.now().strftime("%Y-%m-%d %H:%M:%S")],
                ["Test Duration", f"{elapsed:.2f} s"],
            ], [43*mm, page_width-43*mm]))

            story.append(Paragraph("AI Screening Result", section))
            agreement = (
                model_result.get("agreement", 0) * 100
                if isinstance(model_result, dict) else 0
            )
            story.append(make_table([
                ["Screening Result", self.result.get()],
                ["AI Risk Score", f"{avg*100:.1f}%"],
                ["Median Risk Score", f"{med*100:.1f}%"],
                ["AI Model", MODEL_NAME],
                ["AI Threshold", f"{MODEL_THRESHOLD:.2f}"],
                ["Window Agreement", f"{agreement:.1f}%"],
                ["Steps", str(steps)],
                ["Cadence", f"{cadence:.2f} steps/min"],
            ], [43*mm, page_width-43*mm]))

            story.append(Paragraph("Gait Feature Analysis", section))

            # Pull the 12 gait features from the complete test.
            # Use the median across all detected strides, not one final stride.
            feature_values = {}
            if isinstance(model_result, dict):
                latest_features = model_result.get("features")
                try:
                    if latest_features is not None and len(latest_features) > 0:
                        for k in INTEGRATED_GAIT_FEATURES:
                            if k in latest_features.columns:
                                vals = pd.to_numeric(
                                    latest_features[k], errors="coerce"
                                ).replace([np.inf, -np.inf], np.nan).dropna()
                                if len(vals):
                                    feature_values[k] = float(vals.median())
                except Exception as e:
                    print("Could not read gait features for PDF:", e)


            def fmt_feature(key, value):
                if value is None:
                    return "--"
                try:
                    v = float(value)
                    if key == "Stride_Time_ms":
                        return f"{v:.1f} ms"
                    if key == "Cadence_SPM":
                        return f"{v:.2f} steps/min"
                    if key in ("Load_Flexion_deg", "Load_Varus_deg", "Total_ROM_deg"):
                        return f"{v:.2f} deg"
                    if key == "Transmissibility_Tr":
                        return f"{v:.3f}"
                    if key == "Rise_Time_ms":
                        return f"{v:.1f} ms"
                    if key == "Load_Lat_Force_ms2":
                        return f"{v:.2f} m/s²"
                    if key == "Wobble_Velocity_degs":
                        return f"{v:.2f} deg/s"
                    if key == "Swing_Peak_Vel_degs":
                        return f"{v:.2f} deg/s"
                    if key in ("Flexion_Std_Dev",):
                        return f"{v:.2f} deg"
                    if key == "Stride_Time_Std_Dev":
                        return f"{v:.2f} ms"
                    return f"{v:.2f}"
                except Exception:
                    return str(value)

            feature_rows = [
                ["Feature", "Measured Value"],
                ["Stride Time", fmt_feature("Stride_Time_ms", feature_values.get("Stride_Time_ms"))],
                ["Cadence", fmt_feature("Cadence_SPM", feature_values.get("Cadence_SPM"))],
                ["Loading Knee Flexion", fmt_feature("Load_Flexion_deg", feature_values.get("Load_Flexion_deg"))],
                ["Varus Deviation", fmt_feature("Load_Varus_deg", feature_values.get("Load_Varus_deg"))],
                ["Total Knee ROM", fmt_feature("Total_ROM_deg", feature_values.get("Total_ROM_deg"))],
                ["Transmissibility", fmt_feature("Transmissibility_Tr", feature_values.get("Transmissibility_Tr"))],
                ["Rise Time", fmt_feature("Rise_Time_ms", feature_values.get("Rise_Time_ms"))],
                ["Lateral Acceleration", fmt_feature("Load_Lat_Force_ms2", feature_values.get("Load_Lat_Force_ms2"))],
                ["Wobble Velocity", fmt_feature("Wobble_Velocity_degs", feature_values.get("Wobble_Velocity_degs"))],
                ["Swing Velocity", fmt_feature("Swing_Peak_Vel_degs", feature_values.get("Swing_Peak_Vel_degs"))],
                ["Flexion Variability", fmt_feature("Flexion_Std_Dev", feature_values.get("Flexion_Std_Dev"))],
                ["Stride-Time Variability", fmt_feature("Stride_Time_Std_Dev", feature_values.get("Stride_Time_Std_Dev"))],
            ]

            ft = Table(
                [[Paragraph(str(v), cell_bold if r == 0 or c == 0 else cell)
                  for c, v in enumerate(row)]
                 for r, row in enumerate(feature_rows)],
                colWidths=[80*mm, page_width-80*mm],
                hAlign="LEFT"
            )
            ft.setStyle(TableStyle([
                ("GRID", (0,0), (-1,-1), 0.35, colors.HexColor("#d9d9d9")),
                ("BACKGROUND", (0,0), (-1,0), colors.HexColor("#e9ecef")),
                ("BACKGROUND", (0,1), (0,-1), colors.HexColor("#f2f2f2")),
                ("VALIGN", (0,0), (-1,-1), "MIDDLE"),
                ("LEFTPADDING", (0,0), (-1,-1), 5),
                ("RIGHTPADDING", (0,0), (-1,-1), 5),
                ("TOPPADDING", (0,0), (-1,-1), 3),
                ("BOTTOMPADDING", (0,0), (-1,-1), 3),
            ]))
            story.append(ft)

            story.append(Paragraph("Interpretation", section))
            story.append(Paragraph(
                "This is a proof-of-concept AI-based wearable screening result. "
                "It identifies gait patterns associated with knee osteoarthritis "
                "and is not a clinical diagnosis. The result should be used as "
                "a screening/risk flag for further clinical evaluation.",
                body
            ))

            story.append(Paragraph("Model & Data Context", section))
            story.append(Paragraph(
                "The system uses synchronized thigh and shin IMU motion data and "
                "a local Random Forest gait-pattern model. Online research, when "
                "available, is informational context only and does not alter the "
                "screening score.",
                body
            ))

            doc.build(story)
            return pdf_path

        except Exception as e:
            print("PDF report creation failed:", e)
            return None

    def save_profile(self,a,avg,med,steps,cadence,elapsed,trms,srms,ratio,
                      model_result=None,trend=None,evidence=None,research_online=False):
        pid=self.patient_id.get()
        stamp=datetime.now().strftime("%Y%m%d_%H%M%S")
        folder=os.path.abspath(f"profile_{pid}_{stamp}")
        os.makedirs(folder,exist_ok=True)

        with open(os.path.join(folder,"Raw_Walking_Data.csv"),"w",newline="") as f:
            w=csv.writer(f)
            w.writerow([
                "Timestamp_ms","Thigh_Acc_X","Thigh_Acc_Y","Thigh_Acc_Z",
                "Thigh_Gyr_X","Thigh_Gyr_Y","Thigh_Gyr_Z",
                "Shin_Acc_X","Shin_Acc_Y","Shin_Acc_Z",
                "Shin_Gyr_X","Shin_Gyr_Y","Shin_Gyr_Z"
            ])
            w.writerows(a.tolist())

        with open(os.path.join(folder,"Test_Summary.csv"),"w",newline="") as f:
            w=csv.writer(f)
            w.writerow(["Parameter","Value"])
            w.writerow(["Patient ID",pid])
            w.writerow(["Name",self.name.get()])
            w.writerow(["Age",self.age.get()])
            w.writerow(["Sex",self.sex.get()])
            w.writerow(["Test Date",datetime.now().strftime("%Y-%m-%d %H:%M:%S")])
            w.writerow(["Test Duration (s)",round(elapsed,2)])
            w.writerow(["Walking Samples",len(a)])
            w.writerow(["AI Windows",len(self.scores)])
            w.writerow(["AI Model",MODEL_NAME])
            w.writerow(["AI Threshold",MODEL_THRESHOLD])
            w.writerow(["Average OA Risk Score",round(avg,4) if np.isfinite(avg) else ""])
            w.writerow(["Median OA Risk Score",round(med,4) if np.isfinite(med) else ""])
            if model_result:
                w.writerow(["AI Window Agreement",round(model_result["agreement"],4)])
                w.writerow(["AI Mean Window Score",round(model_result["mean"],4)])
                w.writerow(["AI Median Window Score",round(model_result["median"],4)])
            if trend:
                w.writerow(["Longitudinal Trend",trend["direction"]])
                w.writerow(["Trend Delta",round(trend["delta"],4)])
            w.writerow(["Online Research Available",research_online])
            w.writerow(["Final Screening Result",self.result.get()])
            if isinstance(model_result, dict) and model_result.get("features") is not None:
                try:
                    w.writerow(["Detected Gait Strides", int(len(model_result["features"]))])
                except Exception:
                    pass
            w.writerow(["Steps",steps])
            w.writerow(["Cadence (steps/min)",round(cadence,2)])
            w.writerow(["Thigh Acc RMS",round(trms,3)])
            w.writerow(["Shin Acc RMS",round(srms,3)])
            w.writerow(["Thigh/Shin Acc Ratio",round(ratio,4)])

            # Store the same 12 gait features used by the integrated AI model.
            if isinstance(model_result, dict) and model_result.get("features") is not None:
                try:
                    gf = model_result["features"]
                    for key in INTEGRATED_GAIT_FEATURES:
                        if key in gf.columns and len(gf):
                            vals = pd.to_numeric(gf[key], errors="coerce").dropna()
                            if len(vals):
                                w.writerow([
                                    f"Gait Feature - {key}",
                                    round(float(vals.median()), 4)
                                ])
                except Exception as e:
                    print("Could not save gait features:", e)

        with open(os.path.join(folder,"AI_Research_Context.json"),"w",encoding="utf-8") as f:
            json.dump({
                "online_refresh": bool(research_online),
                "retrieved_at": datetime.now().isoformat(),
                "items": evidence or [],
                "note": "Research context is informational only and does not alter the local AI screening score."
            }, f, indent=2)

        with open(os.path.join(folder,"Patient_Profile.txt"),"w",encoding="utf-8") as f:
            f.write("AI KNEE OA GAIT SCREENING PROFILE\n")
            f.write("="*48+"\n\n")
            f.write(f"Patient ID: {pid}\nName: {self.name.get()}\n")
            f.write(f"Age: {self.age.get()}\nSex: {self.sex.get()}\n")
            f.write(f"Test Date: {datetime.now():%Y-%m-%d %H:%M:%S}\n\n")
            f.write(f"Test duration: {elapsed:.2f} seconds\n")
            f.write(f"Walking samples: {len(a)}\nAI windows: {len(self.scores)}\n")
            if np.isfinite(avg):
                f.write(f"Average OA risk score: {avg*100:.1f}%\n")
                f.write(f"Median OA risk score: {med*100:.1f}%\n")
            f.write(f"AI model: {MODEL_NAME}\n")
            f.write(f"AI threshold: {MODEL_THRESHOLD:.2f}\n")
            f.write(f"Final screening result: {self.result.get()}\n")
            if model_result:
                f.write(f"Window agreement: {model_result['agreement']*100:.0f}%\n")
            if trend:
                f.write(f"Longitudinal trend: {trend['text']}\n")
            f.write(f"Online research refreshed: {research_online}\n")
            f.write(f"Steps: {steps}\nCadence: {cadence:.1f} steps/min\n")
            f.write(f"Thigh Acc RMS: {trms:.3f} m/s²\n")
            f.write(f"Shin Acc RMS: {srms:.3f} m/s²\n")
            f.write(f"Thigh/Shin Acc Ratio: {ratio:.4f}\n\n")
            f.write("NOTE: Proof-of-concept screening; not a clinical diagnosis.\n")

        self.create_ppt_report(
            folder, avg, med, steps, cadence, elapsed, trms, srms, ratio,
            model_result=model_result, trend=trend
        )

        return folder

    def new_profile(self):
        if self.test_active:
            messagebox.showwarning("Test Running",
                                   "End the current test first.")
            return

        self.patient_id.set(next_patient_id())
        self.name.set(""); self.age.set("")
        self.sex.set(self.t("select"))

        self.samples=[]; self.scores=[]; self.last_t=None
        self.risk.set("--"); self.result.set(self.t("ready"))
        self.duration.set("0.0 s"); self.nsamples.set("0")
        self.nwindows.set("0"); self.steps.set("0")
        self.cadence.set("--"); self.thigh_rms.set("--")
        self.shin_rms.set("--"); self.ratio.set("--")
        self.status.set(self.t("new_ready"))
        self.apply_theme()

    # ---------------- GRAPH ----------------

    def _schedule_graph(self):
        if not getattr(self, "_alive", True):
            return
        try:
            self._after_ids.append(self.root.after(500, self.draw_graph))
        except tk.TclError:
            pass

    def draw_graph(self):
        if not getattr(self, "_alive", True):
            return
        try:
            if not self.canvas.winfo_exists():
                return
        except tk.TclError:
            return
        try:
            self.canvas.delete("all")
        except tk.TclError:
            return
        w=self.canvas.winfo_width(); h=self.canvas.winfo_height()

        if w<100 or h<100:
            self._schedule_graph()
            return

        if len(self.samples)<2:
            self.canvas.create_text(
                w//2,h//2,text=self.t("start_walk"),
                font=("Segoe UI",13),fill=self.colors.get("muted","#98a2b3")
            )
            self._schedule_graph()
            return

        a=np.asarray(self.samples[-350:],dtype=float)
        ta=mag(a[:,1],a[:,2],a[:,3])
        sa=mag(a[:,7],a[:,8],a[:,9])

        lo=float(min(ta.min(),sa.min()))
        hi=float(max(ta.max(),sa.max()))
        if hi-lo<1e-6: hi=lo+1

        left,right,top,bottom=35,15,20,25

        for k in range(5):
            y=top+k*(h-top-bottom)/4
            self.canvas.create_line(
                left,y,w-right,y,fill=self.colors.get("grid","#e6eaf0")
            )

        def points(values):
            return [
                (left+i/max(1,len(values)-1)*(w-left-right),
                 h-bottom-(v-lo)/(hi-lo)*(h-top-bottom))
                for i,v in enumerate(values)
            ]

        self.canvas.create_line(points(ta),fill="#2563eb",width=2)
        self.canvas.create_line(points(sa),fill="#dc2626",width=2)

        self._schedule_graph()

    # ---------------- QUEUE ----------------

    def process_queue(self):
        if not getattr(self, "_alive", True):
            return
        try:
            while True:
                typ,val=self.q.get_nowait()

                if typ=="status":
                    self.status.set(val)

                elif typ=="connection":
                    if val:
                        self.connection.set(self.t("connected"))
                        self.connection_label.configure(fg="#16a34a")
                    else:
                        self.connection.set(self.t("disconnected"))
                        self.connection_label.configure(fg="#dc3545")

                elif typ=="update":
                    self.nsamples.set(str(len(self.samples)))
                    self.nwindows.set(str(len(self.scores)))

                    if self.test_active and self.samples:
                        elapsed=(self.samples[-1][0]-self.samples[0][0])/1000
                        self.duration.set(f"{max(0,elapsed):.1f} s")
                        if self.scores:
                            self.risk.set(f"{np.mean(self.scores)*100:.1f}%")

        except queue.Empty:
            pass

        self.root.after(100,self.process_queue)







# ============================================================
# EMAIL REPORT CONFIGURATION
# ============================================================
# Set these Windows environment variables before running:
#   OA_SMTP_EMAIL       = sender email address
#   OA_SMTP_PASSWORD    = SMTP/App password
#   OA_SMTP_SERVER      = smtp.gmail.com (default)
#   OA_SMTP_PORT        = 587 (default)
#
# For Gmail, use a Google App Password, NOT your normal password.
# The registered username/email of the logged-in operator receives
# the completed patient report.
# ============================================================
import os
import smtplib
from email.message import EmailMessage

def send_report_email(recipient, patient_name, patient_id, folder):
    """Email exactly one attachment: the real PDF report."""
    try:
        pdf_path = os.path.join(
            os.path.abspath(folder),
            "AI_Knee_OA_Gait_Screening_Report.pdf"
        )

        if not os.path.isfile(pdf_path):
            print("Email skipped: PDF report not found:", pdf_path)
            return False

        sender = os.getenv("OA_SMTP_EMAIL", SMTP_EMAIL)
        password = os.getenv("OA_SMTP_PASSWORD", SMTP_PASSWORD)
        smtp_host = os.getenv("OA_SMTP_SERVER", SMTP_SERVER)
        smtp_port = int(os.getenv("OA_SMTP_PORT", str(SMTP_PORT)))

        if not recipient:
            print("Email skipped: patient email is empty.")
            return False
        if not sender or not password:
            print("Email skipped: OA_SMTP_EMAIL/OA_SMTP_PASSWORD not configured.")
            return False

        msg = EmailMessage()
        msg["Subject"] = "AI Knee OA Gait Screening Report"
        msg["From"] = sender
        msg["To"] = recipient
        msg.set_content(
            f"Dear {patient_name or 'Patient'},\n\n"
            "Please find your AI Knee OA Gait Screening PDF report attached.\n\n"
            "Regards,\nAI Knee OA Gait Screening System"
        )

        # IMPORTANT: exactly one attachment, and it is a real PDF.
        with open(pdf_path, "rb") as f:
            msg.add_attachment(
                f.read(),
                maintype="application",
                subtype="pdf",
                filename="AI_Knee_OA_Gait_Screening_Report.pdf"
            )

        with smtplib.SMTP(smtp_host, smtp_port, timeout=30) as server:
            server.starttls()
            server.login(sender, password)
            server.send_message(msg)

        print("EMAIL SENT: PDF ONLY")
        return True

    except Exception as e:
        print(f"Email sending failed: {e}")
        return False


def queue_report_for_email(recipient, patient_name, patient_id, folder):
    os.makedirs(EMAIL_QUEUE_DIR, exist_ok=True)
    safe_id=re.sub(r"[^A-Za-z0-9_.-]","_",patient_id or "patient")
    stamp=datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    path=os.path.abspath(os.path.join(EMAIL_QUEUE_DIR,f"{safe_id}_{stamp}.json"))
    job={"recipient":recipient,"patient_name":patient_name,"patient_id":patient_id,
         "folder":os.path.abspath(folder),"created":datetime.now().isoformat(),
         "attempts":0,"last_error":""}
    with open(path,"w",encoding="utf-8") as f: json.dump(job,f,indent=2)
    print("EMAIL QUEUED:",path)
    return path

def send_pending_reports():
    os.makedirs(EMAIL_QUEUE_DIR,exist_ok=True)
    sent=remaining=0
    for fn in sorted(os.listdir(EMAIL_QUEUE_DIR)):
        if not fn.endswith(".json"): continue
        path=os.path.join(EMAIL_QUEUE_DIR,fn)
        try:
            with open(path,encoding="utf-8") as f: job=json.load(f)
            recipient=job.get("recipient","").strip()
            folder=job.get("folder","").strip()
            if not recipient or "@" not in recipient: raise RuntimeError("Invalid queued email address")
            if not os.path.isdir(folder): raise RuntimeError("Saved report folder is missing")
            send_report_email(recipient,job.get("patient_name",""),job.get("patient_id",""),folder)
            os.remove(path)
            sent+=1
            print("QUEUED EMAIL SENT:",fn)
        except Exception as e:
            remaining+=1
            try:
                with open(path,encoding="utf-8") as f: job=json.load(f)
                job["attempts"]=int(job.get("attempts",0))+1
                job["last_error"]=str(e)
                with open(path,"w",encoding="utf-8") as f: json.dump(job,f,indent=2)
            except Exception: pass
            print("QUEUED EMAIL STILL PENDING:",fn,e)
    return sent,remaining

def start_email_queue_worker(root):
    def check():
        try:
            sent,remaining=send_pending_reports()
            if sent: print(f"AUTO SYNC: {sent} report(s) sent.")
            if remaining: print(f"AUTO SYNC: {remaining} report(s) remain queued.")
        except Exception as e: print("QUEUE WORKER:",e)
        root.after(15000,check)
    root.after(3000,check)


# ============================================================
# APPLICATION PAGE FLOW
# LOGIN -> PREVIOUS TESTS -> PATIENT DETAILS -> GAIT TEST
# ============================================================

USERS_FILE = "oa_users.json"

def _hash_password(password, salt=None):
    import hashlib, secrets
    salt = salt or secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac(
        "sha256", password.encode(), salt.encode(), 120000
    ).hex()
    return salt, digest

def _load_users():
    try:
        import json
        with open(USERS_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}

def _save_users(users):
    import json
    with open(USERS_FILE, "w", encoding="utf-8") as f:
        json.dump(users, f, indent=2)

def _get_profiles():
    result = []
    for folder in os.listdir("."):
        if not (os.path.isdir(folder) and folder.startswith("profile_P")):
            continue
        summary = os.path.join(folder, "Test_Summary.csv")
        if not os.path.exists(summary):
            continue

        d = {"folder": folder, "Patient ID": "", "Name": "",
             "Age": "", "Sex": "", "Test Date": "",
             "Average OA Risk Score": "", "Final Screening Result": ""}
        try:
            with open(summary, newline="", encoding="utf-8") as f:
                for row in csv.reader(f):
                    if len(row) >= 2 and row[0] in d:
                        d[row[0]] = row[1]
            result.append(d)
        except Exception:
            pass
    result.sort(key=lambda x: x["Test Date"], reverse=True)
    return result


class LoginPage:
    def __init__(self, root):
        self.root = root
        self.users = _load_users()
        self.mode = "login"
        self.username = tk.StringVar()
        self.password = tk.StringVar()
        self.confirm = tk.StringVar()
        self.show = False
        self.lang = "English"

        root.title("AI Knee OA | Secure Access")
        root.geometry("1000x620")
        root.minsize(850, 550)
        self.render()

    def render(self):
        for w in self.root.winfo_children():
            w.destroy()
        self.root.configure(bg="#eef2f7")

        # First-page language selector: dedicated top-right area, no overlap.
        langbar = tk.Frame(self.root, bg="#eef2f7")
        langbar.place(relx=1.0, x=-28, y=12, anchor="ne")
        tk.Label(
            langbar, text="Language", bg="#eef2f7", fg="#344054",
            font=("Segoe UI", 9, "bold")
        ).pack(side="left", padx=(0, 6))
        self.login_lang_box = ttk.Combobox(
            langbar, values=list(LANG.keys()), state="readonly", width=12
        )
        self.login_lang_box.set(self.lang)
        self.login_lang_box.pack(side="left")
        self.login_lang_box.bind("<<ComboboxSelected>>", self.change_login_language)

        left = tk.Frame(self.root, bg="#123b63", width=390)
        left.pack(side="left", fill="y")
        left.pack_propagate(False)

        tk.Label(left, text="AI", bg="#123b63", fg="white",
                 font=("Segoe UI", 54, "bold")).pack(pady=(100,0))
        tk.Label(left, text="KNEE OA", bg="#123b63", fg="white",
                 font=("Segoe UI", 27, "bold")).pack()
        tk.Label(left, text="GAIT SCREENING", bg="#123b63", fg="#b9d9f7",
                 font=("Segoe UI", 16, "bold")).pack()
        tk.Label(left,
                 text="Wearable AI-based gait analysis\nfor early screening support",
                 bg="#123b63", fg="#dcecff",
                 font=("Segoe UI", 11), justify="center").pack(pady=20)

        right = tk.Frame(self.root, bg="white")
        right.pack(side="left", fill="both", expand=True)

        card = tk.Frame(right, bg="white")
        card.pack(expand=True, padx=70)

        title = "Welcome Back" if self.mode == "login" else "Create Account"
        sub = ("Sign in to access the screening system"
               if self.mode == "login" else
               "Register a new system user")

        tk.Label(card, text=title, bg="white", fg="#101828",
                 font=("Segoe UI", 25, "bold")).pack(anchor="w")
        tk.Label(card, text=sub, bg="white", fg="#667085",
                 font=("Segoe UI", 10)).pack(anchor="w", pady=(5,25))

        self._label(card, "Username / Email")
        ttk.Entry(card, textvariable=self.username,
                  width=40, font=("Segoe UI",11)).pack(fill="x", ipady=5, pady=(4,15))

        self._label(card, "Password")
        pr = tk.Frame(card, bg="white")
        pr.pack(fill="x", pady=(4,15))
        self.pass_entry = ttk.Entry(pr, textvariable=self.password,
                                    width=33, show="•",
                                    font=("Segoe UI",11))
        self.pass_entry.pack(side="left", fill="x", expand=True, ipady=5)
        tk.Button(pr, text="Show", width=6, relief="flat",
                  command=self.toggle_show).pack(side="right", padx=(6,0), ipady=4)

        if self.mode == "register":
            self._label(card, "Confirm Password")
            ttk.Entry(card, textvariable=self.confirm,
                      width=40, show="•",
                      font=("Segoe UI",11)).pack(fill="x", ipady=5, pady=(4,18))

        tk.Button(card,
                  text="SIGN IN" if self.mode=="login" else "CREATE ACCOUNT",
                  bg="#1769aa", fg="white", relief="flat",
                  font=("Segoe UI",10,"bold"),
                  command=self.submit).pack(fill="x", ipady=10, pady=(0,15))

        tk.Button(card,
                  text=("Don't have an account?  Register"
                        if self.mode=="login" else
                        "Already have an account?  Sign in"),
                  bg="white", fg="#1769aa", relief="flat",
                  font=("Segoe UI",9,"bold"),
                  command=self.switch).pack()

        self.pass_entry.bind("<Return>", lambda e: self.submit())

    def change_login_language(self, event=None):
        self.lang = self.login_lang_box.get()
        # Keep the first-page control functional and remember the selection
        # for the next page. The existing Dashboard has its own language UI.
        self.render()

    def _label(self, parent, text):
        tk.Label(parent, text=text, bg="white", fg="#344054",
                 font=("Segoe UI",9,"bold")).pack(anchor="w")

    def toggle_show(self):
        self.show = not self.show
        self.pass_entry.configure(show="" if self.show else "•")

    def switch(self):
        self.mode = "register" if self.mode=="login" else "login"
        self.password.set("")
        self.confirm.set("")
        self.render()

    def submit(self):
        u = self.username.get().strip().lower()
        p = self.password.get()

        if not u:
            messagebox.showwarning("Account", "Enter username or email.")
            return
        if len(p) < 6:
            messagebox.showwarning("Password", "Password must be at least 6 characters.")
            return

        if self.mode == "register":
            if u in self.users:
                messagebox.showwarning("Register", "Account already exists.")
                return
            if p != self.confirm.get():
                messagebox.showwarning("Register", "Passwords do not match.")
                return
            salt, digest = _hash_password(p)
            self.users[u] = {"salt": salt, "password_hash": digest}
            _save_users(self.users)
            messagebox.showinfo("Success", "Account created. Please sign in.")
            self.mode = "login"
            self.password.set("")
            self.confirm.set("")
            self.render()
        else:
            rec = self.users.get(u)
            if not rec:
                messagebox.showerror("Login Failed", "Account not found. Please register.")
                return
            _, digest = _hash_password(p, rec["salt"])
            if digest != rec["password_hash"]:
                messagebox.showerror("Login Failed", "Incorrect username or password.")
                return
            HistoryPage(self.root, u)


class HistoryPage:
    def __init__(self, root, username):
        self.root = root
        self.username = username
        self.root.title("AI Knee OA | Previous Tests")
        self.render()
        self.add_navigation()

    def add_navigation(self):
        bar = tk.Frame(self.root, bg="#eef2f7")
        bar.place(relx=1.0, x=-30, y=10, anchor="ne")
        tk.Button(bar, text="← Back", relief="flat", bg="white", fg="#344054",
                  command=lambda: LoginPage(self.root)).pack(side="left", padx=3)
        tk.Button(bar, text="⌂ Home", relief="flat", bg="white", fg="#344054",
                  command=lambda: LoginPage(self.root)).pack(side="left", padx=3)
        tk.Button(bar, text="Logout", relief="flat", bg="#fee4e2", fg="#b42318",
                  command=lambda: LoginPage(self.root)).pack(side="left", padx=3)

    def render(self):
        for w in self.root.winfo_children():
            w.destroy()
        self.root.configure(bg="#eef2f7")

        head = tk.Frame(self.root, bg="#eef2f7")
        head.pack(fill="x", padx=30, pady=(55,12))

        tk.Label(head, text="PATIENT SCREENING",
                 bg="#eef2f7", fg="#101828",
                 font=("Segoe UI",24,"bold")).pack(anchor="w")
        tk.Label(head,
                 text="Previous tests and patient records",
                 bg="#eef2f7", fg="#667085",
                 font=("Segoe UI",10)).pack(anchor="w")

        action = tk.Frame(self.root, bg="white",
                          highlightthickness=1,
                          highlightbackground="#d8dee8")
        action.pack(fill="x", padx=30, pady=8)

        tk.Label(action, text="START A NEW TEST",
                 bg="white", fg="#101828",
                 font=("Segoe UI",13,"bold")).pack(side="left", padx=18, pady=18)
        tk.Button(action, text="+  NEW TEST",
                  bg="#1769aa", fg="white", relief="flat",
                  font=("Segoe UI",10,"bold"),
                  command=lambda: PatientDetailsPage(self.root, self.username)
                  ).pack(side="right", padx=18, pady=10, ipadx=12, ipady=7)
        tk.Button(action,text="SYNC PENDING EMAILS",bg="#f2f4f7",fg="#344054",
                  relief="flat",font=("Segoe UI",9,"bold"),
                  command=self.manual_sync).pack(side="right",padx=5,pady=10,ipadx=8,ipady=7)

        panel = tk.Frame(self.root, bg="white",
                         highlightthickness=1,
                         highlightbackground="#d8dee8")
        panel.pack(fill="both", expand=True, padx=30, pady=(8,25))

        profiles = _get_profiles()
        tk.Label(panel, text=f"PREVIOUS TESTS  •  {len(profiles)} RECORD(S)",
                 bg="white", fg="#101828",
                 font=("Segoe UI",12,"bold")).pack(
                     anchor="w", padx=18, pady=(16,10))

        wrap = tk.Frame(panel, bg="white")
        wrap.pack(fill="both", expand=True, padx=15, pady=(0,15))

        cols=("id","name","age","sex","date","risk","result")
        tree=ttk.Treeview(wrap, columns=cols, show="headings")
        self.tree=tree
        names={"id":"Patient ID","name":"Name","age":"Age","sex":"Sex",
               "date":"Test Date","risk":"OA Risk","result":"Result"}
        widths={"id":90,"name":150,"age":60,"sex":90,
                "date":175,"risk":100,"result":180}
        for c in cols:
            tree.heading(c,text=names[c])
            tree.column(c,width=widths[c],anchor="center")

        scroll=ttk.Scrollbar(wrap,orient="vertical",command=tree.yview)
        tree.configure(yscrollcommand=scroll.set)
        tree.pack(side="left",fill="both",expand=True)
        scroll.pack(side="right",fill="y")

        for p in profiles:
            risk=p["Average OA Risk Score"]
            risk_text=(f"{float(risk)*100:.1f}%" if risk else "--")
            tree.insert("", "end", values=(
                p["Patient ID"],p["Name"],p["Age"],p["Sex"],
                p["Test Date"],risk_text,p["Final Screening Result"] or "--"
            ), tags=(p["folder"],))

        tree.bind("<Double-1>", self.view)

        bottom=tk.Frame(panel,bg="white")
        bottom.pack(fill="x",padx=18,pady=(0,15))
        tk.Button(bottom,text="VIEW SELECTED TEST",
                  bg="#f2f4f7",fg="#344054",relief="flat",
                  font=("Segoe UI",9,"bold"),
                  command=self.view).pack(side="right")

    def manual_sync(self):
        sent,remaining=send_pending_reports()
        if sent:
            messagebox.showinfo("Email Sync",f"{sent} queued report(s) sent.\n{remaining} remain queued.")
        elif remaining:
            messagebox.showwarning("Email Sync",f"{remaining} report(s) remain queued.\nCheck internet and Gmail App Password.")
        else:
            messagebox.showinfo("Email Sync","No pending email reports.")

    def view(self, event=None):
        sel=self.tree.selection()
        if not sel:
            messagebox.showinfo("Previous Test","Select a test first.")
            return
        folder=self.tree.item(sel[0])["tags"][0]
        summary=os.path.join(folder,"Test_Summary.csv")
        if not os.path.exists(summary):
            messagebox.showerror("Error","Summary file not found.")
            return

        lines=[]
        with open(summary,encoding="utf-8") as f:
            for row in csv.reader(f):
                if len(row)>=2:
                    lines.append(f"{row[0]}: {row[1]}")

        win=tk.Toplevel(self.root)
        win.title("Previous Test Profile")
        win.geometry("650x600")
        tk.Label(win,text="PREVIOUS TEST PROFILE",
                 font=("Segoe UI",18,"bold")).pack(anchor="w",padx=25,pady=20)
        txt=tk.Text(win,font=("Consolas",10),relief="flat")
        txt.pack(fill="both",expand=True,padx=25,pady=10)
        txt.insert("1.0","\n".join(lines))
        txt.configure(state="disabled")
        tk.Button(win,text="CLOSE",command=win.destroy,
                  bg="#1769aa",fg="white",relief="flat").pack(pady=15,ipadx=20,ipady=6)


class PatientDetailsPage:
    def __init__(self, root, username):
        self.root=root
        self.username=username
        self.patient_id=tk.StringVar(value=next_patient_id())
        self.name=tk.StringVar()
        self.age=tk.StringVar()
        self.email=tk.StringVar()
        self.sex=tk.StringVar(value="Select")
        self.render()
        self.add_navigation()

    def add_navigation(self):
        bar = tk.Frame(self.root, bg="#eef2f7")
        bar.place(relx=1.0, x=-30, y=10, anchor="ne")
        tk.Button(bar,text="← Back",relief="flat",bg="white",fg="#344054",
                  command=lambda: HistoryPage(self.root, self.username)).pack(side="left",padx=3)
        tk.Button(bar,text="⌂ Home",relief="flat",bg="white",fg="#344054",
                  command=lambda: LoginPage(self.root)).pack(side="left",padx=3)
        tk.Button(bar,text="Logout",relief="flat",bg="#fee4e2",fg="#b42318",
                  command=lambda: LoginPage(self.root)).pack(side="left",padx=3)

    def render(self):
        for w in self.root.winfo_children():
            w.destroy()
        self.root.title("AI Knee OA | New Test")
        self.root.configure(bg="#eef2f7")

        top=tk.Frame(self.root,bg="#eef2f7")
        top.pack(fill="x",padx=35,pady=(55,12))
        tk.Button(top,text="← BACK",relief="flat",
                  bg="white",fg="#344054",
                  command=lambda: HistoryPage(self.root,self.username)).pack(side="left")
        tk.Label(top,text="NEW SCREENING PROFILE",
                 bg="#eef2f7",fg="#101828",
                 font=("Segoe UI",23,"bold")).pack(side="left",padx=18)
        tk.Label(top,text="STEP 1  /  2",
                 bg="#eef2f7",fg="#667085",
                 font=("Segoe UI",9,"bold")).pack(side="right")

        card=tk.Frame(self.root,bg="white",
                      highlightthickness=1,
                      highlightbackground="#d8dee8")
        card.pack(fill="both",expand=True,padx=35,pady=10)

        tk.Label(card,text="PATIENT INFORMATION",
                 bg="white",fg="#101828",
                 font=("Segoe UI",15,"bold")).pack(anchor="w",padx=35,pady=(30,5))
        tk.Label(card,
                 text="Enter patient details before starting the gait test.",
                 bg="white",fg="#667085",
                 font=("Segoe UI",10)).pack(anchor="w",padx=35)

        fields=tk.Frame(card,bg="white")
        fields.pack(fill="x",padx=35,pady=35)

        self.field(fields,"Patient ID",self.patient_id,0,True)
        self.field(fields,"Name",self.name,1,False)
        self.field(fields,"Age",self.age,2,False)
        self.field(fields,"Patient Email",self.email,3,False)

        tk.Label(fields,text="Sex",bg="white",fg="#667085",
                 font=("Segoe UI",9,"bold")).grid(row=2,column=0,sticky="w",pady=(25,5))
        ttk.Combobox(fields,textvariable=self.sex,
                     values=("Select","Male","Female","Other"),
                     state="readonly",width=20).grid(
                         row=3,column=0,sticky="w",ipady=5)

        info=tk.Frame(card,bg="#f4f8fc")
        info.pack(fill="x",padx=35,pady=5)
        tk.Label(info,text="TEST INSTRUCTIONS",
                 bg="#f4f8fc",fg="#1769aa",
                 font=("Segoe UI",10,"bold")).pack(anchor="w",padx=15,pady=(12,3))
        tk.Label(info,
                 text="Keep the thigh and shin sensors attached correctly. "
                      "Stand still during calibration, then walk normally for 30–60 seconds.",
                 bg="#f4f8fc",fg="#475467",font=("Segoe UI",9),
                 wraplength=850,justify="left").pack(anchor="w",padx=15,pady=(0,12))

        tk.Button(card,text="CONTINUE TO GAIT TEST  →",
                  bg="#1769aa",fg="white",relief="flat",
                  font=("Segoe UI",10,"bold"),
                  command=self.continue_test).pack(
                      anchor="e",padx=35,pady=25,ipadx=18,ipady=9)

    def field(self,parent,label,var,col,readonly):
        tk.Label(parent,text=label,bg="white",fg="#667085",
                 font=("Segoe UI",9,"bold")).grid(
                     row=0,column=col,sticky="w",padx=(0,25))
        ttk.Entry(parent,textvariable=var,width=23,
                  state="readonly" if readonly else "normal").grid(
                      row=1,column=col,sticky="w",padx=(0,25),ipady=5)

    def continue_test(self):
        if not self.name.get().strip():
            messagebox.showwarning("Patient Details","Enter the patient's name.")
            return
        if not self.age.get().strip().isdigit():
            messagebox.showwarning("Patient Details","Enter a valid age.")
            return
        if not (1 <= int(self.age.get()) <= 120):
            messagebox.showwarning("Patient Details","Age must be between 1 and 120.")
            return
        patient_email = self.email.get().strip()
        if "@" not in patient_email or "." not in patient_email.split("@")[-1]:
            messagebox.showwarning("Patient Details","Enter a valid patient email address.")
            return
        if self.sex.get()=="Select":
            messagebox.showwarning("Patient Details","Select the patient's sex.")
            return

        # Explicitly open the existing gait test dashboard.
        for w in self.root.winfo_children():
            w.destroy()

        dash=Dashboard(self.root)
        dash.registered_email = self.username
        dash.patient_id.set(self.patient_id.get())
        dash.name.set(self.name.get())
        dash.age.set(self.age.get())
        dash.sex.set(self.sex.get())
        dash.patient_email = self.email.get().strip()
        dash.status.set("Patient profile ready • Connect ESP32")
        dash.apply_theme()



# ============================================================
# WINDOWS HIGH-DPI: must run BEFORE tk.Tk()
# ============================================================
def enable_high_dpi_before_tk():
    if os.name != "nt":
        return
    try:
        import ctypes
        user32=ctypes.windll.user32
        try:
            user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
        except Exception:
            try:
                ctypes.windll.shcore.SetProcessDpiAwareness(2)
            except Exception:
                user32.SetProcessDPIAware()
    except Exception:
        pass

enable_high_dpi_before_tk()

# ============================================================
# START: LOGIN PAGE
# ============================================================
if __name__ == "__main__":
    root=tk.Tk()
    LoginPage(root)
    root.mainloop()
