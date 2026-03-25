from flask import Flask, jsonify, send_from_directory, request
from flask_sqlalchemy import SQLAlchemy
from flask_cors import CORS
import requests
from datetime import datetime
import numpy as np
import random
import math
import os
import csv
import json

app = Flask(__name__)
CORS(app)
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///./sensor.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
db = SQLAlchemy(app)

# =========================
# Configuration
# =========================
PHONE_IP      = "10.168.100.75:8080"
USE_SYNTHETIC = False
PHONE_TIMEOUT = 2

_data_source = {"mode": "unknown", "phone_ok": False}
_sim_state   = {"activity": "walking", "step": 0}
ACTIVITIES   = ["walking", "running", "sitting"]

# =========================
# Baseline Store
# =========================
_baseline     = {}
BASELINE_FILE = "baseline_profile.json"

def _load_baseline_from_file():
    global _baseline
    if os.path.isfile(BASELINE_FILE):
        try:
            with open(BASELINE_FILE) as f:
                _baseline = json.load(f)
            print(f"[baseline] Loaded {len(_baseline)} activity profiles from {BASELINE_FILE}")
        except Exception as e:
            print(f"[baseline] Could not load file: {e}")

def _save_baseline_to_file():
    try:
        with open(BASELINE_FILE, "w") as f:
            json.dump(_baseline, f, indent=2)
    except Exception as e:
        print(f"[baseline] Could not save: {e}")

def compute_baseline_from_csv(filepath):
    """
    Reads a sensor CSV and computes per-activity mean/std for all numeric
    sensor columns present. Works with both:
      - cleaned_sensor_data.csv  (has heart_rate/hrv/spo2, no gyro)
      - sensor_training_data.csv (has gyro, no vitals)
    """
    if not os.path.isfile(filepath):
        return {}

    # Columns to compute stats for — will skip any that are missing
    STAT_COLS = ["magnitude", "accX", "accY", "accZ",
                 "gyroX", "gyroY", "gyroZ",
                 "heart_rate", "hrv", "spo2"]

    rows_by_activity = {}
    try:
        with open(filepath, newline="") as f:
            reader = csv.DictReader(f)
            available = [c for c in STAT_COLS if c in (reader.fieldnames or [])]
            for row in reader:
                act = row.get("activity", "unknown")
                if act not in rows_by_activity:
                    rows_by_activity[act] = {c: [] for c in available}
                for c in available:
                    try:
                        rows_by_activity[act][c].append(float(row[c]))
                    except (KeyError, ValueError):
                        pass
    except Exception as e:
        print(f"[baseline] CSV parse error: {e}")
        return {}

    baseline = {}
    for act, data in rows_by_activity.items():
        if len(data.get("magnitude", [])) < 5:
            continue
        profile = {}
        for c, vals_list in data.items():
            if not vals_list:
                continue
            vals = np.array(vals_list)
            profile[f"{c}_mean"]   = round(float(np.mean(vals)), 4)
            profile[f"{c}_std"]    = round(float(np.std(vals)),  4)
            profile[f"{c}_min"]    = round(float(np.min(vals)),  4)
            profile[f"{c}_max"]    = round(float(np.max(vals)),  4)
            profile[f"{c}_thr_lo"] = round(float(np.mean(vals) - 2 * np.std(vals)), 4)
            profile[f"{c}_thr_hi"] = round(float(np.mean(vals) + 2 * np.std(vals)), 4)
        profile["sample_count"] = len(data["magnitude"])
        baseline[act] = profile

    print(f"[baseline] Computed profiles for: {list(baseline.keys())}")
    return baseline

def _get_global_baseline():
    if not _baseline:
        return None
    grand_mean = float(np.mean([p.get("magnitude_mean", 9.81) for p in _baseline.values()]))
    return {
        "magnitude_mean":   round(grand_mean, 4),
        "magnitude_std":    2.0,
        "magnitude_thr_lo": round(grand_mean - 4.0, 4),
        "magnitude_thr_hi": round(grand_mean + 4.0, 4),
    }

# =========================
# Database Models
# =========================

class SensorData(db.Model):
    id             = db.Column(db.Integer, primary_key=True)
    accX           = db.Column(db.Float)
    accY           = db.Column(db.Float)
    accZ           = db.Column(db.Float)
    gyroX          = db.Column(db.Float)
    gyroY          = db.Column(db.Float)
    gyroZ          = db.Column(db.Float)
    magnitude      = db.Column(db.Float)
    activity       = db.Column(db.String(32))
    anomaly        = db.Column(db.Boolean, default=False)
    fall_detected  = db.Column(db.Boolean, default=False)
    source         = db.Column(db.String(16), default="synthetic")
    timestamp      = db.Column(db.DateTime, default=datetime.utcnow)
    # Vitals (populated when available)
    heart_rate     = db.Column(db.Float, nullable=True)
    hrv            = db.Column(db.Float, nullable=True)
    spo2           = db.Column(db.Float, nullable=True)
    # Baseline comparison
    baseline_mag_mean   = db.Column(db.Float, nullable=True)
    baseline_mag_thr_hi = db.Column(db.Float, nullable=True)
    baseline_mag_thr_lo = db.Column(db.Float, nullable=True)
    deviation_score     = db.Column(db.Float, nullable=True)   # 0–100
    risk_score          = db.Column(db.Float, nullable=True)   # 0–100


class Alert(db.Model):
    id           = db.Column(db.Integer, primary_key=True)
    alert_type   = db.Column(db.String(64))
    severity     = db.Column(db.String(16))
    message      = db.Column(db.String(256))
    magnitude    = db.Column(db.Float)
    timestamp    = db.Column(db.DateTime, default=datetime.utcnow)
    acknowledged = db.Column(db.Boolean, default=False)


with app.app_context():
    db.create_all()
    _load_baseline_from_file()
    if not _baseline:
        for src_csv in ["sensor_training_data.csv", "cleaned_sensor_data.csv"]:
            if os.path.isfile(src_csv):
                _baseline = compute_baseline_from_csv(src_csv)
                if _baseline:
                    _save_baseline_to_file()
                    break

# =========================
# CSV Logger  (matches ml.py feature columns exactly)
# =========================

CSV_FILE    = "sensor_training_data.csv"
CSV_HEADERS = [
    "timestamp", "accX", "accY", "accZ",
    "gyroX", "gyroY", "gyroZ",
    "magnitude", "activity", "anomaly", "fall_detected", "source",
    "heart_rate", "hrv", "spo2",   # ← added vitals so ml.py gets them
]

def append_to_csv(record: dict):
    """Append one sensor reading to CSV.  Creates header row on first write."""
    file_exists = os.path.isfile(CSV_FILE)
    try:
        with open(CSV_FILE, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=CSV_HEADERS)
            if not file_exists:
                writer.writeheader()
            # Fill any missing keys with 0 so DictWriter never raises
            row = {k: record.get(k, 0) for k in CSV_HEADERS}
            writer.writerow(row)
    except Exception as e:
        print(f"[csv] Failed to write row: {e}")

# =========================
# Synthetic Sensor Generator
# =========================

def _synthetic_vitals(activity):
    """Generate plausible heart_rate / hrv / spo2 per activity."""
    if activity == "running":
        hr  = random.gauss(130, 8)
        hrv = random.gauss(30,  5)
    elif activity in ("falling", "free_fall", "impact"):
        hr  = random.gauss(150, 12)
        hrv = random.gauss(20,  6)
    elif activity == "sitting":
        hr  = random.gauss(65,  5)
        hrv = random.gauss(60,  8)
    else:  # walking / unknown
        hr  = random.gauss(85,  8)
        hrv = random.gauss(45,  6)
    spo2 = random.gauss(97.5, 0.5)
    return round(hr, 2), round(hrv, 2), round(max(90, spo2), 2)

def synthetic_data():
    s = _sim_state
    s["step"] += 1
    t = s["step"] * 0.1

    if s["step"] % 100 == 0:
        s["activity"] = random.choice(ACTIVITIES)
    if s["step"] % 300 == 0:
        s["activity"] = "falling"

    activity = s["activity"]

    if activity == "walking":
        accX  =  0.3 * math.sin(2 * math.pi * 2 * t)               + random.gauss(0, 0.10)
        accY  =  9.8 + 0.5 * math.sin(2 * math.pi * 2 * t + 0.5)   + random.gauss(0, 0.15)
        accZ  =  0.2 * math.cos(2 * math.pi * 2 * t)                + random.gauss(0, 0.10)
        gyroX =  0.8 * math.sin(2 * math.pi * 1.5 * t)              + random.gauss(0, 0.20)
        gyroY =  0.5 * math.cos(2 * math.pi * 1.5 * t)              + random.gauss(0, 0.15)
        gyroZ =  0.3 * math.sin(2 * math.pi * t)                    + random.gauss(0, 0.10)
    elif activity == "running":
        accX  =  1.2 * math.sin(2 * math.pi * 3.5 * t)              + random.gauss(0, 0.20)
        accY  =  9.8 + 2.0 * math.sin(2 * math.pi * 3.5 * t + 0.3) + random.gauss(0, 0.30)
        accZ  =  0.8 * math.cos(2 * math.pi * 3.5 * t)              + random.gauss(0, 0.20)
        gyroX =  2.5 * math.sin(2 * math.pi * 3 * t)                + random.gauss(0, 0.40)
        gyroY =  1.8 * math.cos(2 * math.pi * 3 * t)                + random.gauss(0, 0.30)
        gyroZ =  1.2 * math.sin(2 * math.pi * 2 * t)                + random.gauss(0, 0.20)
    elif activity == "sitting":
        accX  = random.gauss(0, 0.05)
        accY  = 9.81 + random.gauss(0, 0.05)
        accZ  = random.gauss(0, 0.05)
        gyroX = random.gauss(0, 0.10)
        gyroY = random.gauss(0, 0.10)
        gyroZ = random.gauss(0, 0.10)
    elif activity == "falling":
        phase = s["step"] % 30
        if phase < 15:
            accX = random.gauss(0, 0.3); accY = random.gauss(0, 0.3); accZ = random.gauss(0, 0.3)
        else:
            accX = random.uniform(-8, 8); accY = random.uniform(-8, 8); accZ = random.uniform(-8, 8)
        gyroX = random.uniform(-15, 15); gyroY = random.uniform(-15, 15); gyroZ = random.uniform(-15, 15)
        if phase == 29:
            s["activity"] = "sitting"
    else:
        accX = accY = accZ = gyroX = gyroY = gyroZ = 0.0

    hr, hrv, spo2 = _synthetic_vitals(activity)

    return {
        "accX": round(accX, 4), "accY": round(accY, 4), "accZ": round(accZ, 4),
        "gyroX": round(gyroX, 4), "gyroY": round(gyroY, 4), "gyroZ": round(gyroZ, 4),
        "activity": activity, "source": "synthetic",
        "heart_rate": hr, "hrv": hrv, "spo2": spo2,
    }

# =========================
# Phyphox Phone Fetcher
# =========================

def _safe_val(buf, key):
    try:
        entry = buf.get(key, {})
        data  = entry.get("buffer", [])
        if data:
            val = data[-1]
            return float(val) if val is not None else 0.0
        return 0.0
    except Exception:
        return 0.0

def fetch_real_sensor():
    try:
        url  = f"http://{PHONE_IP}/get?accX&accY&accZ&gyroX&gyroY&gyroZ"
        resp = requests.get(url, timeout=PHONE_TIMEOUT)
        resp.raise_for_status()
        payload = resp.json()
        buf = payload.get("buffer", payload)
        result = {
            "accX":  _safe_val(buf, "accX"),  "accY":  _safe_val(buf, "accY"),  "accZ":  _safe_val(buf, "accZ"),
            "gyroX": _safe_val(buf, "gyroX"), "gyroY": _safe_val(buf, "gyroY"), "gyroZ": _safe_val(buf, "gyroZ"),
            "activity": "unknown", "source": "real",
            # Vitals not available from phyphox in basic mode — use neutral defaults
            "heart_rate": 70.0, "hrv": 50.0, "spo2": 97.0,
        }
        _data_source["phone_ok"] = True
        _data_source["mode"]     = "real"
        return result
    except requests.exceptions.ConnectionError:
        _data_source["phone_ok"] = False; _data_source["mode"] = "synthetic (phone unreachable)"
        return synthetic_data()
    except requests.exceptions.Timeout:
        _data_source["phone_ok"] = False; _data_source["mode"] = "synthetic (phone timeout)"
        return synthetic_data()
    except Exception as e:
        print(f"[phyphox] fetch error: {e}")
        _data_source["phone_ok"] = False; _data_source["mode"] = "synthetic (parse error)"
        return synthetic_data()

# =========================
# Activity Classifier
# =========================

def classify_activity(accX, accY, accZ, gyroX, gyroY, gyroZ):
    mag      = math.sqrt(accX**2 + accY**2 + accZ**2)
    gyro_mag = math.sqrt(gyroX**2 + gyroY**2 + gyroZ**2)
    if   mag < 1.5:                            return "free_fall"
    elif mag > 18:                             return "impact"
    elif mag < 3:                              return "sitting"
    elif gyro_mag > 8 or mag > 14:             return "running"
    elif gyro_mag > 2 or abs(mag - 9.81) > 1.5: return "walking"
    else:                                      return "sitting"

# =========================
# Baseline Comparison
# =========================

def compare_to_baseline(accX, accY, accZ, gyroX, gyroY, gyroZ, magnitude, activity,
                         heart_rate=70.0, hrv=50.0, spo2=97.0):
    """
    Compare current reading against stored baseline for this activity.
    Now incorporates vitals (heart_rate / hrv / spo2) when available.
    Returns: deviation_score (0-100), risk_score (0-100), is_anomaly, baseline_info
    """
    profile = _baseline.get(activity) or _baseline.get("walking") or _get_global_baseline()
    if not profile:
        return 0.0, 0.0, False, {}

    def zscore(val, mean_key, std_key):
        mean = profile.get(mean_key, 0)
        std  = max(profile.get(std_key, 1), 0.001)
        return abs(val - mean) / std

    z_mag   = zscore(magnitude,   "magnitude_mean",   "magnitude_std")
    z_accX  = zscore(accX,        "accX_mean",        "accX_std")
    z_accY  = zscore(accY,        "accY_mean",        "accY_std")
    z_accZ  = zscore(accZ,        "accZ_mean",        "accZ_std")
    z_gyroX = zscore(gyroX,       "gyroX_mean",       "gyroX_std") if "gyroX_mean" in profile else 0
    z_gyroY = zscore(gyroY,       "gyroY_mean",       "gyroY_std") if "gyroY_mean" in profile else 0
    z_gyroZ = zscore(gyroZ,       "gyroZ_mean",       "gyroZ_std") if "gyroZ_mean" in profile else 0
    z_hr    = zscore(heart_rate,  "heart_rate_mean",  "heart_rate_std") if "heart_rate_mean" in profile else 0
    z_hrv   = zscore(hrv,         "hrv_mean",         "hrv_std")        if "hrv_mean"        in profile else 0
    z_spo2  = zscore(spo2,        "spo2_mean",        "spo2_std")       if "spo2_mean"        in profile else 0

    # Weighted composite z-score
    composite_z = (
        0.30 * z_mag
        + 0.12 * z_accX + 0.12 * z_accY + 0.12 * z_accZ
        + 0.06 * z_gyroX + 0.04 * z_gyroY + 0.04 * z_gyroZ
        + 0.10 * z_hr
        + 0.05 * z_hrv
        + 0.05 * z_spo2
    )

    deviation_score = round(min(100.0, (composite_z / 5.0) * 100), 1)

    mag_breach = max(0, magnitude - profile.get("magnitude_thr_hi", magnitude))
    risk_raw   = 0.6 * deviation_score + 0.4 * min(100, mag_breach * 10)
    risk_score = round(min(100.0, risk_raw), 1)

    is_anomaly = deviation_score > 40

    baseline_info = {
        "mag_mean":        round(profile.get("magnitude_mean",   0),   3),
        "mag_thr_lo":      round(profile.get("magnitude_thr_lo", 0),   3),
        "mag_thr_hi":      round(profile.get("magnitude_thr_hi", 20),  3),
        "mag_std":         round(profile.get("magnitude_std",    1),   3),
        "activity_profile": activity,
        "composite_z":     round(composite_z, 3),
        # Vitals baseline (shown in UI)
        "hr_mean":  round(profile.get("heart_rate_mean", 70), 1),
        "hrv_mean": round(profile.get("hrv_mean",        50), 1),
        "spo2_mean":round(profile.get("spo2_mean",       97), 1),
    }

    return deviation_score, risk_score, is_anomaly, baseline_info


def detect_fall(accX, accY, accZ, activity):
    mag = math.sqrt(accX**2 + accY**2 + accZ**2)
    return mag < 3.0 or mag > 22.0 or activity in ("falling", "free_fall", "impact")


def create_alert(alert_type, severity, message, magnitude):
    alert = Alert(alert_type=alert_type, severity=severity, message=message,
                  magnitude=round(float(magnitude), 3))
    db.session.add(alert)
    db.session.commit()

# =========================
# Routes
# =========================

@app.route('/')
def home():
    return send_from_directory('.', 'index.html')


@app.route('/data')
def get_data():
    try:
        sensor = fetch_real_sensor() if not USE_SYNTHETIC else synthetic_data()

        accX   = sensor["accX"];   accY  = sensor["accY"];   accZ  = sensor["accZ"]
        gyroX  = sensor["gyroX"];  gyroY = sensor["gyroY"];  gyroZ = sensor["gyroZ"]
        source = sensor.get("source", "synthetic")
        # Vitals — present in synthetic, neutral defaults for real phone
        heart_rate = sensor.get("heart_rate", 70.0)
        hrv        = sensor.get("hrv",        50.0)
        spo2       = sensor.get("spo2",       97.0)

        magnitude = round(math.sqrt(accX**2 + accY**2 + accZ**2), 4)

        activity = (classify_activity(accX, accY, accZ, gyroX, gyroY, gyroZ)
                    if source == "real" or sensor.get("activity") == "unknown"
                    else sensor.get("activity") or
                         classify_activity(accX, accY, accZ, gyroX, gyroY, gyroZ))

        deviation_score, risk_score, is_anomaly, baseline_info = compare_to_baseline(
            accX, accY, accZ, gyroX, gyroY, gyroZ, magnitude, activity,
            heart_rate=heart_rate, hrv=hrv, spo2=spo2,
        )

        fall_detected = detect_fall(accX, accY, accZ, activity)

        if fall_detected:
            risk_score      = max(risk_score, 90.0)
            deviation_score = max(deviation_score, 80.0)
            is_anomaly      = True

        record = SensorData(
            accX=accX, accY=accY, accZ=accZ,
            gyroX=gyroX, gyroY=gyroY, gyroZ=gyroZ,
            magnitude=magnitude, activity=activity,
            anomaly=bool(is_anomaly), fall_detected=bool(fall_detected),
            source=source,
            heart_rate=heart_rate, hrv=hrv, spo2=spo2,
            baseline_mag_mean=baseline_info.get("mag_mean"),
            baseline_mag_thr_hi=baseline_info.get("mag_thr_hi"),
            baseline_mag_thr_lo=baseline_info.get("mag_thr_lo"),
            deviation_score=deviation_score,
            risk_score=risk_score,
        )
        db.session.add(record)
        db.session.commit()

        # Write to CSV — all columns ml.py expects
        append_to_csv({
            "timestamp":    record.timestamp.isoformat(),
            "accX":         accX,   "accY":  accY,   "accZ":  accZ,
            "gyroX":        gyroX,  "gyroY": gyroY,  "gyroZ": gyroZ,
            "magnitude":    magnitude,
            "activity":     activity,
            "anomaly":      int(bool(is_anomaly)),
            "fall_detected":int(bool(fall_detected)),
            "source":       source,
            "heart_rate":   heart_rate,
            "hrv":          hrv,
            "spo2":         spo2,
        })

        if fall_detected:
            create_alert("fall", "high",
                         f"Fall detected! Mag: {magnitude:.2f}g  HR: {heart_rate:.0f}bpm  |  {source}",
                         magnitude)
        elif is_anomaly:
            sev = "high" if deviation_score > 70 else "medium"
            create_alert("anomaly", sev,
                         f"Anomaly: dev {deviation_score:.0f}/100  risk {risk_score:.0f}/100  "
                         f"HR {heart_rate:.0f}  SpO₂ {spo2:.1f}%  |  {source}",
                         magnitude)

        return jsonify({
            "accX": accX, "accY": accY, "accZ": accZ,
            "gyroX": gyroX, "gyroY": gyroY, "gyroZ": gyroZ,
            "magnitude":    magnitude,
            "activity":     activity,
            "anomaly":      bool(is_anomaly),
            "fall_detected":bool(fall_detected),
            "source":       source,
            "phone_ok":     _data_source["phone_ok"],
            "heart_rate":   heart_rate,
            "hrv":          hrv,
            "spo2":         spo2,
            "deviation_score": deviation_score,
            "risk_score":   risk_score,
            "baseline":     baseline_info,
            "z_score":      baseline_info.get("composite_z", 0),
        })

    except Exception as e:
        import traceback; traceback.print_exc()
        return jsonify({"error": str(e)}), 500


# ── Baseline endpoints ──────────────────────────────────────────────

@app.route('/baseline')
def get_baseline():
    return jsonify({
        "profiles":     _baseline,
        "has_baseline": bool(_baseline),
        "activities":   list(_baseline.keys()),
    })

@app.route('/baseline/compute', methods=['POST'])
def recompute_baseline():
    global _baseline
    src = ("sensor_training_data.csv" if os.path.isfile("sensor_training_data.csv")
           else "cleaned_sensor_data.csv")
    if not os.path.isfile(src):
        return jsonify({"error": f"No CSV found ({src})"}), 404
    _baseline = compute_baseline_from_csv(src)
    _save_baseline_to_file()
    return jsonify({
        "message":    f"Baseline recomputed from {src}",
        "activities": list(_baseline.keys()),
        "profiles":   _baseline,
    })

@app.route('/baseline/history')
def baseline_history():
    limit   = request.args.get('limit', 200, type=int)
    records = SensorData.query.order_by(SensorData.id.desc()).limit(limit).all()
    data = [{
        "id":            r.id,
        "time":          r.timestamp.strftime("%H:%M:%S"),
        "magnitude":     r.magnitude,
        "baseline_mean": r.baseline_mag_mean,
        "baseline_hi":   r.baseline_mag_thr_hi,
        "baseline_lo":   r.baseline_mag_thr_lo,
        "deviation":     r.deviation_score,
        "risk_score":    r.risk_score,
        "activity":      r.activity,
        "anomaly":       r.anomaly,
        "fall_detected": r.fall_detected,
        "heart_rate":    r.heart_rate,
        "hrv":           r.hrv,
        "spo2":          r.spo2,
    } for r in reversed(records)]
    return jsonify(data)


# ── Standard endpoints ──────────────────────────────────────────────

@app.route('/history')
def history():
    limit   = request.args.get('limit', 100, type=int)
    records = SensorData.query.order_by(SensorData.id.desc()).limit(limit).all()
    data = [{
        "id":            r.id,
        "accX": r.accX,  "accY": r.accY,  "accZ": r.accZ,
        "gyroX": r.gyroX,"gyroY": r.gyroY,"gyroZ": r.gyroZ,
        "magnitude":     r.magnitude,
        "activity":      r.activity,
        "anomaly":       r.anomaly,
        "fall_detected": r.fall_detected,
        "source":        r.source,
        "deviation":     r.deviation_score,
        "risk_score":    r.risk_score,
        "heart_rate":    r.heart_rate,
        "hrv":           r.hrv,
        "spo2":          r.spo2,
        "time":          r.timestamp.strftime("%H:%M:%S"),
        "timestamp":     r.timestamp.isoformat(),
    } for r in reversed(records)]
    return jsonify(data)


@app.route('/alerts')
def get_alerts():
    limit      = request.args.get('limit', 20, type=int)
    unack_only = request.args.get('unacknowledged', 'false').lower() == 'true'
    q = Alert.query.order_by(Alert.id.desc())
    if unack_only:
        q = q.filter_by(acknowledged=False)
    alerts = q.limit(limit).all()
    return jsonify([{
        "id": a.id, "type": a.alert_type, "severity": a.severity,
        "message": a.message, "magnitude": a.magnitude,
        "time": a.timestamp.strftime("%H:%M:%S"),
        "timestamp": a.timestamp.isoformat(),
        "acknowledged": a.acknowledged,
    } for a in alerts])

@app.route('/alerts/<int:alert_id>/acknowledge', methods=['POST'])
def acknowledge_alert(alert_id):
    alert = Alert.query.get_or_404(alert_id)
    alert.acknowledged = True
    db.session.commit()
    return jsonify({"success": True})

@app.route('/alerts/acknowledge_all', methods=['POST'])
def acknowledge_all():
    Alert.query.filter_by(acknowledged=False).update({"acknowledged": True})
    db.session.commit()
    return jsonify({"success": True})


@app.route('/stats')
def stats():
    total       = SensorData.query.count()
    falls       = SensorData.query.filter_by(fall_detected=True).count()
    anomalies   = SensorData.query.filter_by(anomaly=True).count()
    unacked     = Alert.query.filter_by(acknowledged=False).count()
    real_count  = SensorData.query.filter_by(source='real').count()
    synth_count = SensorData.query.filter_by(source='synthetic').count()

    activities = db.session.query(
        SensorData.activity, db.func.count(SensorData.id)
    ).group_by(SensorData.activity).all()
    activity_counts = {a: c for a, c in activities}

    recent = SensorData.query.order_by(SensorData.id.desc()).limit(100).all()
    mags   = [r.magnitude for r in recent if r.magnitude]
    mag_stats = {
        "mean": round(float(np.mean(mags)), 3) if mags else 0,
        "max":  round(float(np.max(mags)),  3) if mags else 0,
        "min":  round(float(np.min(mags)),  3) if mags else 0,
        "std":  round(float(np.std(mags)),  3) if mags else 0,
    }
    risks = [r.risk_score for r in recent if r.risk_score is not None]
    risk_stats = {
        "avg": round(float(np.mean(risks)), 1) if risks else 0,
        "max": round(float(np.max(risks)),  1) if risks else 0,
    }
    # Vitals averages
    hrs   = [r.heart_rate for r in recent if r.heart_rate]
    hrvs  = [r.hrv        for r in recent if r.hrv]
    spo2s = [r.spo2       for r in recent if r.spo2]
    vitals_stats = {
        "hr_avg":   round(float(np.mean(hrs)),   1) if hrs   else 0,
        "hrv_avg":  round(float(np.mean(hrvs)),  1) if hrvs  else 0,
        "spo2_avg": round(float(np.mean(spo2s)), 1) if spo2s else 0,
    }

    return jsonify({
        "total_records":          total,
        "fall_events":            falls,
        "anomaly_events":         anomalies,
        "unacknowledged_alerts":  unacked,
        "real_readings":          real_count,
        "synthetic_readings":     synth_count,
        "activity_breakdown":     activity_counts,
        "magnitude_stats":        mag_stats,
        "risk_stats":             risk_stats,
        "vitals_stats":           vitals_stats,
        "data_source":            _data_source["mode"],
        "phone_ok":               _data_source["phone_ok"],
        "baseline_loaded":        bool(_baseline),
        "baseline_activities":    list(_baseline.keys()),
    })


@app.route('/source_status')
def source_status():
    return jsonify({
        "phone_ip": PHONE_IP, "phone_ok": _data_source["phone_ok"],
        "mode": _data_source["mode"], "use_synthetic_flag": USE_SYNTHETIC,
    })

@app.route('/simulate_fall', methods=['POST'])
def trigger_fall():
    _sim_state["activity"] = "falling"
    _sim_state["step"]     = 0
    return jsonify({"message": "Fall simulation triggered"})

@app.route('/clear_history', methods=['POST'])
def clear_history():
    SensorData.query.delete()
    Alert.query.delete()
    db.session.commit()
    return jsonify({"message": "History cleared"})


# ── ML Results endpoints ────────────────────────────────────────────

ML_RESULTS_FILE = "shravan_results.csv"

@app.route('/ml_results')
def ml_results():
    limit  = request.args.get('limit', 300, type=int)
    sample = request.args.get('sample', 1,   type=int)
    if not os.path.isfile(ML_RESULTS_FILE):
        return jsonify({"error": f"{ML_RESULTS_FILE} not found. Run ml.py first."}), 404
    rows = []
    try:
        with open(ML_RESULTS_FILE, newline="") as f:
            reader = csv.DictReader(f)
            for i, row in enumerate(reader):
                if i % max(sample, 1) != 0: continue
                rows.append({
                    "index":             i,
                    "anomaly":           int(row.get("anomaly", 0)),
                    "fall_detected":     int(row.get("fall_detected", 0)),
                    "activity":          row.get("activity_label", "unknown"),
                    "anomaly_score":     round(float(row.get("anomaly_score", 0)), 4),
                    "predicted_anomaly": int(row.get("predicted_anomaly", 0)),
                    "risk_score":        round(float(row.get("risk_score", 0)), 2),
                    "risk_tier":         row.get("risk_tier", "Low"),
                })
                if len(rows) >= limit: break
    except Exception as e:
        return jsonify({"error": str(e)}), 500

    scores = [r["anomaly_score"] for r in rows]
    risks  = [r["risk_score"]    for r in rows]
    tier_counts = {}
    for r in rows: tier_counts[r["risk_tier"]] = tier_counts.get(r["risk_tier"], 0) + 1

    return jsonify({
        "rows": rows,
        "summary": {
            "total":                len(rows),
            "true_anomalies":       sum(r["anomaly"]           for r in rows),
            "predicted_anomalies":  sum(r["predicted_anomaly"] for r in rows),
            "fall_events":          sum(r["fall_detected"]      for r in rows),
            "avg_anomaly_score":    round(float(np.mean(scores)), 4) if scores else 0,
            "avg_risk_score":       round(float(np.mean(risks)),  2) if risks  else 0,
            "max_risk_score":       round(float(np.max(risks)),   2) if risks  else 0,
            "risk_tier_counts":     tier_counts,
        },
    })


@app.route('/run_ml', methods=['POST'])
def run_ml():
    import subprocess, sys
    src = ("sensor_training_data.csv" if os.path.isfile("sensor_training_data.csv")
           else "cleaned_sensor_data.csv")
    if not os.path.isfile(src):
        return jsonify({"error": f"No training CSV found ({src})"}), 404
    try:
        result = subprocess.run([sys.executable, "ml.py"],
                                capture_output=True, text=True, timeout=120)
        if result.returncode != 0:
            return jsonify({"error": result.stderr[-1000:]}), 500
        return jsonify({
            "message": f"ML pipeline completed on {src}",
            "stdout":  result.stdout[-500:],
        })
    except subprocess.TimeoutExpired:
        return jsonify({"error": "ML pipeline timed out (>120 s)"}), 500
    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
