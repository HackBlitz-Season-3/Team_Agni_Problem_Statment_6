"""
SHRAVAN — Unified Flask Server
Team AGNI

Combines:
  1. Fall / anomaly detection sensor server  (server.py)
  2. Collision detection + acknowledgement    (app.py)
  3. ML pipeline integration                 (ml.py)
  4. SMS alert forwarding                    (sms_alert.py logic)
"""

from flask import Flask, jsonify, render_template_string, request, send_from_directory
from flask_sqlalchemy import SQLAlchemy
from flask_cors import CORS
from datetime import datetime
import threading, time, os, csv, json, math, random, subprocess, sys
import numpy as np

# ── Optional serial (graceful fallback if not installed) ──────────────
try:
    import serial as _serial
    SERIAL_AVAILABLE = True
except ImportError:
    SERIAL_AVAILABLE = False

# ── Optional requests (for SMS) ───────────────────────────────────────
try:
    import requests as _requests
    REQUESTS_AVAILABLE = True
except ImportError:
    REQUESTS_AVAILABLE = False

# ─────────────────────────────────────────────────────────────────────
app = Flask(__name__)
CORS(app)
app.config["SQLALCHEMY_DATABASE_URI"] = "sqlite:///shravan.db"
app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False
db = SQLAlchemy(app)

# ══ CONFIG ════════════════════════════════════════════════════════════
PHONE_IP           = "10.168.100.75:8080"
USE_SYNTHETIC      = False
PHONE_TIMEOUT      = 2
COLLISION_PORT     = "COM9"
COLLISION_BAUD     = 9600
FAST2SMS_API_KEY   = "YOUR_API_KEY_HERE"
ALERT_PHONE        = "0000000000"
SMS_COOLDOWN       = 30          # seconds between SMS alerts
ML_RESULTS_FILE    = "shravan_results.csv"
BASELINE_FILE      = "baseline_profile.json"

# ══ SHARED STATE ══════════════════════════════════════════════════════
_data_source   = {"mode": "unknown", "phone_ok": False}
_sim_state     = {"activity": "walking", "step": 0}
_baseline      = {}
_collision_ser = None
_last_sms_time = 0

ACTIVITIES = ["walking", "running", "sitting"]

# ══ DATABASE MODELS ═══════════════════════════════════════════════════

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
    heart_rate     = db.Column(db.Float, nullable=True)
    hrv            = db.Column(db.Float, nullable=True)
    spo2           = db.Column(db.Float, nullable=True)
    baseline_mag_mean   = db.Column(db.Float, nullable=True)
    baseline_mag_thr_hi = db.Column(db.Float, nullable=True)
    baseline_mag_thr_lo = db.Column(db.Float, nullable=True)
    deviation_score     = db.Column(db.Float, nullable=True)
    risk_score          = db.Column(db.Float, nullable=True)


class Alert(db.Model):
    id           = db.Column(db.Integer, primary_key=True)
    alert_type   = db.Column(db.String(64))
    severity     = db.Column(db.String(16))
    message      = db.Column(db.String(256))
    magnitude    = db.Column(db.Float, nullable=True)
    acknowledged = db.Column(db.Boolean, default=False)
    timestamp    = db.Column(db.DateTime, default=datetime.utcnow)


class Collision(db.Model):
    id           = db.Column(db.Integer, primary_key=True)
    timestamp    = db.Column(db.Float, nullable=False)
    created_at   = db.Column(db.String(64), default=lambda: datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    acknowledged = db.Column(db.Boolean, default=False)
    ack_at       = db.Column(db.String(64), nullable=True)


# ══ BASELINE HELPERS ══════════════════════════════════════════════════

def _load_baseline_from_file():
    global _baseline
    if os.path.isfile(BASELINE_FILE):
        try:
            with open(BASELINE_FILE) as f:
                _baseline = json.load(f)
        except Exception as e:
            print(f"[baseline] load error: {e}")


def _save_baseline_to_file():
    try:
        with open(BASELINE_FILE, "w") as f:
            json.dump(_baseline, f, indent=2)
    except Exception as e:
        print(f"[baseline] save error: {e}")


def compute_baseline_from_csv(filepath):
    if not os.path.isfile(filepath):
        return {}
    STAT_COLS = ["magnitude", "accX", "accY", "accZ",
                 "gyroX", "gyroY", "gyroZ", "heart_rate", "hrv", "spo2"]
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
            profile[f"{c}_std"]    = round(float(np.std(vals)), 4)
            profile[f"{c}_min"]    = round(float(np.min(vals)), 4)
            profile[f"{c}_max"]    = round(float(np.max(vals)), 4)
            profile[f"{c}_thr_lo"] = round(float(np.mean(vals) - 2 * np.std(vals)), 4)
            profile[f"{c}_thr_hi"] = round(float(np.mean(vals) + 2 * np.std(vals)), 4)
        profile["sample_count"] = len(data["magnitude"])
        baseline[act] = profile
    return baseline


def _get_global_baseline():
    if not _baseline:
        return None
    grand_mean = float(np.mean([p.get("magnitude_mean", 9.81) for p in _baseline.values()]))
    return {
        "magnitude_mean": round(grand_mean, 4),
        "magnitude_std":  2.0,
        "magnitude_thr_lo": round(grand_mean - 4.0, 4),
        "magnitude_thr_hi": round(grand_mean + 4.0, 4),
    }


# ══ ALERT HELPER ══════════════════════════════════════════════════════

def create_alert(alert_type, severity, message, magnitude=None):
    with app.app_context():
        a = Alert(alert_type=alert_type, severity=severity,
                  message=message, magnitude=magnitude)
        db.session.add(a)
        db.session.commit()


# ══ SMS ═══════════════════════════════════════════════════════════════

def send_sms(message_text):
    global _last_sms_time
    if not REQUESTS_AVAILABLE:
        return
    now = time.time()
    if now - _last_sms_time < SMS_COOLDOWN:
        return
    _last_sms_time = now
    payload = {
        "sender_id": "FSTSMS",
        "message": message_text,
        "language": "english",
        "route": "q",
        "numbers": ALERT_PHONE,
    }
    headers = {"authorization": FAST2SMS_API_KEY, "Content-Type": "application/json"}
    try:
        _requests.post("https://www.fast2sms.com/dev/bulkV2",
                       json=payload, headers=headers, timeout=10)
    except Exception as e:
        print(f"[sms] error: {e}")


# ══ SYNTHETIC DATA ════════════════════════════════════════════════════

def _synthetic_reading():
    step = _sim_state["step"]
    activity = _sim_state["activity"]
    t = step * 0.1

    if activity == "falling":
        if step < 3:
            accX, accY, accZ = random.gauss(0, 2), random.gauss(-9, 3), random.gauss(0, 2)
        elif step < 6:
            accX, accY, accZ = random.gauss(0, 6), random.gauss(-15, 6), random.gauss(0, 6)
        elif step < 10:
            accX, accY, accZ = random.gauss(0, 12), random.gauss(25, 10), random.gauss(0, 12)
        else:
            accX, accY, accZ = random.gauss(0, 1), random.gauss(9.81, 0.5), random.gauss(0, 1)
            if step > 15:
                _sim_state["activity"] = "sitting"
                _sim_state["step"] = 0
        fall_detected = (3 <= step < 12)
        gyroX = random.gauss(0, 8 if fall_detected else 2)
        gyroY = random.gauss(0, 8 if fall_detected else 2)
        gyroZ = random.gauss(0, 8 if fall_detected else 2)
    elif activity == "walking":
        accX = math.sin(t * 2) * 1.5 + random.gauss(0, 0.3)
        accY = 9.81 + math.cos(t * 2) * 0.8 + random.gauss(0, 0.3)
        accZ = math.sin(t * 3) * 0.6 + random.gauss(0, 0.2)
        gyroX = math.sin(t * 2) * 0.5 + random.gauss(0, 0.1)
        gyroY = math.cos(t * 2) * 0.3 + random.gauss(0, 0.1)
        gyroZ = random.gauss(0, 0.2)
        fall_detected = False
    elif activity == "running":
        accX = math.sin(t * 4) * 3 + random.gauss(0, 0.5)
        accY = 9.81 + math.cos(t * 4) * 2 + random.gauss(0, 0.5)
        accZ = math.sin(t * 5) * 1.5 + random.gauss(0, 0.3)
        gyroX = math.sin(t * 4) * 1.5 + random.gauss(0, 0.3)
        gyroY = math.cos(t * 4) * 1 + random.gauss(0, 0.2)
        gyroZ = random.gauss(0, 0.4)
        fall_detected = False
    else:  # sitting
        accX = random.gauss(0, 0.15)
        accY = random.gauss(9.81, 0.2)
        accZ = random.gauss(0, 0.15)
        gyroX, gyroY, gyroZ = random.gauss(0, 0.08), random.gauss(0, 0.08), random.gauss(0, 0.08)
        fall_detected = False

    magnitude = math.sqrt(accX**2 + accY**2 + accZ**2)
    _sim_state["step"] += 1

    if _sim_state["step"] % 200 == 0 and activity != "falling":
        _sim_state["activity"] = random.choice(ACTIVITIES)

    heart_rate = random.gauss(72, 5) if activity == "sitting" else random.gauss(90, 10)
    hrv = random.gauss(50, 10)
    spo2 = random.gauss(97.5, 0.5)

    is_anomaly = fall_detected or magnitude > 18
    return (accX, accY, accZ, gyroX, gyroY, gyroZ, magnitude,
            activity, bool(is_anomaly), bool(fall_detected),
            "synthetic", heart_rate, hrv, spo2)


# ══ COLLISION SERIAL READER ═══════════════════════════════════════════

def _collision_reader():
    global _collision_ser
    if not SERIAL_AVAILABLE:
        return
    while True:
        try:
            if _collision_ser is None or not _collision_ser.is_open:
                _collision_ser = _serial.Serial(COLLISION_PORT, COLLISION_BAUD, timeout=1)
                time.sleep(2)
            raw = _collision_ser.readline()
            if not raw:
                continue
            line = raw.decode("utf-8", errors="ignore").strip()
            if not line:
                continue
            if line == "COLLISION":
                with app.app_context():
                    c = Collision(timestamp=time.time())
                    db.session.add(c)
                    db.session.commit()
                send_sms("SHRAVAN ALERT: Collision Detected! Immediate attention required.")
        except Exception as e:
            print(f"[collision serial] {e}")
            _collision_ser = None
            time.sleep(3)


# ══ SENSOR DATA ENDPOINT ══════════════════════════════════════════════

@app.route("/sensor_data", methods=["POST"])
def sensor_data():
    data = request.get_json(silent=True) or {}

    # Try phone feed
    phone_ok = False
    accX = accY = accZ = gyroX = gyroY = gyroZ = None
    heart_rate = hrv = spo2 = None
    fall_detected = is_anomaly = False
    activity = "unknown"
    source = "synthetic"

    if REQUESTS_AVAILABLE and not USE_SYNTHETIC:
        try:
            resp = _requests.get(f"http://{PHONE_IP}/sensors.json", timeout=PHONE_TIMEOUT)
            if resp.status_code == 200:
                j = resp.json()
                accX  = j.get("accX",  j.get("grav_x", 0))
                accY  = j.get("accY",  j.get("grav_y", 0))
                accZ  = j.get("accZ",  j.get("grav_z", 9.81))
                gyroX = j.get("gyroX", j.get("gyro_x", 0))
                gyroY = j.get("gyroY", j.get("gyro_y", 0))
                gyroZ = j.get("gyroZ", j.get("gyro_z", 0))
                heart_rate = j.get("heart_rate")
                hrv   = j.get("hrv")
                spo2  = j.get("spo2")
                phone_ok = True
                source = "real"
        except Exception:
            pass

    _data_source["phone_ok"] = phone_ok
    _data_source["mode"] = "real" if phone_ok else "synthetic"

    if not phone_ok:
        (accX, accY, accZ, gyroX, gyroY, gyroZ, magnitude,
         activity, is_anomaly, fall_detected,
         source, heart_rate, hrv, spo2) = _synthetic_reading()
    else:
        magnitude = math.sqrt(accX**2 + accY**2 + accZ**2)
        activity = data.get("activity", "unknown")

    if heart_rate is None: heart_rate = 72.0
    if hrv is None:        hrv = 50.0
    if spo2 is None:       spo2 = 97.5

    # Baseline deviation
    deviation_score = 0.0
    risk_score = 0.0
    baseline_info = {}
    gb = _get_global_baseline()
    if gb:
        z = abs(magnitude - gb["magnitude_mean"]) / max(gb["magnitude_std"], 0.1)
        deviation_score = min(z * 20, 100)
        baseline_info = {
            "baseline_mean": gb["magnitude_mean"],
            "baseline_thr_hi": gb["magnitude_thr_hi"],
            "baseline_thr_lo": gb["magnitude_thr_lo"],
            "composite_z": round(z, 3),
        }
        risk_score = (0.4 * deviation_score
                      + 0.25 * min(magnitude / 20 * 100, 100)
                      + 0.15 * min(abs(heart_rate - 70) / 50 * 100, 100)
                      + 0.10 * min(abs(hrv - 50) / 30 * 100, 100)
                      + 0.10 * min(abs(spo2 - 97) / 5 * 100, 100))
        risk_score = min(risk_score, 100)

    if not phone_ok and source == "synthetic":
        is_anomaly = fall_detected or magnitude > 18

    record = SensorData(
        accX=accX, accY=accY, accZ=accZ,
        gyroX=gyroX, gyroY=gyroY, gyroZ=gyroZ,
        magnitude=magnitude, activity=activity,
        anomaly=bool(is_anomaly), fall_detected=bool(fall_detected),
        source=source, heart_rate=heart_rate, hrv=hrv, spo2=spo2,
        baseline_mag_mean=baseline_info.get("baseline_mean"),
        baseline_mag_thr_hi=baseline_info.get("baseline_thr_hi"),
        baseline_mag_thr_lo=baseline_info.get("baseline_thr_lo"),
        deviation_score=deviation_score, risk_score=risk_score,
    )
    db.session.add(record)
    db.session.commit()

    if fall_detected:
        create_alert("fall", "high",
                     f"Fall detected! Mag: {magnitude:.2f}g  HR: {heart_rate:.0f}bpm  |  {source}",
                     magnitude)
        send_sms(f"SHRAVAN ALERT: Fall detected! Magnitude: {magnitude:.2f}g")
    elif is_anomaly:
        sev = "high" if deviation_score > 70 else "medium"
        create_alert("anomaly", sev,
                     f"Anomaly: dev {deviation_score:.0f}/100  risk {risk_score:.0f}/100  HR {heart_rate:.0f}  SpO2 {spo2:.1f}%  |  {source}",
                     magnitude)

    return jsonify({
        "accX": accX, "accY": accY, "accZ": accZ,
        "gyroX": gyroX, "gyroY": gyroY, "gyroZ": gyroZ,
        "magnitude": magnitude, "activity": activity,
        "anomaly": bool(is_anomaly), "fall_detected": bool(fall_detected),
        "source": source, "phone_ok": phone_ok,
        "heart_rate": heart_rate, "hrv": hrv, "spo2": spo2,
        "deviation_score": deviation_score, "risk_score": risk_score,
        "baseline": baseline_info,
    })


# ══ HISTORY / STATS ═══════════════════════════════════════════════════

@app.route("/history")
def history():
    limit = request.args.get("limit", 100, type=int)
    records = SensorData.query.order_by(SensorData.id.desc()).limit(limit).all()
    return jsonify([{
        "id": r.id, "accX": r.accX, "accY": r.accY, "accZ": r.accZ,
        "gyroX": r.gyroX, "gyroY": r.gyroY, "gyroZ": r.gyroZ,
        "magnitude": r.magnitude, "activity": r.activity,
        "anomaly": r.anomaly, "fall_detected": r.fall_detected,
        "source": r.source, "deviation": r.deviation_score,
        "risk_score": r.risk_score, "heart_rate": r.heart_rate,
        "hrv": r.hrv, "spo2": r.spo2,
        "time": r.timestamp.strftime("%H:%M:%S"),
        "timestamp": r.timestamp.isoformat(),
    } for r in reversed(records)])


@app.route("/baseline/history")
def baseline_history():
    limit = request.args.get("limit", 200, type=int)
    records = SensorData.query.order_by(SensorData.id.desc()).limit(limit).all()
    return jsonify([{
        "id": r.id, "time": r.timestamp.strftime("%H:%M:%S"),
        "magnitude": r.magnitude, "baseline_mean": r.baseline_mag_mean,
        "baseline_hi": r.baseline_mag_thr_hi, "baseline_lo": r.baseline_mag_thr_lo,
        "deviation": r.deviation_score, "risk_score": r.risk_score,
        "activity": r.activity, "anomaly": r.anomaly,
        "fall_detected": r.fall_detected, "heart_rate": r.heart_rate,
        "hrv": r.hrv, "spo2": r.spo2,
    } for r in reversed(records)])


@app.route("/stats")
def stats():
    total     = SensorData.query.count()
    falls     = SensorData.query.filter_by(fall_detected=True).count()
    anomalies = SensorData.query.filter_by(anomaly=True).count()
    unacked   = Alert.query.filter_by(acknowledged=False).count()
    real_c    = SensorData.query.filter_by(source="real").count()
    synth_c   = SensorData.query.filter_by(source="synthetic").count()
    activities = db.session.query(SensorData.activity, db.func.count(SensorData.id)).group_by(SensorData.activity).all()
    recent  = SensorData.query.order_by(SensorData.id.desc()).limit(100).all()
    mags    = [r.magnitude for r in recent if r.magnitude]
    risks   = [r.risk_score for r in recent if r.risk_score is not None]
    hrs     = [r.heart_rate for r in recent if r.heart_rate]
    hrvs    = [r.hrv for r in recent if r.hrv]
    spo2s   = [r.spo2 for r in recent if r.spo2]
    col_total  = Collision.query.count()
    col_unack  = Collision.query.filter_by(acknowledged=False).count()
    return jsonify({
        "total_records": total, "fall_events": falls,
        "anomaly_events": anomalies, "unacknowledged_alerts": unacked,
        "real_readings": real_c, "synthetic_readings": synth_c,
        "activity_breakdown": {a: c for a, c in activities},
        "magnitude_stats": {
            "mean": round(float(np.mean(mags)), 3) if mags else 0,
            "max":  round(float(np.max(mags)), 3)  if mags else 0,
            "min":  round(float(np.min(mags)), 3)  if mags else 0,
            "std":  round(float(np.std(mags)), 3)  if mags else 0,
        },
        "risk_stats": {
            "avg": round(float(np.mean(risks)), 1) if risks else 0,
            "max": round(float(np.max(risks)), 1)  if risks else 0,
        },
        "vitals_stats": {
            "hr_avg":   round(float(np.mean(hrs)), 1)   if hrs   else 0,
            "hrv_avg":  round(float(np.mean(hrvs)), 1)  if hrvs  else 0,
            "spo2_avg": round(float(np.mean(spo2s)), 1) if spo2s else 0,
        },
        "collision_total": col_total,
        "collision_unack": col_unack,
        "data_source": _data_source["mode"],
        "phone_ok": _data_source["phone_ok"],
        "baseline_loaded": bool(_baseline),
        "baseline_activities": list(_baseline.keys()),
    })


# ══ ALERTS ════════════════════════════════════════════════════════════

@app.route("/alerts")
def get_alerts():
    limit = request.args.get("limit", 30, type=int)
    alerts = Alert.query.order_by(Alert.id.desc()).limit(limit).all()
    return jsonify([{
        "id": a.id, "type": a.alert_type, "severity": a.severity,
        "message": a.message, "magnitude": a.magnitude,
        "time": a.timestamp.strftime("%H:%M:%S"),
        "timestamp": a.timestamp.isoformat(),
        "acknowledged": a.acknowledged,
    } for a in alerts])


@app.route("/alerts/<int:alert_id>/acknowledge", methods=["POST"])
def acknowledge_alert(alert_id):
    a = Alert.query.get_or_404(alert_id)
    a.acknowledged = True
    db.session.commit()
    return jsonify({"success": True})


@app.route("/alerts/acknowledge_all", methods=["POST"])
def acknowledge_all_alerts():
    Alert.query.filter_by(acknowledged=False).update({"acknowledged": True})
    db.session.commit()
    return jsonify({"success": True})


# ══ COLLISION ENDPOINTS ═══════════════════════════════════════════════

@app.route("/collisions")
def get_collisions():
    rows = Collision.query.order_by(Collision.id.desc()).limit(200).all()
    return jsonify([{
        "id": c.id, "timestamp": c.timestamp,
        "created_at": c.created_at,
        "acknowledged": c.acknowledged,
        "ack_at": c.ack_at,
    } for c in rows])


@app.route("/collisions/<int:cid>/acknowledge", methods=["POST"])
def acknowledge_collision(cid):
    c = Collision.query.get_or_404(cid)
    c.acknowledged = True
    c.ack_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    db.session.commit()
    return jsonify({"success": True, "id": cid})


@app.route("/collisions/acknowledge-all", methods=["POST"])
def acknowledge_all_collisions():
    Collision.query.filter_by(acknowledged=False).update({
        "acknowledged": True,
        "ack_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    })
    db.session.commit()
    return jsonify({"success": True})


@app.route("/collisions/stats")
def collision_stats():
    total  = Collision.query.count()
    unack  = Collision.query.filter_by(acknowledged=False).count()
    return jsonify({"total": total, "unacknowledged": unack})


@app.route("/collisions/inject", methods=["POST"])
def inject_collision():
    c = Collision(timestamp=time.time())
    db.session.add(c)
    db.session.commit()
    send_sms("SHRAVAN ALERT: Collision Detected! Immediate attention required.")
    return jsonify({"success": True, "id": c.id})


# ══ BASELINE ENDPOINTS ════════════════════════════════════════════════

@app.route("/baseline")
def get_baseline():
    return jsonify({
        "profiles": _baseline,
        "has_baseline": bool(_baseline),
        "activities": list(_baseline.keys()),
    })


@app.route("/baseline/compute", methods=["POST"])
def recompute_baseline():
    global _baseline
    src = ("sensor_training_data.csv" if os.path.isfile("sensor_training_data.csv")
           else "cleaned_sensor_data.csv")
    if not os.path.isfile(src):
        return jsonify({"error": f"No CSV found ({src})"}), 404
    _baseline = compute_baseline_from_csv(src)
    _save_baseline_to_file()
    return jsonify({"message": f"Baseline recomputed from {src}",
                    "activities": list(_baseline.keys())})


# ══ ML ENDPOINTS ══════════════════════════════════════════════════════

@app.route("/ml_results")
def ml_results():
    limit  = request.args.get("limit", 300, type=int)
    sample = request.args.get("sample", 1, type=int)
    if not os.path.isfile(ML_RESULTS_FILE):
        return jsonify({"error": f"{ML_RESULTS_FILE} not found. Run ml.py first."}), 404
    rows = []
    try:
        with open(ML_RESULTS_FILE, newline="") as f:
            reader = csv.DictReader(f)
            for i, row in enumerate(reader):
                if i % max(sample, 1) != 0:
                    continue
                rows.append({
                    "index": i,
                    "anomaly": int(row.get("anomaly", 0)),
                    "fall_detected": int(row.get("fall_detected", 0)),
                    "activity": row.get("activity_label", "unknown"),
                    "anomaly_score": round(float(row.get("anomaly_score", 0)), 4),
                    "predicted_anomaly": int(row.get("predicted_anomaly", 0)),
                    "risk_score": round(float(row.get("risk_score", 0)), 2),
                    "risk_tier": row.get("risk_tier", "Low"),
                })
                if len(rows) >= limit:
                    break
    except Exception as e:
        return jsonify({"error": str(e)}), 500

    scores = [r["anomaly_score"] for r in rows]
    risks  = [r["risk_score"] for r in rows]
    tier_counts = {}
    for r in rows:
        tier_counts[r["risk_tier"]] = tier_counts.get(r["risk_tier"], 0) + 1

    return jsonify({
        "rows": rows,
        "summary": {
            "total": len(rows),
            "true_anomalies": sum(r["anomaly"] for r in rows),
            "predicted_anomalies": sum(r["predicted_anomaly"] for r in rows),
            "fall_events": sum(r["fall_detected"] for r in rows),
            "avg_anomaly_score": round(float(np.mean(scores)), 4) if scores else 0,
            "avg_risk_score": round(float(np.mean(risks)), 2) if risks else 0,
            "max_risk_score": round(float(np.max(risks)), 2) if risks else 0,
            "risk_tier_counts": tier_counts,
        },
    })


@app.route("/run_ml", methods=["POST"])
def run_ml():
    src = ("sensor_training_data.csv" if os.path.isfile("sensor_training_data.csv")
           else "cleaned_sensor_data.csv")
    if not os.path.isfile(src):
        return jsonify({"error": f"No training CSV found ({src})"}), 404
    try:
        result = subprocess.run([sys.executable, "ml.py"],
                                capture_output=True, text=True, timeout=120)
        if result.returncode != 0:
            return jsonify({"error": result.stderr[-1000:]}), 500
        return jsonify({"message": f"ML pipeline completed on {src}",
                        "stdout": result.stdout[-500:]})
    except subprocess.TimeoutExpired:
        return jsonify({"error": "ML pipeline timed out (>120s)"}), 500
    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ══ MISC ══════════════════════════════════════════════════════════════

@app.route("/simulate_fall", methods=["POST"])
def trigger_fall():
    _sim_state["activity"] = "falling"
    _sim_state["step"] = 0
    return jsonify({"message": "Fall simulation triggered"})


@app.route("/clear_history", methods=["POST"])
def clear_history():
    SensorData.query.delete()
    Alert.query.delete()
    db.session.commit()
    return jsonify({"message": "History cleared"})


@app.route("/source_status")
def source_status():
    return jsonify({
        "phone_ip": PHONE_IP, "phone_ok": _data_source["phone_ok"],
        "mode": _data_source["mode"], "use_synthetic_flag": USE_SYNTHETIC,
    })


# ══ FRONTEND ══════════════════════════════════════════════════════════

@app.route("/")
def index():
    return send_from_directory(".", "index.html")


# ══ INIT ══════════════════════════════════════════════════════════════

with app.app_context():
    db.create_all()
    _load_baseline_from_file()

# Start collision serial reader in background
col_thread = threading.Thread(target=_collision_reader, daemon=True)
col_thread.start()

if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
