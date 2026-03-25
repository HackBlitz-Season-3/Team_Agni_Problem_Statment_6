# SHRAVAN — Fall Prediction and Alert System

## Overview

SHRAVAN (Smart Human Risk Assessment & Virtual Assistance Network) is an AI-enabled system designed to predict and prevent falls in elderly individuals. Unlike traditional systems that detect falls after they occur, SHRAVAN focuses on identifying early signs of instability and estimating fall risk in real time.

The system combines motion data, physiological signals, and anomaly detection techniques to generate a risk score and trigger alerts when necessary.

---

## Problem Statement

Falls are a major health risk among elderly populations:

- Second leading cause of accidental deaths globally  
- One in four elderly individuals experiences a fall each year  
- Existing systems are reactive and detect events only after impact  

---

## Solution

SHRAVAN provides a predictive approach using:

- Motion sensing (accelerometer and gyroscope data)  
- Physiological monitoring (heart rate, HRV, SpO₂)  
- Anomaly detection using machine learning  
- Real-time risk scoring and alerting  

---

## System Architecture

Sensors → Backend → ML/Logic Layer → Risk Engine → Alert System → Dashboard

---

## Key Components

### Sensor Data
Accelerometer, gyroscope, magnitude, and activity classification.

### Baseline Modeling
Mean, standard deviation, and threshold bands per activity.

### Anomaly Detection
Isolation Forest + baseline comparison.

### Risk Engine
Weighted scoring using anomaly, motion, and vitals.

### Alert System
Triggers on fall detection or high risk.

---

## SMS Alert Integration

- FAST2SMS API used for alerts  
- Fall → always send SMS  
- High-risk anomaly → conditional SMS  
- Cooldown mechanism to avoid spam  

---

## Tech Stack

- Python (Flask)
- SQLite
- Isolation Forest (scikit-learn)
- HTML Dashboard

---

## Conclusion

SHRAVAN enables proactive fall prevention by detecting instability early and triggering timely alerts, improving safety and independence for elderly individuals.
