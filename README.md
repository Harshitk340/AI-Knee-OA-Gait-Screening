# AI Knee Osteoarthritis Gait Screening (Wearable IMU Prototype)

A proof-of-concept desktop application that collects synchronized motion data from two MPU6050 IMUs (thigh and shin) over an ESP32 Wi-Fi access point, extracts gait features, produces an AI-supported gait-pattern screening score, and saves patient test summaries/reports locally.

> **Medical disclaimer:** This is a research/prototype screening aid, not a medical device and not a diagnosis. Scores are not validated clinical probabilities. Do not use them to make treatment decisions. Clinical validation with an appropriately labelled, representative cohort and ethics/privacy review is required before deployment.

## Repository contents

```text
app/
  oa_gait_screening.py       Main Tkinter desktop application (original recovered implementation)
data/
  synthetic_oa_sensor_dataset.xlsx  Synthetic development dataset; not real patient data
models/
  README.md                  Model provenance and compatibility notes
docs/
  oa_model_test_report.txt   Historical synthetic-data evaluation report
firmware/
  ESP32_DATA_PROTOCOL.md    ESP32 firmware interface expected by the desktop app
requirements.txt
```

## Hardware

- ESP32 development board configured as a Wi-Fi access point.
- Two MPU6050 IMUs: one attached to the thigh and one to the shin.
- I2C addresses used in the earlier hardware setup: `0x68` and `0x69` (AD0 configuration must differ).
- Sensors must be mounted securely and consistently. Sensor axes and calibration must match the firmware's transmitted coordinate convention.

## Software requirements

- Python 3.10 recommended.
- Tkinter (usually included with Python; on Ubuntu install `python3-tk`).
- Install Python packages:

```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# Linux/macOS: source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Run the desktop app from the repository root:

```bash
python app/oa_gait_screening.py
```

The app expects the ESP32 at `http://192.168.4.1`, with `/info` and `/data` endpoints. Connect the computer to the ESP32's configured Wi-Fi network first.

## ESP32 interface

See [`firmware/ESP32_DATA_PROTOCOL.md`](firmware/ESP32_DATA_PROTOCOL.md). The original ESP32 `.ino` firmware source was not present in the recovered project files, so this repository documents the exact interface consumed by the Python app rather than claiming to include the original firmware.

## AI model and data notes

- The recovered desktop application contains an embedded serialized Random Forest prototype model and its expected 12 gait feature names. It also retains legacy code that optionally loads `OA_IMU_prototype_random_forest.joblib`; that separate legacy model file was not found in the recovered files.
- The embedded model was serialized with scikit-learn 1.8.0 according to its pickle metadata. Pickle/joblib model files are version-sensitive; use a compatible scikit-learn/NumPy environment and only load trusted model files.
- `synthetic_oa_sensor_dataset.xlsx` contains **600 synthetic records**. It is for software development only and must not be described as clinical data.
- `oa_model_test_report.txt` reports a historical test accuracy of 85.56% on synthetic data. This is **not** a clinical accuracy estimate and must not be presented as real-world diagnostic performance.
- The application reports gait-pattern screening results. It does not establish that a person has osteoarthritis.

## Patient privacy and GitHub

The application writes patient profiles, CSV/JSON summaries, and PDF reports locally when it is used. Do not commit real patient names, contact details, identifiers, raw sensor recordings, generated patient folders, credentials, or email app passwords. Keep such files out of public repositories. Review all generated files before pushing.

## Current project completeness

Recovered and included: the full Python desktop application, its embedded model payload, the synthetic Excel dataset, and a model test report. Not recovered: the original ESP32 Arduino firmware `.ino`, separate legacy `.joblib` model, and any original real-world raw gait dataset. The firmware protocol document specifies what a compatible ESP32 sketch must provide.

## Suggested GitHub commands

```bash
git init
git add .
git status
git commit -m "Add AI knee OA gait screening prototype"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/YOUR_REPOSITORY.git
git push -u origin main
```
