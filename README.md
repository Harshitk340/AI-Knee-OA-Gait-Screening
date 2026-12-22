# AI Knee Osteoarthritis Gait Screening System

A desktop research prototype that collects motion data from two wearable MPU6050 inertial measurement units (IMUs), connected through an ESP32 Wi-Fi access point, and analyzes gait patterns using a Random Forest model. The application provides patient profiles, a live gait-test dashboard, screening summaries, local history, PDF reports, and optional email delivery.

> **Important medical and research notice**  
> This is an experimental proof-of-concept, not a medical device and not a diagnostic system. It cannot confirm or rule out knee osteoarthritis. Its scores are model outputs, not validated clinical probabilities. Do not use them to make treatment or other medical decisions. Clinical use would require appropriate ethics/privacy review, representative labelled patient data, prospective validation, and evaluation by qualified clinicians.

## Contents

- [1. Project overview](#1-project-overview)
- [2. Features](#2-features)
- [3. System architecture](#3-system-architecture)
- [4. Hardware required](#4-hardware-required)
- [5. Hardware setup](#5-hardware-setup)
- [6. Software installation](#6-software-installation)
- [7. Running the application](#7-running-the-application)
- [8. User guide](#8-user-guide)
- [9. Email report setup](#9-email-report-setup)
- [10. Data storage and privacy](#10-data-storage-and-privacy)
- [11. Developer guide](#11-developer-guide)
- [12. ESP32 firmware interface](#12-esp32-firmware-interface)
- [13. Model and dataset information](#13-model-and-dataset-information)
- [14. Troubleshooting](#14-troubleshooting)
- [15. Known limitations and missing assets](#15-known-limitations-and-missing-assets)
- [16. Future development](#16-future-development)
- [17. License](#17-license)

## 1. Project overview

The prototype uses two MPU6050 sensors to observe movement at the thigh and shin while a participant walks. The sensors connect to an ESP32. The ESP32 exposes an HTTP interface over its Wi-Fi access point, and the Python desktop application polls that interface for sensor samples.

The application extracts gait-related features from the incoming data and uses its embedded 12-feature Random Forest model to produce an experimental gait-pattern screening output. It also supports patient records, previous-test viewing, report generation, and optional email sending.

## 2. Features

### Patient and account workflow

- Login screen and local user-account handling.
- New patient/test profile with patient ID, name, age, sex, and email address.
- Patient ID generation by the application.
- Navigation between the login, patient details, dashboard, and history screens.

### Sensor connection and gait test

- Connects to an ESP32 access point at `http://192.168.4.1`.
- Checks the ESP32 `/info` endpoint and reads samples from `/data`.
- Receives 12 numeric channels: thigh accelerometer and gyroscope (six values), followed by shin accelerometer and gyroscope (six values).
- Tracks incoming samples and test-window information.
- Displays live test indicators including connection state, elapsed duration, sample/window counts, step/cadence-related values, and sensor movement metrics where available.
- Uses a sliding-window gait analysis pipeline. The legacy feature extractor defines 100-sample windows with a 20-sample step; the integrated model feature extractor uses its own 12-feature calculation.

### AI-assisted analysis

- Loads an embedded Random Forest model from the Python source file.
- Extracts 12 gait features for the integrated model.
- Aggregates window-level scores and reports agreement/stability information where available.
- Provides an experimental gait-pattern screening result. It is not a clinical OA diagnosis and must not be interpreted as a validated disease probability.

### Reports and history

- Saves patient/test information and summaries locally.
- Maintains a previous-test history view.
- Allows a saved test summary to be opened from the history screen.
- Generates PDF reports and supports email delivery of reports.
- Includes a pending-email queue so reports can be retried when connectivity or email configuration is unavailable.

### Interface and supporting information

- English and Hindi language options are defined in the interface.
- Light/dark theme toggle on the dashboard.
- Optional online research/context retrieval is separate from the local model prediction; online information does not diagnose the participant or retrain the model.

## 3. System architecture

```text
Thigh MPU6050 ─┐
               ├── I2C ── ESP32 Wi-Fi Access Point
Shin MPU6050 ──┘                    │
                                    │ HTTP: /info and /data
                                    ▼
                         Python Tkinter desktop app
                                    │
                       Sample handling and validation
                                    │
                         Gait feature extraction
                                    │
                     Embedded Random Forest prototype
                                    │
                 Screening summary / local history / PDF
                                    │
                       Optional email through SMTP
```

## 4. Hardware required

- ESP32 development board capable of running the required Wi-Fi access point and HTTP server firmware.
- Two MPU6050 IMU modules: one mounted on the thigh and one on the shin.
- Jumper wires and a suitable power source.
- A computer running Windows, Linux, or macOS with Wi-Fi and Python.
- Suitable straps or mounts to keep both IMUs secure and consistently oriented.

The earlier hardware setup used I2C addresses `0x68` and `0x69`. The AD0 pin/address configuration must be different for the two sensors if they share one I2C bus. Confirm the ESP32 board's SDA/SCL pins and the breakout-board voltage requirements before wiring. Do not assume every MPU6050 breakout accepts 5 V logic or supply.

## 5. Hardware setup

1. Connect both MPU6050 modules to the ESP32 I2C bus using the SDA and SCL pins selected by the firmware.
2. Connect sensor ground to ESP32 ground.
3. Configure one MPU6050 for address `0x68` and the other for `0x69` (commonly by changing AD0 on one module).
4. Secure one sensor to the thigh and the other to the shin. Keep their orientation and axis directions consistent between tests.
5. Flash compatible ESP32 firmware that creates the Wi-Fi access point and serves the `/info` and `/data` endpoints described in [the firmware protocol](firmware/ESP32_DATA_PROTOCOL.md).
6. Before running the desktop app, connect the computer to the ESP32 Wi-Fi network.
7. Check `http://192.168.4.1/info` and `http://192.168.4.1/data` in a browser. The second endpoint should return a changing timestamp and a 12-value numeric data array.

**Firmware note:** The original project `.ino` file was not recovered with the available project files. This repository documents the data interface the desktop app expects; it does not include or claim to reproduce the original ESP32 firmware.

## 6. Software installation

### Supported environment

Use **64-bit Python 3.11** for the most straightforward setup with the listed dependencies. Python 3.14 is not recommended for this environment because the pinned/allowed NumPy range may not have compatible prebuilt wheels for it. Python 3.10 may also work, subject to dependency availability.

### Windows PowerShell

Open PowerShell in the repository root (the folder containing `requirements.txt`) and run:

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip setuptools wheel
python -m pip install -r requirements.txt
```

If PowerShell blocks activation, use this for the current PowerShell session, then activate again:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.venv\Scripts\Activate.ps1
```

### Ubuntu / Debian Linux

```bash
sudo apt update
sudo apt install -y python3.11 python3.11-venv python3-tk
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
python -m pip install -r requirements.txt
```

If your distribution does not provide the `python3.11` packages, install a supported Python 3.11 release using your distribution's recommended method.

### macOS

Install Python 3.11, then from the repository root:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
python -m pip install -r requirements.txt
```

### Python dependencies

The dependency list is in `requirements.txt`:

- `numpy`: numerical operations and arrays.
- `pandas`: tabular data handling.
- `scipy`: scientific signal-processing utilities.
- `scikit-learn`: Random Forest model compatibility and machine-learning utilities.
- `joblib`: model serialization/loading.
- `requests`: optional HTTP/research-related requests where used.
- `reportlab`: PDF report generation.

Tkinter is part of many standard Python distributions. On Ubuntu/Debian it is commonly installed separately as `python3-tk`.

## 7. Running the application

Run the application from the repository root while the virtual environment is active:

```bash
python app/oa_gait_screening.py
```

Do not launch it from an unrelated working directory if you want generated files to remain grouped with the project. The app starts at the login page. Connect the computer to the ESP32 Wi-Fi network before starting a gait test.

## 8. User guide

### A. Sign in

1. Launch the application.
2. Use the login screen to sign in or create/use a local application account according to the options shown on that screen.
3. Open the patient/test workflow.

Account information is stored locally by the application. It is not an online hospital account system.

### B. Create a patient test profile

1. Choose **New Test**.
2. Check the generated Patient ID.
3. Enter the participant's name and age.
4. Enter a valid email address. This is the intended report recipient address.
5. Select the sex field from the available choices.
6. Select **Continue to Gait Test**.

Enter only information you are authorized to collect. Use a study code instead of a real name when appropriate for research privacy.

### C. Prepare the sensors

1. Attach one IMU securely to the thigh and the other to the shin.
2. Check that the sensors do not move independently of the body segment.
3. Keep the sensor orientation consistent with the firmware's axis convention.
4. Connect the computer to the ESP32 Wi-Fi access point.
5. Confirm that the dashboard reports a connection to the ESP32.

### D. Perform a gait test

1. Follow the on-screen test instructions.
2. Stand still during any firmware-side calibration or baseline step required by your setup.
3. Walk normally and safely for the test duration indicated by the interface. The profile screen suggests approximately 30–60 seconds; follow the actual on-screen controls and your approved test protocol.
4. Avoid touching or repositioning the sensors during data collection.
5. Stop the test using the dashboard control when the collection is complete.
6. Review the displayed data and screening output. If the connection drops or the samples look implausible, do not rely on the result; correct the setup and repeat under a documented protocol.

### E. Review previous tests

1. Return to the history/previous-tests screen.
2. Select a record from the table.
3. Double-click the record or use **View Selected Test** to open its saved summary.
4. Check the patient ID and test date before sharing a report.

### F. Email reports

Email delivery is optional. It requires the operator to configure an authorized sender mailbox and an app-specific password (see [Email report setup](#9-email-report-setup)). The recipient is the patient email entered in the patient details screen. The report is sent from the configured sender account, not from the recipient account.

If email is not configured or sending fails, the application can queue a report for a later retry. Use **Sync Pending Emails** in the history screen after correcting the connection or credentials.

## 9. Email report setup

The application uses SMTP. Gmail is the default SMTP provider (`smtp.gmail.com`, port `587`, STARTTLS), but the SMTP host and port can be overridden.

### Gmail setup

1. Use a Gmail account that you are authorized to use for sending reports.
2. Enable Google's 2-Step Verification for that account if required.
3. Create a Google App Password if the account is eligible for App Passwords.
4. Store the App Password securely. Do not use your normal Gmail password, and do not commit the password to GitHub.

Set the environment variables in Windows PowerShell:

```powershell
setx OA_SMTP_EMAIL "sender@gmail.com"
setx OA_SMTP_PASSWORD "your_google_app_password"
setx OA_SMTP_SERVER "smtp.gmail.com"
setx OA_SMTP_PORT "587"
```

Close and reopen PowerShell (and restart the application) so the new environment variables are available. On Linux/macOS, for the current terminal session:

```bash
export OA_SMTP_EMAIL="sender@gmail.com"
export OA_SMTP_PASSWORD="your_google_app_password"
export OA_SMTP_SERVER="smtp.gmail.com"
export OA_SMTP_PORT="587"
```

The application reads:

| Variable | Purpose | Default |
|---|---|---|
| `OA_SMTP_EMAIL` | Sender mailbox | Not configured |
| `OA_SMTP_PASSWORD` | SMTP/App Password | Not configured |
| `OA_SMTP_SERVER` | SMTP server | `smtp.gmail.com` |
| `OA_SMTP_PORT` | SMTP port | `587` |

**Recipient address:** entered in the Patient Email field when creating the test profile.  
**Sender address:** `OA_SMTP_EMAIL`.  
**Security:** never place credentials directly in the source code, README, screenshots, public issue, or repository. Use a dedicated account and follow your institution's privacy and data-handling rules. Email reports only with appropriate consent and authorization.

## 10. Data storage and privacy

The application creates local files/folders for user accounts, patient profiles, test summaries, sensor/test data, generated reports, research cache, and pending email jobs. Exact generated filenames/folders may depend on the workflow and test.

Before publishing or sharing this repository:

- Remove real patient names, emails, ages when identifying, IDs, raw sensor recordings, and generated reports from the repository.
- Never commit `.env` files, SMTP passwords, Google App Passwords, or other secrets.
- Restrict access to the computer and folders containing patient information.
- Obtain appropriate consent and institutional approval before collecting or emailing identifiable data.
- Apply retention, deletion, backup, and access-control policies suitable for your setting.
- Do not upload identifiable patient data to public datasets, issue trackers, or public repositories.

The synthetic dataset included in `data/` is not patient data.

## 11. Developer guide

### Repository layout

```text
OA_Knee_Gait_Screening_GitHub/
├── app/
│   └── oa_gait_screening.py       # Main Tkinter application and embedded model
├── data/
│   └── synthetic_oa_sensor_dataset.xlsx
├── docs/
│   └── oa_model_test_report.txt   # Historical synthetic-data report
├── firmware/
│   └── ESP32_DATA_PROTOCOL.md     # Expected ESP32 HTTP/JSON interface
├── models/
│   └── README.md                 # Model provenance and compatibility notes
├── requirements.txt
├── .gitignore
├── LICENSE
└── README.md
```

### Main code areas

The main implementation is in `app/oa_gait_screening.py`:

- **Configuration:** ESP32 host, window settings, model feature names, email environment variables.
- **Feature extraction:** functions for IMU magnitude and gait-feature calculation.
- **Integrated model:** `load_integrated_gait_model()` loads the embedded model; `predict_integrated_gait()` prepares the 12-feature input and returns the model output.
- **Dashboard:** `Dashboard` manages the sensor connection, test state, live metrics, and result display.
- **Account and patient flow:** `LoginPage`, `PatientDetailsPage`, and `HistoryPage` manage the local user interface and navigation.
- **Email:** `send_report_email()`, `queue_report_for_email()`, and `send_pending_reports()` handle SMTP sending and retry queue behavior.
- **Application startup:** the `if __name__ == "__main__"` block creates the Tkinter root and opens the login page.

### Run and inspect

```bash
# Activate the virtual environment first
python app/oa_gait_screening.py
```

For a quick syntax check:

```bash
python -m py_compile app/oa_gait_screening.py
```

### ESP32 integration contract

The desktop app expects:

- Base URL: `http://192.168.4.1`
- `GET /info`: a JSON response (used as a connection/info check).
- `GET /data`: one JSON object containing `t`, `w`, and `d`.

Example:

```json
{
  "t": 123456,
  "w": 1,
  "d": [0.01, 0.02, 0.03, 1.1, 1.2, 1.3, 0.04, 0.05, 0.06, 2.1, 2.2, 2.3]
}
```

- `t`: monotonically changing timestamp in milliseconds. Repeated timestamps are ignored.
- `w`: walking/valid-sample flag; samples are accepted when it is `1`.
- `d`: exactly 12 numeric values in this order: thigh accelerometer X/Y/Z; thigh gyroscope X/Y/Z; shin accelerometer X/Y/Z; shin gyroscope X/Y/Z.

The protocol document contains the detailed validation checklist. Keep units, axis orientation, filtering, calibration, and sampling rate consistent with the model's expected input. The integrated feature extractor assumes a nominal sampling rate of 25 Hz. A syntactically valid JSON response alone does not prove that the sensors are calibrated correctly.

### Model integration guidance

The primary integrated Random Forest model is embedded in the source as `INTEGRATED_GAIT_MODEL_B64`. Its feature list is `INTEGRATED_GAIT_FEATURES` (12 features). The application also contains older 31-feature definitions/legacy references. The separate legacy file `OA_IMU_prototype_random_forest.joblib` was not included in the recovered project and must not be fabricated or replaced with an unrelated estimator.

When modifying model integration:

1. Preserve the exact feature order expected by the estimator.
2. Preserve the training-time units, sampling assumptions, sensor orientation, and preprocessing.
3. Validate array length, numeric values, missing values, and sample rate before inference.
4. Keep training and test participants separate when evaluating a model; avoid data leakage.
5. Evaluate with real, appropriately consented and labelled data before making clinical performance claims.
6. Record model version, training dataset provenance, dependency versions, and evaluation protocol.
7. Only load trusted model serialization files. Joblib/pickle artifacts can execute code during loading and are version-sensitive.

### Adding or changing features

- Keep UI changes inside the relevant Tkinter page/class.
- Keep network I/O off the Tkinter main thread; update widgets through the application's queue/`after` mechanism.
- Handle ESP32 timeouts and malformed JSON without crashing the GUI.
- Keep SMTP secrets in environment variables.
- Add tests for feature extraction, input validation, report generation, and model compatibility before changing the workflow.
- Update this README and `firmware/ESP32_DATA_PROTOCOL.md` whenever the data contract changes.

### GitHub publishing

Review `.gitignore` and run `git status` before committing. Confirm that no patient folders, generated reports, local account files, caches, credentials, or raw test data are staged.

```bash
git init
git add .
git status
git commit -m "Document AI knee OA gait screening prototype"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/YOUR_REPOSITORY.git
git push -u origin main
```

Replace the example remote with your own repository URL. Do not publish private patient information or credentials.

## 12. ESP32 firmware interface

The original ESP32 Arduino `.ino` firmware was not present in the recovered project. A compatible firmware implementation must:

1. Start a Wi-Fi access point reachable by the computer.
2. Use the IP address expected by the Python app (`192.168.4.1` unless the Python configuration is changed too).
3. Serve valid JSON from `/info`.
4. Serve the `/data` JSON object described above, with a changing timestamp and 12 numeric sensor channels.
5. Apply the calibration and filtering expected by the model pipeline.

See [`firmware/ESP32_DATA_PROTOCOL.md`](firmware/ESP32_DATA_PROTOCOL.md) for the full interface and checks.

## 13. Model and dataset information

- The app contains an embedded serialized 12-feature Random Forest prototype model.
- The embedded model metadata indicates it was serialized with scikit-learn 1.8.0. The dependency is pinned to `scikit-learn==1.8.0` for compatibility.
- `data/synthetic_oa_sensor_dataset.xlsx` contains 600 synthetic records for development/testing. It is not a real patient dataset and should never be represented as clinical evidence.
- `docs/oa_model_test_report.txt` records a historical accuracy of 85.56% on synthetic data. This number is not clinical accuracy, not a validated sensitivity/specificity estimate, and not evidence of real-world diagnostic performance.
- The model's class labels and output describe prototype gait patterns. They do not establish the presence or severity of osteoarthritis.

## 14. Troubleshooting

### `ModuleNotFoundError` when starting the app

Activate the virtual environment and install requirements:

```bash
python -m pip install -r requirements.txt
```

### NumPy tries to compile or install fails on Python 3.14

Use 64-bit Python 3.11 and create a fresh `.venv` as described in the installation section. Do not try to force an old NumPy release to compile under an unsupported interpreter.

### ESP32 shows disconnected

- Connect the computer to the ESP32 access point.
- Check that the ESP32 is powered and the firmware is running.
- Open `http://192.168.4.1/info` in a browser.
- Check the IP address in the Python source and firmware agree.
- Confirm the endpoint returns valid JSON and that local firewall settings are not blocking the connection.

### `/data` response is missing or malformed

Confirm that it includes a changing numeric `t`, a valid `w` flag, and exactly 12 numeric values in `d`. Confirm the channel order in the firmware protocol. Check sensor wiring and calibration.

### Email is not sent

- Confirm `OA_SMTP_EMAIL` and `OA_SMTP_PASSWORD` are set in the environment used to launch the app.
- Restart the terminal and app after using `setx` on Windows.
- Use a valid provider-approved app password, not the normal Gmail password.
- Check internet access, SMTP host, and port.
- Use **Sync Pending Emails** to retry queued messages after correcting the issue.
- Check spam/junk folders and verify the recipient address.

### Model compatibility or loading error

Use the dependency versions in `requirements.txt`, especially scikit-learn 1.8.0. Do not download arbitrary model files or rename a different model to the missing legacy filename. The embedded 12-feature model is distinct from the old 31-feature legacy model.

### Tkinter is unavailable on Linux

Install the distribution's Tkinter package, commonly:

```bash
sudo apt install python3-tk
```

## 15. Known limitations and missing assets

- Original ESP32 Arduino firmware source (`.ino`) was not recovered.
- The separate legacy 31-feature `OA_IMU_prototype_random_forest.joblib` model was not recovered; the integrated 12-feature model is embedded in the Python source.
- No original real-world labelled gait dataset was recovered. The included spreadsheet is synthetic.
- The historical 85.56% result is based on synthetic data only.
- Hardware calibration, sensor placement, sampling consistency, and live end-to-end prediction must be verified on the actual prototype.
- No clinical validation or regulatory approval is claimed.
- Email requires the operator's own SMTP credentials and network access.

## 16. Future development

Potential next steps include recovering and version-controlling the exact ESP32 firmware, adding automated tests, documenting sensor calibration, implementing secure user authentication and role-based access, adding encrypted storage and audit logs, improving export controls, and validating the model with an ethically approved and representative clinical dataset.

## 17. License

See the [`LICENSE`](LICENSE) file. If you reuse third-party code, model artifacts, or datasets, verify and preserve their separate licenses and attribution requirements.
