# Model files

The primary 12-feature Random Forest model is embedded as a base64 serialized object inside `app/oa_gait_screening.py` under `INTEGRATED_GAIT_MODEL_B64`; the app loads it in `load_integrated_gait_model()`.

The separate legacy file `OA_IMU_prototype_random_forest.joblib` is referenced by older/parallel code paths in the application but was not present in the recovered files. Do not create a fake model file to satisfy that path. The primary integrated model and legacy 31-feature model are different model interfaces.

The serialized estimator metadata indicates scikit-learn 1.8.0. Serialized Python models are not guaranteed to load across arbitrary package versions. Only load trusted pickle/joblib content.
