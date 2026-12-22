# ESP32 firmware interface expected by the Python app

The original Arduino `.ino` source was not found in the recovered project files. This document records the interface expected by `app/oa_gait_screening.py` so the matching firmware can be restored or reimplemented.

## Wi-Fi / HTTP

- ESP32 access point reachable by the computer at `192.168.4.1`.
- `GET /info` returns valid JSON. The app only checks that the response parses as JSON.
- `GET /data` returns one JSON object per poll:

```json
{
  "t": 123456,
  "w": 1,
  "d": [0.01, 0.02, 0.03, 1.1, 1.2, 1.3, 0.04, 0.05, 0.06, 2.1, 2.2, 2.3]
}
```

- `t`: monotonically changing timestamp in milliseconds (the app skips repeated timestamps).
- `w`: walking/valid-sample flag; only `1` samples are stored.
- `d`: exactly 12 calibrated numeric channels, in this order:
  1. thigh accelerometer X, Y, Z
  2. thigh gyroscope X, Y, Z
  3. shin accelerometer X, Y, Z
  4. shin gyroscope X, Y, Z

The app expects calibrated values and does not perform a second calibration. Keep units, axis orientation, sampling rate, filtering, and calibration consistent with the model's training pipeline. The integrated gait feature extractor assumes nominally 25 Hz sampling.

## Sensor wiring (typical ESP32 I2C)

Use the board's configured SDA/SCL pins, common ground, and appropriate sensor supply voltage. Two MPU6050 modules on one I2C bus need distinct addresses, commonly `0x68` and `0x69` by configuring AD0 on one module. Verify the exact board and breakout voltage requirements before wiring.

## Validation checklist

- Confirm `/info` returns JSON in a browser at `http://192.168.4.1/info`.
- Confirm `/data` returns `t`, `w`, and a 12-element numeric `d` array.
- Verify timestamp increments and sample cadence is approximately 25 Hz.
- Verify sensor placement and axis mapping before collecting any test data.
- Do not treat a working HTTP connection as evidence that the sensor calibration or model output is clinically valid.
