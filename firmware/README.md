# ESP32 Dual-MPU6050 Firmware

## Hardware
- ESP32 development board
- Two MPU6050 modules
- Both modules share I2C: SDA GPIO 21, SCL GPIO 22, common GND and 3.3V-compatible power
- Thigh MPU6050: address `0x68` (AD0 low)
- Shin MPU6050: address `0x69` (AD0 high)

## Arduino IDE libraries
Install these libraries from Library Manager:
- Adafruit MPU6050
- Adafruit Unified Sensor

`Wire`, `WiFi`, and `WebServer` are included with the ESP32 Arduino board package.

## Upload
1. Select the correct ESP32 board and serial port in Arduino IDE.
2. Open `OA_IMU_ESP32_Firmware.ino`.
3. Compile and upload.
4. Open Serial Monitor at 115200 baud.
5. Keep both sensors still during calibration.
6. Connect the computer to Wi-Fi `Gait_ML_Collector` (password `password123`).
7. Open `http://192.168.4.1/info` to verify the device and `http://192.168.4.1/` for the browser CSV collector.

## HTTP API

### `GET /info`
Returns device, AP, sensor readiness, calibration state, sample rate and sample count. The Python dashboard only requires this endpoint to return valid JSON for its connection check.

### `GET /data`
Returns one latest sample:

```json
{
  "ready": true,
  "t": 123456,
  "w": 1,
  "d": [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
}
```

- `t`: ESP32 uptime in milliseconds, updated with each sensor sample
- `w`: `1` when the walking detector is active, otherwise `0`
- `d`: exactly 12 values in this order: thigh acceleration XYZ, thigh gyro XYZ, shin acceleration XYZ, shin gyro XYZ
- acceleration units: m/s²; gyroscope units: rad/s (Adafruit Unified Sensor convention)

The Python dashboard uses `t`, `w`, and `d`. The `ready` field is additional status information.

## Calibration and walking detector notes
- The calibration preserves gravity as approximately `-9.81 m/s²` on each sensor's Y axis. Mount both sensors so that this assumption is true, or revise the calibration axis/sign if the physical orientation differs.
- The initial impact threshold is `15.5 m/s²`, with a 250 ms debounce and a 1.2 s walking hold period. These are prototype settings and need empirical tuning for the sensor mounting and participant gait.
- The sample cache is updated at a nominal 25 Hz. HTTP polling can receive repeated timestamps if it polls faster than the sensor update; the Python dashboard is expected to ignore duplicate timestamps.
- This firmware is a recreated and improved version based on the code supplied in the conversation; it is not a recovered copy of any previously missing original `.ino` file.

## Troubleshooting
- If either sensor is not found, check common GND, SDA/SCL wiring, power, and AD0 address selection. The Serial Monitor identifies which address failed.
- If `/info` does not open, confirm the computer is connected to the ESP32 AP and browse to `192.168.4.1`.
- If walking is never detected, inspect sensor orientation and adjust `WALKING_THRESHOLD` after observing actual sensor values. Do not assume the default is suitable for every mounting position.
