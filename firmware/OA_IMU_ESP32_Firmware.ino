#include <Wire.h>
#include <Adafruit_MPU6050.h>
#include <Adafruit_Sensor.h>
#include <WiFi.h>
#include <WebServer.h>

// ============================================================
// AI KNEE OA GAIT SCREENING - DUAL MPU6050 ESP32 FIRMWARE
// Compatible with the Python dashboard's /info and /data API.
// Also provides a browser-based CSV data collector at "/".
// ============================================================

// ---------- USER CONFIGURATION ----------
const char* WIFI_SSID = "Gait_ML_Collector";
const char* WIFI_PASSWORD = "password123"; // At least 8 characters
constexpr int I2C_SDA_PIN = 21;
constexpr int I2C_SCL_PIN = 22;
constexpr uint32_t SAMPLE_RATE_HZ = 25;
constexpr uint32_t SAMPLE_INTERVAL_US = 1000000UL / SAMPLE_RATE_HZ;

// Tune this threshold only after checking real sensor traces.
// Units are approximately m/s^2 on the calibrated shin Y axis.
constexpr float WALKING_THRESHOLD = 15.5f;
constexpr uint32_t STEP_DEBOUNCE_MS = 250;
constexpr uint32_t WALKING_HOLD_MS = 1200;
constexpr int CALIBRATION_SAMPLES = 100;

WebServer server(80);
Adafruit_MPU6050 thighMPU;
Adafruit_MPU6050 shinMPU;

bool sensorsReady = false;
bool calibrated = false;
bool isWalking = false;
uint32_t lastSampleUs = 0;
uint32_t lastImpactMs = 0;
uint32_t lastAcceptedImpactMs = 0;
uint32_t sampleTimestampMs = 0;
uint32_t sampleCounter = 0;

// Calibration offsets. Y-axis gravity is retained as -9.81 m/s^2,
// matching the convention in the supplied original firmware.
float t_ax_off = 0, t_ay_off = 0, t_az_off = 0;
float t_gx_off = 0, t_gy_off = 0, t_gz_off = 0;
float s_ax_off = 0, s_ay_off = 0, s_az_off = 0;
float s_gx_off = 0, s_gy_off = 0, s_gz_off = 0;

// Latest sample in the exact order expected by the Python dashboard:
// thigh Acc XYZ, thigh Gyro XYZ, shin Acc XYZ, shin Gyro XYZ.
float latestData[12] = {0};

const char HTML_PAGE[] PROGMEM = R"rawliteral(
<!DOCTYPE html>
<html><head>
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Smart Gait ML Data Collector</title>
<style>
body{font-family:Arial,sans-serif;text-align:center;background:#f4f4f9;padding:20px}
.card{background:#fff;padding:20px;border-radius:10px;box-shadow:0 4px 8px #0002;display:inline-block;width:90%;max-width:420px}
button{font-size:1.1em;font-weight:bold;padding:15px;color:white;background:#007bff;border:0;border-radius:5px;cursor:pointer;width:100%;margin:12px 0}
button.recording{background:#dc3545}h2{color:#333}#status{font-weight:bold;font-size:1.2em;margin:12px}
#walk{font-weight:bold;font-size:1.1em;padding:12px;border-radius:5px;background:#eee;color:#555}
.walking{background:#d4edda!important;color:#155724!important}.standing{background:#fff3cd!important;color:#856404!important}
.small{font-size:.85em;color:#666}
</style>
<script>
let recording=false,csvContent="",rowCount=0;
const header="Timestamp_ms,Thigh_Acc_X,Thigh_Acc_Y,Thigh_Acc_Z,Thigh_Gyr_X,Thigh_Gyr_Y,Thigh_Gyr_Z,Shin_Acc_X,Shin_Acc_Y,Shin_Acc_Z,Shin_Gyr_X,Shin_Gyr_Y,Shin_Gyr_Z\n";
function toggleRecording(){
 const b=document.getElementById('recordBtn'); recording=!recording;
 if(recording){csvContent=header;rowCount=0;b.textContent='Stop & Download CSV';b.classList.add('recording');document.getElementById('status').textContent='0 rows collected';}
 else{b.textContent='Start New Recording';b.classList.remove('recording');document.getElementById('walk').className='';document.getElementById('walk').textContent='System idle';if(rowCount>0)downloadCSV();else document.getElementById('status').textContent='No walking samples collected';}
}
function downloadCSV(){const blob=new Blob([csvContent],{type:'text/csv'});const url=URL.createObjectURL(blob);const a=document.createElement('a');a.href=url;a.download='gait_training_data.csv';document.body.appendChild(a);a.click();a.remove();URL.revokeObjectURL(url);document.getElementById('status').textContent='File saved ('+rowCount+' rows)';}
async function poll(){if(!recording)return;try{const r=await fetch('/data',{cache:'no-store'});const d=await r.json();const w=document.getElementById('walk');if(d.ready!==true){w.className='standing';w.textContent='Sensor not ready';return;}if(d.w===1){w.className='walking';w.textContent='WALKING DETECTED - RECORDING';if(d.t!==window.lastSavedTimestamp){csvContent+=d.t+','+d.d.join(',')+'\n';rowCount++;window.lastSavedTimestamp=d.t;document.getElementById('status').textContent=rowCount+' rows collected';}}else{w.className='standing';w.textContent='STANDING / WAITING';}}
 catch(e){document.getElementById('status').textContent='Connection error - retrying';}}
setInterval(poll,40);
</script></head>
<body><div class="card"><h2>Machine Learning Data Collector</h2>
<button id="recordBtn" onclick="toggleRecording()">Start Recording</button>
<div id="walk">System idle</div><div id="status">Ready</div>
<p class="small">Connect to the ESP32 Wi-Fi, then record while walking naturally.</p>
<p class="small">Live API: <a href="/info">Device information</a></p>
</div></body></html>
)rawliteral";

void setSensorConfiguration(Adafruit_MPU6050 &sensor) {
  sensor.setAccelerometerRange(MPU6050_RANGE_16_G);
  sensor.setGyroRange(MPU6050_RANGE_1000_DEG);
  sensor.setFilterBandwidth(MPU6050_BAND_184_HZ);
}

bool readBothSensors(sensors_event_t &ta, sensors_event_t &tg,
                     sensors_event_t &sa, sensors_event_t &sg) {
  sensors_event_t tt, st;
  thighMPU.getEvent(&ta, &tg, &tt);
  shinMPU.getEvent(&sa, &sg, &st);
  return true;
}

void calibrateSensors() {
  Serial.println("Keep both sensors still. Calibrating for about 3 seconds...");
  delay(2000);

  t_ax_off=t_ay_off=t_az_off=0;
  t_gx_off=t_gy_off=t_gz_off=0;
  s_ax_off=s_ay_off=s_az_off=0;
  s_gx_off=s_gy_off=s_gz_off=0;

  for (int i=0; i<CALIBRATION_SAMPLES; ++i) {
    sensors_event_t ta,tg,sa,sg;
    readBothSensors(ta,tg,sa,sg);
    t_ax_off += ta.acceleration.x; t_ay_off += ta.acceleration.y; t_az_off += ta.acceleration.z;
    t_gx_off += tg.gyro.x;        t_gy_off += tg.gyro.y;        t_gz_off += tg.gyro.z;
    s_ax_off += sa.acceleration.x; s_ay_off += sa.acceleration.y; s_az_off += sa.acceleration.z;
    s_gx_off += sg.gyro.x;         s_gy_off += sg.gyro.y;         s_gz_off += sg.gyro.z;
    delay(10);
  }

  t_ax_off/=CALIBRATION_SAMPLES;
  t_ay_off=(t_ay_off/CALIBRATION_SAMPLES)-(-9.81f);
  t_az_off/=CALIBRATION_SAMPLES;
  t_gx_off/=CALIBRATION_SAMPLES; t_gy_off/=CALIBRATION_SAMPLES; t_gz_off/=CALIBRATION_SAMPLES;

  s_ax_off/=CALIBRATION_SAMPLES;
  s_ay_off=(s_ay_off/CALIBRATION_SAMPLES)-(-9.81f);
  s_az_off/=CALIBRATION_SAMPLES;
  s_gx_off/=CALIBRATION_SAMPLES; s_gy_off/=CALIBRATION_SAMPLES; s_gz_off/=CALIBRATION_SAMPLES;

  calibrated=true;
  Serial.println("Calibration complete.");
  Serial.println("IMPORTANT: This calibration assumes gravity is approximately -Y for both sensors.");
}

void updateWalkingState(float calibratedShinY, uint32_t nowMs) {
  // The supplied firmware's threshold logic is retained, with debounce added
  // to reduce repeated triggers from one impact.
  const float impactSignal = -calibratedShinY;
  if (impactSignal > WALKING_THRESHOLD &&
      (nowMs - lastAcceptedImpactMs) >= STEP_DEBOUNCE_MS) {
    lastAcceptedImpactMs = nowMs;
    lastImpactMs = nowMs;
    isWalking = true;
  }
  if ((nowMs - lastImpactMs) > WALKING_HOLD_MS) {
    isWalking = false;
  }
}

void acquireSample() {
  sensors_event_t ta,tg,sa,sg;
  readBothSensors(ta,tg,sa,sg);

  latestData[0]  = ta.acceleration.x - t_ax_off;
  latestData[1]  = ta.acceleration.y - t_ay_off;
  latestData[2]  = ta.acceleration.z - t_az_off;
  latestData[3]  = tg.gyro.x - t_gx_off;
  latestData[4]  = tg.gyro.y - t_gy_off;
  latestData[5]  = tg.gyro.z - t_gz_off;
  latestData[6]  = sa.acceleration.x - s_ax_off;
  latestData[7]  = sa.acceleration.y - s_ay_off;
  latestData[8]  = sa.acceleration.z - s_az_off;
  latestData[9]  = sg.gyro.x - s_gx_off;
  latestData[10] = sg.gyro.y - s_gy_off;
  latestData[11] = sg.gyro.z - s_gz_off;

  sampleTimestampMs = millis();
  ++sampleCounter;
  updateWalkingState(latestData[7], sampleTimestampMs);
}

void handleRoot() {
  server.send_P(200, "text/html", HTML_PAGE);
}

void handleInfo() {
  String json = "{";
  json += "\"ok\":true,";
  json += "\"device\":\"ESP32 Dual MPU6050 Gait Collector\",";
  json += "\"ssid\":\"" + String(WIFI_SSID) + "\",";
  json += "\"ip\":\"" + WiFi.softAPIP().toString() + "\",";
  json += "\"sensor_ready\":" + String(sensorsReady ? "true" : "false") + ",";
  json += "\"calibrated\":" + String(calibrated ? "true" : "false") + ",";
  json += "\"sample_rate_hz\":" + String(SAMPLE_RATE_HZ) + ",";
  json += "\"sample_count\":" + String(sampleCounter) + ",";
  json += "\"walking\":" + String(isWalking ? "true" : "false");
  json += "}";
  server.send(200, "application/json", json);
}

void handleData() {
  String json;
  json.reserve(300);
  json = "{";
  json += "\"ready\":" + String((sensorsReady && calibrated) ? "true" : "false") + ",";
  json += "\"t\":" + String(sampleTimestampMs) + ",";
  json += "\"w\":" + String(isWalking ? 1 : 0) + ",";
  json += "\"d\":[";
  for (int i=0; i<12; ++i) {
    if (i) json += ",";
    json += String(latestData[i], 4);
  }
  json += "]}";
  server.send(200, "application/json", json);
}

void setup() {
  Serial.begin(115200);
  delay(200);
  Serial.println();
  Serial.println("Starting AI Knee OA dual-IMU gait firmware...");

  Wire.begin(I2C_SDA_PIN, I2C_SCL_PIN);
  Wire.setClock(400000);

  const bool thighFound = thighMPU.begin(0x68);
  const bool shinFound  = shinMPU.begin(0x69);
  if (!thighFound || !shinFound) {
    Serial.println("ERROR: MPU6050 initialization failed.");
    Serial.printf("Thigh MPU (0x68): %s\n", thighFound ? "OK" : "NOT FOUND");
    Serial.printf("Shin MPU  (0x69): %s\n", shinFound ? "OK" : "NOT FOUND");
    sensorsReady = false;
  } else {
    sensorsReady = true;
    setSensorConfiguration(thighMPU);
    setSensorConfiguration(shinMPU);
    calibrateSensors();
    acquireSample();
  }

  WiFi.mode(WIFI_AP);
  const bool apStarted = WiFi.softAP(WIFI_SSID, WIFI_PASSWORD);
  if (apStarted) {
    Serial.println("Wi-Fi access point started.");
    Serial.print("SSID: "); Serial.println(WIFI_SSID);
    Serial.print("IP: "); Serial.println(WiFi.softAPIP());
  } else {
    Serial.println("ERROR: Wi-Fi access point could not start.");
  }

  server.on("/", HTTP_GET, handleRoot);
  server.on("/info", HTTP_GET, handleInfo);
  server.on("/data", HTTP_GET, handleData);
  server.onNotFound([]() { server.send(404, "application/json", "{\"error\":\"not_found\"}"); });
  server.begin();
  Serial.println("HTTP server started. Open http://192.168.4.1/info");
  if (!sensorsReady) Serial.println("Fix sensor wiring/addresses, then restart the ESP32.");
}

void loop() {
  server.handleClient();

  if (sensorsReady && calibrated) {
    const uint32_t nowUs = micros();
    if ((uint32_t)(nowUs - lastSampleUs) >= SAMPLE_INTERVAL_US) {
      lastSampleUs += SAMPLE_INTERVAL_US;
      // Avoid trying to catch up with a burst after a delayed HTTP request.
      if ((uint32_t)(nowUs - lastSampleUs) > SAMPLE_INTERVAL_US * 3) {
        lastSampleUs = nowUs;
      }
      acquireSample();
    }
  }
  delay(1);
}
