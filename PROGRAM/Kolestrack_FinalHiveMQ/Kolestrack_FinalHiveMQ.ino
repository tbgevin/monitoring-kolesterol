/*
  ==================================================================
  FIRMWARE FINAL v3 — KolesTrack ESP32-S3 (HiveMQ Cloud + TLS)
  ==================================================================
  Basis: Kolestrack_Final.ino (tahap 4b) + penambahan:

  - Konfigurasi via Serial (CMD), BUKAN WiFiManager/AP portal:
      * SSID/password WiFi disimpan permanen di NVS (Preferences),
        dibaca ulang tiap boot.
      * Broker MQTT SEKARANG KONSTAN (HiveMQ Cloud) -- tidak lagi
        bisa diubah lewat Serial config, karena alamatnya tetap.
      * ESP32 SELALU coba kredensial WiFi tersimpan dulu.
      * Kalau gagal, device kasih opsi lewat Serial Monitor:
          'retry'  -> coba lagi pakai kredensial SAMA
          'config' -> input SSID/password WiFi BARU

  - Deep sleep: wake HANYA via tombol fisik (ext1), tanpa timer/backoff,
    karena device selalu ditemani user saat dinyalakan. Titik-titik yang
    memicu sleep:
      1. WiFi gagal & user tidak merespon (retry/config) dalam 30 detik
      2. MQTT gagal terus & tidak ada interaksi Serial selama 15 menit
      3. State IDLE tanpa aktivitas apapun selama 15 menit

  - Tombol (PIN_BUTTON) dipakai 2 konteks berbeda (dibedakan oleh state,
    bukan pin berbeda):
      DEEP SLEEP      -> tekan          -> wake (reboot penuh)
      WAITING_CONFIRM -> tekan singkat  -> MULAI ukur
      WAITING_CONFIRM -> tahan >1.5s    -> BATAL

  - Dev mode (Serial command "devmode on" / "devmode off"): status tersimpan
    permanen di NVS, dipakai buat matikan sementara SEMUA pemicu sleep saat
    development.

  FILE PENDAMPING (satu folder, TIDAK BERUBAH):
    - cnn_preprocessing.h
    - model_kolesterol.h

  LIBRARY: PubSubClient, Chirale_TensorFlowLite, MAX30105 (SparkFun),
           Adafruit_GFX, Adafruit_SSD1306, Preferences (bawaan core)

  ISI KONFIGURASI di bawah sebelum upload.
  Tools -> CPU Frequency: set 80MHz (runtime yang naikkan ke 240 saat inferensi)
  ==================================================================
*/

#include <Arduino.h>
#include <Wire.h>
#include <WiFi.h>
#include <WiFiClientSecure.h>
#include <Preferences.h>
#include <PubSubClient.h>
#include "esp_wifi.h"
#include "esp_sleep.h"
#include "driver/rtc_io.h"

#include "MAX30105.h"
#include <Adafruit_GFX.h>
#include <Adafruit_SSD1306.h>

#include "cnn_preprocessing.h"
#include "model_kolesterol.h"

#include <Chirale_TensorFlowLite.h>
#include "tensorflow/lite/micro/all_ops_resolver.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/schema/schema_generated.h"

// ================================================================
// KONFIGURASI — WAJIB DIISI (nilai default, cuma dipakai saat NVS kosong)
// ================================================================
const char* DEFAULT_SSID       = "___aalzena";
const char* DEFAULT_PASS       = "10200714";
const char* MQTT_BROKER_HOST   = "630c2d3227d74b7fad09b25826f98ed7.s1.eu.hivemq.cloud";
const int   MQTT_PORT          = 8883;
const char* MQTT_USERNAME      = "kolestrack_device";
const char* MQTT_PASSWORD      = "Kolestrack";
const char* DEVICE_ID          = "esp32a";

// ---- Pin ----
#define SDA_L 5
#define SCL_L 4
#define SDA_R 9
#define SCL_R 8
#define OLED_ADDR 0x3C
const int PIN_BUTTON = 6;   // PASTIKAN pin ini RTC-capable (GPIO 0-21 di ESP32-S3)

// ---- Timing ----
static const int FS_ACQ        = 100;
static const int DURATION_SEC  = 5;
static const int N_ACQ         = FS_ACQ * DURATION_SEC;  // 500
static const int COUNTDOWN_SEC = 3;
static const uint32_t LONG_PRESS_MS = 1500;  // >1.5s = BATAL

// ---- Deep sleep & timeout ----
static const unsigned long IDLE_TIMEOUT_MS       = 15UL * 60UL * 1000UL;
static const unsigned long MQTT_WAIT_TIMEOUT_MS  = 15UL * 60UL * 1000UL;
static const unsigned long WIFI_CONNECT_TIMEOUT_MS = 15000;
static const unsigned long WIFI_PROMPT_TIMEOUT_MS  = 30000;

// ---- Sensor ----
static const uint8_t LED_CURRENT = 40;
static const uint8_t SAMPLE_AVG  = 1;
static const uint8_t LED_MODE    = 2;
static const int     SAMPLE_RATE = 100;
static const int     PULSE_WIDTH = 215;
static const int     ADC_RANGE   = 4096;

// ---- Threshold klasifikasi ----
static const float THR_CUKUP  = 0.50f;
static const float THR_TINGGI = 0.60f;
const char* LABELS[3] = {"Normal", "Cukup Tinggi", "Tinggi"};

// ================================================================
// TOPIK MQTT
// ================================================================
String TOPIC_CMD    = String("kolestrack/device/") + DEVICE_ID + "/cmd";
String TOPIC_STATUS = String("kolestrack/device/") + DEVICE_ID + "/status";

// ================================================================
// STATE MACHINE
// ================================================================
enum DeviceState { IDLE, WAITING_CONFIRM, MEASURING };
volatile DeviceState state = IDLE;
String current_user = "";
String current_user_name = "";

void doMeasurement();
void publishRawData(const String& user);
void cancelMeasurement(const String& user, const String& reason);
void resetActivityTimer();
void goToDeepSleep();
void connectMQTT();
void configViaSerial();
bool tryConnectWiFi();
void connectWiFiWithOptions();

// ================================================================
// OBJEK
// ================================================================
TwoWire I2CL = TwoWire(0);
TwoWire I2CR = TwoWire(1);
MAX30105 sensorL, sensorR;
Adafruit_SSD1306 display(128, 64, &I2CR, -1);
WiFiClientSecure espClient;
PubSubClient mqtt(espClient);
Preferences prefs;

// ---- Kredensial WiFi -- dibaca dari NVS saat boot, bisa diubah via Serial ----
String savedSSID     = "";
String savedPass     = "";

unsigned long lastActivityTime = 0;
bool devModeActive = false;
bool displayReady = false;

static uint32_t irL[N_ACQ], redL[N_ACQ], irR[N_ACQ], redR[N_ACQ];

constexpr int kTensorArenaSize = 45 * 1024;
alignas(16) static uint8_t tensor_arena[kTensorArenaSize];
namespace {
    const tflite::Model* tfl_model = nullptr;
    tflite::MicroInterpreter* interpreter = nullptr;
    TfLiteTensor* tfl_input = nullptr;
    TfLiteTensor* tfl_output = nullptr;
}

// ================================================================
// DIRECT I2C FIFO READ
// ================================================================
#define MAX30102_ADDRESS 0x57
#define REG_FIFO_WR_PTR  0x04
#define REG_FIFO_DATA    0x07

static int fifoAvailable(TwoWire &wire) {
    wire.beginTransmission(MAX30102_ADDRESS);
    wire.write(REG_FIFO_WR_PTR); wire.endTransmission(false);
    wire.requestFrom(MAX30102_ADDRESS, (uint8_t)3);
    if (wire.available() < 3) return 0;
    uint8_t wr = wire.read() & 0x1F; wire.read(); uint8_t rd = wire.read() & 0x1F;
    int n = (int)wr - (int)rd; if (n < 0) n += 32; return n;
}
static bool fifoReadOne(TwoWire &wire, uint32_t &red, uint32_t &ir) {
    wire.beginTransmission(MAX30102_ADDRESS);
    wire.write(REG_FIFO_DATA); wire.endTransmission(false);
    wire.requestFrom(MAX30102_ADDRESS, (uint8_t)6);
    if (wire.available() < 6) return false;
    uint32_t r1=wire.read(),r2=wire.read(),r3=wire.read(),r4=wire.read(),r5=wire.read(),r6=wire.read();
    red = ((r1<<16)|(r2<<8)|r3)&0x3FFFF; ir = ((r4<<16)|(r5<<8)|r6)&0x3FFFF;
    return true;
}

void setLED(bool on) {
    uint8_t c = on ? LED_CURRENT : 0;
    sensorL.setPulseAmplitudeRed(c); sensorL.setPulseAmplitudeIR(c);
    sensorR.setPulseAmplitudeRed(c); sensorR.setPulseAmplitudeIR(c);
}

int acquire() {
    sensorL.clearFIFO(); sensorR.clearFIFO(); delay(200);
    { int a=fifoAvailable(I2CL); for(int i=0;i<a;i++){uint32_t r,ir;fifoReadOne(I2CL,r,ir);}
      int b=fifoAvailable(I2CR); for(int i=0;i<b;i++){uint32_t r,ir;fifoReadOne(I2CR,r,ir);} }
    int iL=0,iR=0; uint32_t tEnd = millis() + (DURATION_SEC + 1) * 1000;
    while (millis() < tEnd) {
        int aL=fifoAvailable(I2CL), aR=fifoAvailable(I2CR);
        for(int k=0;k<aL&&iL<N_ACQ;k++){uint32_t vR,vI;if(!fifoReadOne(I2CL,vR,vI))break;if(vI==0&&vR==0)continue;irL[iL]=vI;redL[iL]=vR;iL++;}
        for(int k=0;k<aR&&iR<N_ACQ;k++){uint32_t vR,vI;if(!fifoReadOne(I2CR,vR,vI))break;if(vI==0&&vR==0)continue;irR[iR]=vI;redR[iR]=vR;iR++;}
        if(iL>=N_ACQ&&iR>=N_ACQ)break;
        vTaskDelay(pdMS_TO_TICKS(5));
    }
    Serial.printf("[DEBUG acquire] iL=%d iR=%d, waktu terpakai=%lu ms\n", iL, iR, millis()-tEnd+DURATION_SEC*1000);
    return min(iL,iR);
}

bool checkFingerPresent() {
    uint64_t sum = 0;
    for (int i = 0; i < N_ACQ; i++) sum += irL[i];
    uint32_t meanIR = sum / N_ACQ;
    const uint32_t MIN_IR_THRESHOLD = 30000;
    Serial.printf("[CHECK] Mean IR_L = %u (threshold: %u)\n", meanIR, MIN_IR_THRESHOLD);
    return meanIR > MIN_IR_THRESHOLD;
}

// ================================================================
// INFERENSI
// ================================================================
int runInference(float probs_out[3]) {
    static float preprocessed[N_SAMPLES][N_CH];
    static float f_irL[N_ACQ], f_redL[N_ACQ], f_irR[N_ACQ], f_redR[N_ACQ];
    for (int i=0;i<N_ACQ;i++){ f_irL[i]=irL[i]; f_redL[i]=redL[i]; f_irR[i]=irR[i]; f_redR[i]=redR[i]; }

    preprocessSignal(f_irL, f_redL, f_irR, f_redR, preprocessed);

    float in_scale = tfl_input->params.scale;
    int32_t in_zp = tfl_input->params.zero_point;
    for (int t=0;t<N_SAMPLES;t++)
        for (int c=0;c<N_CH;c++){
            int32_t q=(int32_t)roundf(preprocessed[t][c]/in_scale)+in_zp;
            if(q<-128)q=-128; if(q>127)q=127;
            tfl_input->data.int8[t*N_CH+c]=(int8_t)q;
        }

    setCpuFrequencyMhz(240);
    interpreter->Invoke();
    setCpuFrequencyMhz(80);

    float out_scale=tfl_output->params.scale; int32_t out_zp=tfl_output->params.zero_point;
    for(int i=0;i<3;i++) probs_out[i]=(tfl_output->data.int8[i]-out_zp)*out_scale;

    if (probs_out[2] > THR_TINGGI) return 2;
    if (probs_out[1] > THR_CUKUP)  return 1;
    return 0;
}

// ================================================================
// MQTT PUBLISH HELPER
// ================================================================
void publishStatus() {
    String p;
    if (state == IDLE) p = "{\"state\":\"idle\"}";
    else p = String("{\"state\":\"busy\",\"user_id\":\"") + current_user + "\"}";
    mqtt.publish(TOPIC_STATUS.c_str(), p.c_str(), true);
}
void publishNotice(const String& user, const String& notice) {
    String topic = String("kolestrack/user/") + user + "/notice";
    String p = String("{\"notice\":\"") + notice + "\"}";
    mqtt.publish(topic.c_str(), p.c_str());
}
void publishResult(const String& user, int cls, float probs[3]) {
    String topic = String("kolestrack/user/") + user + "/result";
    char buf[220];
    snprintf(buf, sizeof(buf),
        "{\"label\":\"%s\",\"prob_normal\":%.4f,\"prob_cukup\":%.4f,\"prob_tinggi\":%.4f,\"seq\":%lu}",
        LABELS[cls], probs[0], probs[1], probs[2], millis());
    mqtt.publish(topic.c_str(), buf, true);
}
void publishRawData(const String& user) {
    const int CHUNK_SIZE = 50;
    int totalChunks = N_ACQ / CHUNK_SIZE;

    char metaTopic[64], metaPayload[80];
    snprintf(metaTopic, sizeof(metaTopic), "kolestrack/raw/%s/meta", user.c_str());
    snprintf(metaPayload, sizeof(metaPayload), "{\"total_samples\":%d,\"total_chunks\":%d}", N_ACQ, totalChunks);
    mqtt.publish(metaTopic, metaPayload);

    char csvBuf[1500];
    char chunkTopic[64];
    for (int c = 0; c < totalChunks; c++) {
        int pos = 0;
        for (int i = c*CHUNK_SIZE; i < (c+1)*CHUNK_SIZE; i++) {
            pos += snprintf(csvBuf+pos, sizeof(csvBuf)-pos, "%lu,%lu,%lu,%lu\n", irL[i], redL[i], irR[i], redR[i]);
        }
        snprintf(chunkTopic, sizeof(chunkTopic), "kolestrack/raw/%s/chunk/%d", user.c_str(), c);
        mqtt.publish(chunkTopic, csvBuf);
        mqtt.loop();
        delay(20);
    }

    char endTopic[64];
    snprintf(endTopic, sizeof(endTopic), "kolestrack/raw/%s/end", user.c_str());
    mqtt.publish(endTopic, "done");
}

// ================================================================
// OLED HELPER
// ================================================================
String truncateToFit(String text, int maxWidth, uint8_t textSize) {
    int16_t x1, y1;
    uint16_t w, h;
    display.setTextSize(textSize);
    display.getTextBounds(text, 0, 0, &x1, &y1, &w, &h);
    if (w <= maxWidth) return text;
    while (text.length() > 1) {
        text.remove(text.length() - 1);
        String withDots = text + "..";
        display.getTextBounds(withDots, 0, 0, &x1, &y1, &w, &h);
        if (w <= maxWidth) return withDots;
    }
    return text;
}

static const int8_t CENTER_X_OFFSET = 2;

void printCentered(String text, int y, uint8_t textSize, int8_t xOffset = 0) {
    text = truncateToFit(text, 124, textSize);
    int16_t x1, y1;
    uint16_t w, h;
    display.setTextSize(textSize);
    display.getTextBounds(text, 0, 0, &x1, &y1, &w, &h);
    int16_t x = (128 - w) / 2 + xOffset;
    display.setCursor(x, y);
    display.println(text);
}

void oled(const String& l1, const String& l2="", const String& l3="", const String& l4="") {
    if (!displayReady) {
        Serial.print("[OLED-skip] "); Serial.print(l1);
        if (l2.length()) { Serial.print(" | "); Serial.print(l2); }
        if (l3.length()) { Serial.print(" | "); Serial.print(l3); }
        if (l4.length()) { Serial.print(" | "); Serial.print(l4); }
        Serial.println();
        return;
    }
    display.clearDisplay();
    display.setTextColor(SSD1306_WHITE);
    display.drawFastHLine(1, 12, 126, SSD1306_WHITE);
    printCentered("KolesTrack", 3, 1);
    if (l1.length()) printCentered(l1, 18, 1);
    if (l2.length()) printCentered(l2, 32, 1);
    if (l3.length()) printCentered(l3, 44, 1);
    if (l4.length()) printCentered(l4, 56, 1);
    display.drawRect(0, 0, 128, 64, SSD1306_WHITE);
    display.display();
}

void oledBig(const String& stateWord, const String& detail1="", const String& detail2="") {
    if (!displayReady) { return; }
    display.clearDisplay();
    display.setTextColor(SSD1306_WHITE);
    if (stateWord.length() == 0) {
        String onlyLine = detail1.length() ? detail1 : detail2;
        printCentered(onlyLine, 28, 1);
        display.drawRect(0, 0, 128, 64, SSD1306_WHITE);
        display.display();
        return;
    }
    int16_t x1, y1; uint16_t w, h;
    display.setTextSize(2);
    display.getTextBounds(stateWord, 0, 0, &x1, &y1, &w, &h);
    bool needsTwoLines = (w > 118) && (stateWord.indexOf(' ') > 0);
    if (needsTwoLines) {
        int spaceIdx = stateWord.indexOf(' ');
        String line1 = stateWord.substring(0, spaceIdx);
        String line2 = stateWord.substring(spaceIdx + 1);
        printCentered(line1, 6, 2, CENTER_X_OFFSET);
        printCentered(line2, 22, 2, CENTER_X_OFFSET);
        if (detail1.length()) printCentered(detail1, detail2.length() ? 42 : 48, 1);
        if (detail2.length()) printCentered(detail2, 56, 1);
    } else {
        int stateY = (detail1.length() || detail2.length()) ? 12 : 24;
        printCentered(stateWord, stateY, 2, CENTER_X_OFFSET);
        if (detail1.length()) printCentered(detail1, detail2.length() ? 40 : 46, 1);
        if (detail2.length()) printCentered(detail2, 54, 1);
    }
    display.drawRect(0, 0, 128, 64, SSD1306_WHITE);
    display.display();
}

// ================================================================
// ACTIVITY TIMER
// ================================================================
void resetActivityTimer() {
    lastActivityTime = millis();
}

// ================================================================
// MQTT CALLBACK
// ================================================================
void mqttCallback(char* topic, byte* payload, unsigned int len) {
    resetActivityTimer();

    String msg; for(unsigned int i=0;i<len;i++) msg += (char)payload[i];
    Serial.print("CMD masuk: "); Serial.println(msg);

    String action="", user="";
    int ai = msg.indexOf("\"action\":\""); if(ai>=0){int s=ai+10;action=msg.substring(s,msg.indexOf("\"",s));}
    int ui = msg.indexOf("\"user_id\":\""); if(ui>=0){int s=ui+11;user=msg.substring(s,msg.indexOf("\"",s));}

    String userNameRaw = "";
    int ni = msg.indexOf("\"user_name\":\"");
    if (ni >= 0) { int s = ni + 13; userNameRaw = msg.substring(s, msg.indexOf("\"", s)); }

    if (action == "measure") {
        if (state == IDLE) {
            current_user = user;
            current_user_name = userNameRaw.length() ? userNameRaw : user;
            state = WAITING_CONFIRM;
            publishStatus();
            publishNotice(user, "menunggu konfirmasi operator");
            oledBig("REQUEST", current_user_name, "MULAI | BATAL");
            Serial.println("-> WAITING_CONFIRM utk " + user);
        } else {
            publishNotice(user, "ditolak: alat sedang dipakai");
            Serial.println("-> TOLAK " + user + " (sedang " + String(state==WAITING_CONFIRM?"nunggu konfirmasi":"mengukur") + ")");
        }
    }
    else if (action == "reject") {
        if (state != IDLE && (user == "" || user == current_user)) {
            publishNotice(current_user, "ditolak oleh admin");
            Serial.println("-> Admin reject " + current_user);
            state = IDLE; current_user = "";
            publishStatus();
            oledBig("KolesTrack", "Menunggu request...");
        }
    }
}

// ================================================================
// KONFIGURASI VIA SERIAL — ganti SSID/password WiFi, simpan ke NVS
// (Broker MQTT sudah konstan, tidak lagi bisa diubah dari sini)
// ================================================================
void loadConfig() {
    prefs.begin("kolestrack", false);
    savedSSID     = prefs.getString("ssid", DEFAULT_SSID);
    savedPass     = prefs.getString("pass", DEFAULT_PASS);
    devModeActive = prefs.getBool("dev_mode", false);
    prefs.end();
}

void setDevMode(bool active) {
    devModeActive = active;
    prefs.begin("kolestrack", false);
    prefs.putBool("dev_mode", devModeActive);
    prefs.end();
    Serial.println(devModeActive
        ? "[DEV MODE] AKTIF (tersimpan permanen -- sleep dilewati sampai dimatikan)."
        : "[DEV MODE] NONAKTIF (sleep normal kembali).");

    if (devModeActive) {
        oled("DEV MODE ON", "Sleep dilewati");
    } else {
        oled("DEV MODE OFF", "Sleep normal");
        delay(1000);
        if (state == IDLE) {
            oledBig("KolesTrack", "Menunggu request...");
        }
    }
}

void saveConfig() {
    prefs.begin("kolestrack", false);
    prefs.putString("ssid", savedSSID);
    prefs.putString("pass", savedPass);
    prefs.end();
}

String readSerialLine() {
    while (!Serial.available()) delay(50);
    String s = Serial.readStringUntil('\n');
    s.trim();
    return s;
}

void configViaSerial() {
    Serial.println("=== KONFIGURASI WIFI ===");
    Serial.println("Ketik SSID (kosongkan/Enter = tidak diubah):");
    String s = readSerialLine();
    if (s.length()) savedSSID = s;

    Serial.println("Ketik Password (kosongkan/Enter = tidak diubah):");
    String p = readSerialLine();
    if (p.length()) savedPass = p;

    saveConfig();
    Serial.println("Tersimpan -> SSID=" + savedSSID);
    resetActivityTimer();
}

// ================================================================
// WIFI CONNECT
// ================================================================
bool tryConnectWiFi() {
    WiFi.mode(WIFI_STA);
    WiFi.begin(savedSSID.c_str(), savedPass.c_str());
    oled("Menyambungkan WiFi..", savedSSID);
    unsigned long t = millis();
    while (WiFi.status() != WL_CONNECTED && millis() - t < WIFI_CONNECT_TIMEOUT_MS) {
        delay(300);
        Serial.print(".");
    }
    Serial.println();
    return WiFi.status() == WL_CONNECTED;
}

void connectWiFiWithOptions() {
    while (!tryConnectWiFi()) {
        Serial.println("[WIFI] Gagal connect. Ketik 'retry' atau 'config' dlm 30 detik:");
        oled("WiFi gagal", "Serial: 'retry'", "atau 'config'");

        unsigned long t = millis();
        String cmd = "";
        while (millis() - t < WIFI_PROMPT_TIMEOUT_MS) {
            if (Serial.available()) {
                cmd = Serial.readStringUntil('\n');
                cmd.trim();
                break;
            }
            delay(50);
        }

        if (cmd == "retry") {
            Serial.println("[WIFI] Coba lagi dengan kredensial sama...");
            continue;
        } else if (cmd == "config") {
            configViaSerial();
            continue;
        } else {
            Serial.println("[WIFI] Tidak ada input, deep sleep.");
            goToDeepSleep();
        }
    }
    Serial.print("WiFi OK: "); Serial.println(WiFi.localIP());
    WiFi.setSleep(true);
    oled("WiFi OK", WiFi.localIP().toString());
    delay(800);
}

// ================================================================
// MQTT CONNECT — broker konstan (HiveMQ Cloud, TLS)
// ================================================================
void connectMQTT() {
    mqtt.setServer(MQTT_BROKER_HOST, MQTT_PORT);
    mqtt.setCallback(mqttCallback);

    unsigned long lastInputTime = millis();

    while (!mqtt.connected()) {
        oled("WiFi OK", "MQTT connect...", "rc="+String(mqtt.state()), "Serial: retry");

        if (Serial.available()) {
            String cmd = Serial.readStringUntil('\n');
            cmd.trim();
            lastInputTime = millis();
        }

        if (millis() - lastInputTime >= MQTT_WAIT_TIMEOUT_MS) {
            Serial.println("[SLEEP] 15 menit MQTT gagal tanpa interaksi.");
            goToDeepSleep();
        }

        String cid = String(DEVICE_ID) + "_" + String(random(0xffff), HEX);
        if (mqtt.connect(cid.c_str(), MQTT_USERNAME, MQTT_PASSWORD)) {
            Serial.println("MQTT OK");
            mqtt.subscribe(TOPIC_CMD.c_str());
            publishStatus();
            oled("MQTT OK", "Terhubung kembali");
            delay(800);
            if (state == IDLE) {
                oledBig("KolesTrack", "Menunggu request...");
            }
        } else {
            Serial.print("MQTT gagal rc="); Serial.println(mqtt.state());
            delay(2000);
        }
    }
}

// ================================================================
// DEEP SLEEP
// ================================================================
void printWakeupReason() {
    esp_sleep_wakeup_cause_t reason = esp_sleep_get_wakeup_cause();
    switch (reason) {
        case ESP_SLEEP_WAKEUP_EXT1:
            Serial.println("[WAKE] Tombol ditekan manual.");
            break;
        case ESP_SLEEP_WAKEUP_UNDEFINED:
            Serial.println("[WAKE] Power-on / reset manual.");
            break;
        default:
            Serial.printf("[WAKE] Alasan lain (%d)\n", reason);
            break;
    }
}

void goToDeepSleep() {
    if (devModeActive) {
        Serial.println("[SLEEP] Dilewati (dev mode aktif) -- port USB tetap hidup.");
        return;
    }
    Serial.println("[SLEEP] Deep sleep, tekan tombol untuk membangunkan.");
    Serial.flush();
    oledBig("TIDUR", "Tekan tombol...");
    delay(800);

    rtc_gpio_pullup_en((gpio_num_t)PIN_BUTTON);
    rtc_gpio_pulldown_dis((gpio_num_t)PIN_BUTTON);
    esp_sleep_enable_ext1_wakeup_io(BIT64(PIN_BUTTON), ESP_EXT1_WAKEUP_ANY_LOW);

    esp_deep_sleep_start();
}

// ================================================================
// SETUP
// ================================================================
void setup() {
    Serial.begin(115200); delay(1500);
    Serial.println("=== KolesTrack Firmware Final v3 (HiveMQ Cloud) ===");
    printWakeupReason();

    pinMode(PIN_BUTTON, INPUT_PULLUP);
    loadConfig();

    Serial.println("Ketik 'config' (ubah SSID/pass WiFi) atau 'devmode on'/'devmode off' dlm 10 detik...");
    oled("Boot...", "Serial: 'config' /", "'devmode on/off'");
    unsigned long tBoot = millis();
    while (millis() - tBoot < 10000) {
        if (Serial.available()) {
            String cmd = Serial.readStringUntil('\n');
            cmd.trim();
            if (cmd == "config") configViaSerial();
            else if (cmd == "devmode on")  setDevMode(true);
            else if (cmd == "devmode off") setDevMode(false);
            break;
        }
        delay(50);
    }

    I2CL.begin(SDA_L, SCL_L, 400000);
    I2CL.setTimeOut(50);
    I2CR.begin(SDA_R, SCL_R, 400000);
    I2CR.setTimeOut(50);
    display.begin(SSD1306_SWITCHCAPVCC, OLED_ADDR);
    displayReady = true;

    if(!sensorL.begin(I2CL)){oled("ERR sensor KIRI");while(1)delay(500);}
    if(!sensorR.begin(I2CR)){oled("ERR sensor KANAN");while(1)delay(500);}
    sensorL.setup(0, SAMPLE_AVG, LED_MODE, SAMPLE_RATE, PULSE_WIDTH, ADC_RANGE);
    sensorR.setup(0, SAMPLE_AVG, LED_MODE, SAMPLE_RATE, PULSE_WIDTH, ADC_RANGE);
    setLED(false);

    tfl_model = tflite::GetModel(model_kolesterol);
    static tflite::AllOpsResolver resolver;
    static tflite::MicroInterpreter static_interp(tfl_model, resolver, tensor_arena, kTensorArenaSize);
    interpreter = &static_interp;
    if(interpreter->AllocateTensors()!=kTfLiteOk){oled("ERR TFLite alloc");while(1)delay(500);}
    tfl_input = interpreter->input(0); tfl_output = interpreter->output(0);
    Serial.print("Arena: "); Serial.println(interpreter->arena_used_bytes());

    espClient.setInsecure();
    espClient.setTimeout(15000);   // TLS handshake butuh waktu lebih dari koneksi polos

    connectWiFiWithOptions();
    connectMQTT();
    mqtt.setBufferSize(1600);

    state = IDLE;
    resetActivityTimer();
    oledBig("KolesTrack", "Menunggu request...");
}

// ================================================================
// PROSES PENGUKURAN LENGKAP
// ================================================================
void doMeasurement() {
    state = MEASURING;
    resetActivityTimer();
    publishStatus();
    String user = current_user;
    publishNotice(user, "sedang mengukur");

    setLED(true);

    for(int c=COUNTDOWN_SEC;c>=1;c--){
        oledBig(String(c), current_user_name, "Stabilkan jari...");
        unsigned long segStart = millis();
        while (millis() - segStart < 1000) {
            if (digitalRead(PIN_BUTTON) == LOW) {
                uint32_t ps = millis();
                bool cancelled = false;
                while (digitalRead(PIN_BUTTON) == LOW) {
                    if (millis() - ps > LONG_PRESS_MS) {
                        setLED(false);
                        cancelMeasurement(user, "dibatalkan operator");
                        cancelled = true;
                        while (digitalRead(PIN_BUTTON) == LOW) delay(10);
                        break;
                    }
                    delay(10);
                }
                if (cancelled) return;
            }
            delay(10);
        }
    }

    oledBig("MENGUKUR", current_user_name, "Jangan gerak...");
    int vN = acquire();
    setLED(false);

    if(vN < N_ACQ){
        Serial.print("Data kurang: "); Serial.println(vN);
        publishNotice(user, "gagal: data sensor kurang");
        state=IDLE; current_user="";
        resetActivityTimer();
        publishStatus();
        oledBig("KolesTrack", "Menunggu request...");
        return;
    }

    if (!checkFingerPresent()) {
        Serial.println("Jari tidak terdeteksi pada sensor.");
        publishNotice(user, "gagal: jari tidak terdeteksi");
        state = IDLE; current_user = "";
        resetActivityTimer();
        publishStatus();
        oledBig("GAGAL", "Jari tidak", "terdeteksi");
        delay(1500);
        oledBig("KolesTrack", "Menunggu request...");
        return;
    }

    publishRawData(user);

    oledBig("PROSES", "Inferensi model...");
    float probs[3]; int cls = runInference(probs);

    Serial.printf("Hasil %s: N=%.3f C=%.3f T=%.3f\n", LABELS[cls], probs[0], probs[1], probs[2]);
    publishResult(user, cls, probs);
    publishNotice(user, "selesai");

    oledBig(LABELS[cls], "utk " + current_user_name, "Terkirim!");
    delay(2000);

    state = IDLE; current_user = "";
    resetActivityTimer();
    publishStatus();
    oledBig("KolesTrack", "Menunggu request...");
}

void cancelMeasurement(const String& user, const String& reason) {
    publishNotice(user, reason);
    Serial.println("Batal: "+reason);
    state = IDLE; current_user = "";
    resetActivityTimer();
    publishStatus();
    oledBig("BATAL", reason);
    delay(1500);
    oledBig("KolesTrack", "Menunggu request...");
}

// ================================================================
// LOOP
// ================================================================
void loop() {
    if(!mqtt.connected()) connectMQTT();
    mqtt.loop();

    if(state == WAITING_CONFIRM && digitalRead(PIN_BUTTON)==LOW){
        resetActivityTimer();
        uint32_t ps = millis();
        while(digitalRead(PIN_BUTTON)==LOW){
            mqtt.loop();
            if(millis()-ps > LONG_PRESS_MS){
                cancelMeasurement(current_user, "dibatalkan operator");
                while(digitalRead(PIN_BUTTON)==LOW)delay(10);
                return;
            }
            delay(10);
        }
        doMeasurement();
        return;
    }

    if (state == IDLE && Serial.available()) {
        String cmd = Serial.readStringUntil('\n');
        cmd.trim();
        if (cmd == "config") {
            configViaSerial();
            Serial.println("Config diubah. Reboot device (tekan tombol reset) utk menerapkan.");
        } else if (cmd == "devmode on") {
            setDevMode(true);
        } else if (cmd == "devmode off") {
            setDevMode(false);
        }
    }

    if (state == IDLE && (millis() - lastActivityTime >= IDLE_TIMEOUT_MS)) {
        Serial.println("[SLEEP] 15 menit idle tanpa aktivitas.");
        goToDeepSleep();
    }

    delay(20);
}