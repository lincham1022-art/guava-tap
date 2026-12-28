// fruit_stream_touch.ino - XIAO ESP32S3 Sense，聲音串流 + 觸控 (2026-12-08)
// 由 fruit_stream.ino 改來：音訊部分完全一樣，只多了觸控模組 (HW-494，D2，摸到 = LOW)。
// 每摸一下送一個 "TOUCH" 文字封包給電腦，由 fruit_main.py 決定「開始這顆 / 結束這顆」。
//
// 板子只做一件事：麥克風連續錄音，透過 USB 一直傳給電腦。
// 什麼時候算「一次敲擊」、品質合不合格，全部由電腦端 capture_auto.py 判斷，
// 所以調門檻不用重燒韌體。
//
// 電腦 -> 板子 (單一字元指令)
//   'S' 開始串流    'X' 停止串流    'P' 拍一張照片
//   'G' 合格燈號 (亮 0.4 s)          'B' 不合格燈號 (閃 3 下)
// 板子 -> 電腦 (每個封包 = 4 byte 標頭 + uint32 長度 + 內容，little endian)
//   "AUD0"  內容 = uint32 第一個樣本的序號 + PCM16 音訊
//   "JPG0"  內容 = JPEG (長度 0 代表拍照失敗)
//   "TXT0"  內容 = 狀態文字 ("TOUCH" = 觸控被摸一下)
//
// Arduino IDE：XIAO_ESP32S3、PSRAM = OPI PSRAM、USB CDC On Boot = Enabled

#include <Arduino.h>
#include <ESP_I2S.h>
#include "esp_camera.h"
#include "esp_heap_caps.h"

#define MIC_CLK 42
#define MIC_DATA 41
#define SAMPLE_RATE 16000
#define LED_PIN 21            // XIAO ESP32S3 板上橘色 LED，LOW = 亮
#define TOUCH_PIN D2          // HW-494 數位輸出 (輸出不可超過 3.3V)
#define TOUCH_ACTIVE LOW      // 和舊的 fruit_capture.ino 一樣：摸到 = LOW
#define TOUCH_DEBOUNCE_MS 450 // 兩次觸控最短間隔
#define RING_SECONDS 8        // 傳照片時音訊先暫存在這裡，不會掉資料
#define RING_BYTES (SAMPLE_RATE * RING_SECONDS * 2)
#define SEND_CHUNK 1024       // 每個音訊封包 512 個樣本 (32 ms)

#define CAM_XCLK 10
#define CAM_SIOD 40
#define CAM_SIOC 39
#define CAM_D0 15
#define CAM_D1 17
#define CAM_D2 18
#define CAM_D3 16
#define CAM_D4 14
#define CAM_D5 12
#define CAM_D6 11
#define CAM_D7 48
#define CAM_VSYNC 38
#define CAM_HREF 47
#define CAM_PCLK 13

I2SClass I2S;
uint8_t *ring = nullptr;
volatile uint32_t writeTotal = 0;   // 音訊任務寫入的總 byte 數
uint32_t readTotal = 0;             // 已送出的總 byte 數
bool streaming = false;
bool cameraOk = false;
bool lastTouch = false;
unsigned long lastTouchMs = 0;

int ledBlinksLeft = 0;              // 燈號狀態 (不阻塞)
unsigned long ledNext = 0;
bool ledOn = false;
unsigned long ledOnMs = 0, ledOffMs = 0;

void sendFrame(const char *magic, const uint8_t *a, uint32_t na,
               const uint8_t *b = nullptr, uint32_t nb = 0) {
  uint32_t len = na + nb;
  uint8_t hdr[8];
  memcpy(hdr, magic, 4);
  hdr[4] = len; hdr[5] = len >> 8; hdr[6] = len >> 16; hdr[7] = len >> 24;
  Serial.write(hdr, 8);
  if (na) Serial.write(a, na);
  if (nb) Serial.write(b, nb);
}

void sendText(const char *msg) {
  sendFrame("TXT0", (const uint8_t *)msg, strlen(msg));
}

// 音訊任務：一直把麥克風資料寫進環狀緩衝區
void audioTask(void *) {
  uint8_t chunk[512];
  while (true) {
    size_t got = I2S.readBytes((char *)chunk, sizeof(chunk));
    for (size_t i = 0; i < got; ++i) {
      ring[(writeTotal + i) % RING_BYTES] = chunk[i];
    }
    writeTotal += got;
  }
}

bool initCamera() {
  camera_config_t config = {};
  config.ledc_channel = LEDC_CHANNEL_0;
  config.ledc_timer = LEDC_TIMER_0;
  config.pin_d0 = CAM_D0;
  config.pin_d1 = CAM_D1;
  config.pin_d2 = CAM_D2;
  config.pin_d3 = CAM_D3;
  config.pin_d4 = CAM_D4;
  config.pin_d5 = CAM_D5;
  config.pin_d6 = CAM_D6;
  config.pin_d7 = CAM_D7;
  config.pin_xclk = CAM_XCLK;
  config.pin_pclk = CAM_PCLK;
  config.pin_vsync = CAM_VSYNC;
  config.pin_href = CAM_HREF;
  config.pin_sccb_sda = CAM_SIOD;
  config.pin_sccb_scl = CAM_SIOC;
  config.pin_pwdn = -1;
  config.pin_reset = -1;
  config.xclk_freq_hz = 20000000;
  config.pixel_format = PIXFORMAT_JPEG;
  config.frame_size = FRAMESIZE_QXGA;
  config.jpeg_quality = 10;
  config.fb_count = 1;
  config.fb_location = CAMERA_FB_IN_PSRAM;
  config.grab_mode = CAMERA_GRAB_WHEN_EMPTY;
  return esp_camera_init(&config) == ESP_OK;
}

void takePhoto() {
  if (!cameraOk) {
    sendFrame("JPG0", nullptr, 0);
    return;
  }
  camera_fb_t *fb = esp_camera_fb_get();
  if (fb) {                         // 丟掉可能是舊的一張，拍新的
    esp_camera_fb_return(fb);
    fb = esp_camera_fb_get();
  }
  if (!fb || fb->format != PIXFORMAT_JPEG || fb->len == 0) {
    if (fb) esp_camera_fb_return(fb);
    sendFrame("JPG0", nullptr, 0);
    return;
  }
  sendFrame("JPG0", fb->buf, fb->len);
  esp_camera_fb_return(fb);
}

void startLed(int blinks, unsigned long onMs, unsigned long offMs) {
  ledBlinksLeft = blinks;
  ledOnMs = onMs;
  ledOffMs = offMs;
  ledOn = false;
  ledNext = millis();
}

void updateLed() {
  if (ledBlinksLeft <= 0 && !ledOn) return;
  if ((long)(millis() - ledNext) < 0) return;
  if (!ledOn) {
    digitalWrite(LED_PIN, LOW);
    ledOn = true;
    ledNext = millis() + ledOnMs;
  } else {
    digitalWrite(LED_PIN, HIGH);
    ledOn = false;
    ledBlinksLeft--;
    ledNext = millis() + ledOffMs;
  }
}

void handleCommands() {
  while (Serial.available()) {
    char c = Serial.read();
    if (c == 'S') {
      readTotal = writeTotal;       // 從現在開始送，不送舊資料
      streaming = true;
      sendText("STREAMING");
    } else if (c == 'X') {
      streaming = false;
      sendText("STOPPED");
    } else if (c == 'P') {
      takePhoto();
    } else if (c == 'G') {
      startLed(1, 400, 0);
    } else if (c == 'B') {
      startLed(3, 120, 120);
    }
  }
}

// 摸下去的那一刻送一次 "TOUCH" (放開不送；按住不會連發)
void checkTouch() {
  bool touched = digitalRead(TOUCH_PIN) == TOUCH_ACTIVE;
  if (touched && !lastTouch && millis() - lastTouchMs > TOUCH_DEBOUNCE_MS) {
    lastTouchMs = millis();
    sendText("TOUCH");
    startLed(2, 60, 60);            // 摸到時快閃 2 下
  }
  lastTouch = touched;
}

void sendAudio() {
  uint32_t w = writeTotal;
  if (w - readTotal > RING_BYTES - 4096) {
    // 電腦太久沒讀，資料被蓋掉了：跳到最新的位置，電腦會從序號發現中斷
    readTotal = w - SEND_CHUNK;
    readTotal &= ~1u;
    sendText("OVERFLOW");
  }
  while (w - readTotal >= SEND_CHUNK) {
    uint8_t buf[4 + SEND_CHUNK];
    uint32_t seq = readTotal / 2;   // 樣本序號
    buf[0] = seq; buf[1] = seq >> 8; buf[2] = seq >> 16; buf[3] = seq >> 24;
    for (int i = 0; i < SEND_CHUNK; ++i) {
      buf[4 + i] = ring[(readTotal + i) % RING_BYTES];
    }
    sendFrame("AUD0", buf, sizeof(buf));
    readTotal += SEND_CHUNK;
    handleCommands();
    checkTouch();
  }
}

void setup() {
  Serial.setTxBufferSize(16384);
  Serial.begin(921600);
  pinMode(TOUCH_PIN, INPUT);
  pinMode(LED_PIN, OUTPUT);
  digitalWrite(LED_PIN, HIGH);
  delay(300);
  if (!psramFound()) {
    while (true) { sendText("PSRAM NOT FOUND - select OPI PSRAM"); delay(2000); }
  }
  ring = (uint8_t *)heap_caps_malloc(RING_BYTES, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
  if (!ring) {
    while (true) { sendText("AUDIO BUFFER ALLOCATION FAILED"); delay(2000); }
  }
  I2S.setPinsPdmRx(MIC_CLK, MIC_DATA);
  if (!I2S.begin(I2S_MODE_PDM_RX, SAMPLE_RATE,
                 I2S_DATA_BIT_WIDTH_16BIT, I2S_SLOT_MODE_MONO)) {
    while (true) { sendText("MIC INIT FAILED"); delay(2000); }
  }
  cameraOk = initCamera();
  if (cameraOk) {
    sensor_t *s = esp_camera_sensor_get();
    if (s) {
      s->set_special_effect(s, 0);
      s->set_whitebal(s, 1);
      s->set_awb_gain(s, 1);
      s->set_wb_mode(s, 0);
    }
  }
  lastTouch = digitalRead(TOUCH_PIN) == TOUCH_ACTIVE;
  xTaskCreatePinnedToCore(audioTask, "audio", 4096, nullptr, 3, nullptr, 0);
  sendText(cameraOk ? "READY" : "READY (CAMERA INIT FAILED - photo disabled)");
}

void loop() {
  handleCommands();
  checkTouch();
  if (streaming) sendAudio();
  updateLed();
  delay(1);
}
