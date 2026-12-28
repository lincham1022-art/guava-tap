#include <Arduino.h>
#include <ESP_I2S.h>
#include "esp_camera.h"
#include "esp_heap_caps.h"

// XIAO ESP32S3 Sense: same pins and touch polarity as the two working sketches.
#define TOUCH_PIN D2
#define TOUCH_ACTIVE LOW
#define MIC_CLK 42
#define MIC_DATA 41
#define SAMPLE_RATE 16000
#define MAX_SECONDS 20
#define MAX_AUDIO_BYTES (SAMPLE_RATE * MAX_SECONDS * sizeof(int16_t))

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
enum Phase { WAIT_START, WAIT_PHOTO, WAIT_STOP };
Phase phase = WAIT_START;
uint8_t *audio = nullptr;
camera_fb_t *photo = nullptr;
volatile size_t recordedBytes = 0;
volatile bool stopRequested = false;
volatile bool taskRunning = false;
bool lastTouch = false;
unsigned long lastTrigger = 0;

void sendUint32(uint32_t value) {
  uint8_t b[4] = {
    (uint8_t)value, (uint8_t)(value >> 8),
    (uint8_t)(value >> 16), (uint8_t)(value >> 24)
  };
  Serial.write(b, 4);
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
  config.frame_size = FRAMESIZE_QXGA;  // 2048 × 1536
  config.jpeg_quality = 10;           // 原本是 12
  config.fb_count = 1;
  config.fb_location = CAMERA_FB_IN_PSRAM;
  config.grab_mode = CAMERA_GRAB_WHEN_EMPTY;
  return esp_camera_init(&config) == ESP_OK;
}

// Dedicated task keeps draining PDM audio while the main loop captures a JPEG.
void audioTask(void *) {
  uint8_t chunk[512];
  while (!stopRequested && recordedBytes < MAX_AUDIO_BYTES) {
    size_t remaining = MAX_AUDIO_BYTES - recordedBytes;
    size_t wanted = min(sizeof(chunk), remaining);
    size_t got = I2S.readBytes((char *)chunk, wanted);
    if (got > 0) {
      memcpy(audio + recordedBytes, chunk, got);
      recordedBytes += got;
    }
  }
  taskRunning = false;
  vTaskDelete(nullptr);
}

void clearSample() {
  if (photo) {
    esp_camera_fb_return(photo);
    photo = nullptr;
  }
  recordedBytes = 0;
  stopRequested = false;
  phase = WAIT_START;
  // A held finger must be released before the next sample can start.
  lastTouch = digitalRead(TOUCH_PIN) == TOUCH_ACTIVE;
  Serial.println("READY - touch to start recording");
}

void transmitSample() {
  // Transfer only after recording stops. The host must already be listening.
  while (Serial.available()) Serial.read();
  Serial.println("SAMPLE");
  bool ready = false;
  unsigned long started = millis();
  while (millis() - started < 10000) {
    if (Serial.available() && Serial.read() == 'R') {
      ready = true;
      break;
    }
    delay(1);
  }
  if (!ready) {
    Serial.println("HOST TIMEOUT - sample discarded");
    return;
  }
  Serial.write((const uint8_t *)"MEA0", 4);
  sendUint32((uint32_t)photo->len);
  sendUint32((uint32_t)recordedBytes);
  Serial.write(photo->buf, photo->len);
  Serial.write(audio, recordedBytes);
  Serial.flush();
}

void finishSample(bool automatic = false) {
  stopRequested = true;
  unsigned long started = millis();
  while (taskRunning && millis() - started < 2000) delay(1);
  if (taskRunning) {
    Serial.println("MIC STOP FAILED - reset board");
    while (true) delay(1000);  // Do not free a buffer still used by the task.
  }
  if (automatic) Serial.println("MAX DURATION REACHED");
  if (photo && recordedBytes >= 2) {
    transmitSample();
  } else {
    Serial.println("NO PHOTO OR AUDIO - sample discarded");
  }
  clearSample();
}

void setup() {
  Serial.begin(921600);
  pinMode(TOUCH_PIN, INPUT);
  delay(300);
  if (!psramFound()) {
    Serial.println("PSRAM NOT FOUND - select OPI PSRAM");
    while (true) delay(1000);
  }
  audio = (uint8_t *)heap_caps_malloc(MAX_AUDIO_BYTES, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
  if (!audio) {
    Serial.println("AUDIO BUFFER ALLOCATION FAILED");
    while (true) delay(1000);
  }
  I2S.setPinsPdmRx(MIC_CLK, MIC_DATA);
  if (!I2S.begin(I2S_MODE_PDM_RX, SAMPLE_RATE,
                 I2S_DATA_BIT_WIDTH_16BIT, I2S_SLOT_MODE_MONO)) {
    Serial.println("MIC INIT FAILED");
    while (true) delay(1000);
  }
  if (!initCamera()) {
    Serial.println("CAMERA INIT FAILED");
    while (true) delay(1000);
  }
  sensor_t *s = esp_camera_sensor_get();
  if (s) {
    s->set_special_effect(s, 0); // 關閉特殊色彩效果
    s->set_whitebal(s, 1);       // 自動白平衡
    s->set_awb_gain(s, 1);
    s->set_wb_mode(s, 0);        // Auto
  }
  lastTouch = digitalRead(TOUCH_PIN) == TOUCH_ACTIVE;
  Serial.println("READY - touch to start recording");
}

void loop() {
  if (phase != WAIT_START && !taskRunning) {
    finishSample(true);
    return;
  }
  bool touched = digitalRead(TOUCH_PIN) == TOUCH_ACTIVE;
  if (touched && !lastTouch && millis() - lastTrigger > 450) {
    lastTrigger = millis();
    if (phase == WAIT_START) {
      recordedBytes = 0;
      stopRequested = false;
      uint8_t discard[512];
      for (int i = 0; i < 4; ++i) I2S.readBytes((char *)discard, sizeof(discard));
      taskRunning = true;
      if (xTaskCreatePinnedToCore(audioTask, "audio", 4096, nullptr, 3,
                                  nullptr, 0) != pdPASS) {
        taskRunning = false;
        Serial.println("MIC TASK FAILED");
      } else {
        phase = WAIT_PHOTO;
        Serial.println("RECORDING - touch to take photo");
      }
    } else if (phase == WAIT_PHOTO) {
      photo = esp_camera_fb_get();
      if (!photo || photo->format != PIXFORMAT_JPEG || photo->len == 0) {
        if (photo) esp_camera_fb_return(photo);
        photo = nullptr;
        Serial.println("PHOTO FAILED - touch to retry");
      } else {
        phase = WAIT_STOP;
        Serial.println("PHOTO OK - touch to stop recording");
      }
    } else {
      finishSample();
    }
  }
  lastTouch = digitalRead(TOUCH_PIN) == TOUCH_ACTIVE;
  delay(10);
}
