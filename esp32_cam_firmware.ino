/*
 * Late Entry Detection System - ESP32-CAM Firmware
 * 
 * Features:
 *   - MJPEG camera stream on port 81
 *   - PIR motion sensor on GPIO 13
 *   - LED indicator on GPIO 12
 *   - HTTP endpoints for PIR status and LED control
 * 
 * Wiring:
 *   PIR Sensor:
 *     VCC  -> 3.3V (or 5V depending on sensor)
 *     GND  -> GND
 *     OUT  -> GPIO 13
 * 
 *   LED:
 *     Anode (+)   -> GPIO 12 (through 220 ohm resistor)
 *     Cathode (-) -> GND
 * 
 * HTTP Endpoints (port 80):
 *   GET /pir_status   -> Returns JSON: {"pir_triggered": true/false, "timestamp": millis}
 *   GET /led/on       -> Turns LED ON,  returns {"led": "on"}
 *   GET /led/off      -> Turns LED OFF, returns {"led": "off"}
 *   GET /led/status   -> Returns JSON: {"led": "on"/"off"}
 *   GET /              -> Status page
 * 
 * Camera Stream (port 81):
 *   GET /stream       -> MJPEG live stream
 */

#include "esp_camera.h"
#include <WiFi.h>
#include "esp_http_server.h"

// ─── WiFi Credentials ───────────────────────────────────────────
const char* ssid     = "YOUR_WIFI_SSID";
const char* password = "YOUR_WIFI_PASSWORD";

// ─── Pin Definitions ────────────────────────────────────────────
#define PIR_PIN     13    // PIR sensor output pin
#define LED_PIN     12    // LED indicator pin

// ─── Camera Pin Definitions (AI-Thinker ESP32-CAM) ──────────────
#define PWDN_GPIO_NUM     32
#define RESET_GPIO_NUM    -1
#define XCLK_GPIO_NUM      0
#define SIOD_GPIO_NUM     26
#define SIOC_GPIO_NUM     27
#define Y9_GPIO_NUM       35
#define Y8_GPIO_NUM       34
#define Y7_GPIO_NUM       39
#define Y6_GPIO_NUM       36
#define Y5_GPIO_NUM       21
#define Y4_GPIO_NUM       19
#define Y3_GPIO_NUM       18
#define Y2_GPIO_NUM        5
#define VSYNC_GPIO_NUM    25
#define HREF_GPIO_NUM     23
#define PCLK_GPIO_NUM     22

// ─── Global State ───────────────────────────────────────────────
volatile bool pirTriggered = false;
unsigned long lastPirTriggerTime = 0;
bool ledState = false;
unsigned long pirCooldown = 5000;  // 5 second cooldown between PIR triggers

httpd_handle_t camera_httpd = NULL;
httpd_handle_t stream_httpd = NULL;

// ─── Camera Initialization ─────────────────────────────────────
void initCamera() {
  camera_config_t config;
  config.ledc_channel = LEDC_CHANNEL_0;
  config.ledc_timer   = LEDC_TIMER_0;
  config.pin_d0       = Y2_GPIO_NUM;
  config.pin_d1       = Y3_GPIO_NUM;
  config.pin_d2       = Y4_GPIO_NUM;
  config.pin_d3       = Y5_GPIO_NUM;
  config.pin_d4       = Y6_GPIO_NUM;
  config.pin_d5       = Y7_GPIO_NUM;
  config.pin_d6       = Y8_GPIO_NUM;
  config.pin_d7       = Y9_GPIO_NUM;
  config.pin_xclk     = XCLK_GPIO_NUM;
  config.pin_pclk     = PCLK_GPIO_NUM;
  config.pin_vsync    = VSYNC_GPIO_NUM;
  config.pin_href     = HREF_GPIO_NUM;
  config.pin_sscb_sda = SIOD_GPIO_NUM;
  config.pin_sscb_scl = SIOC_GPIO_NUM;
  config.pin_pwdn     = PWDN_GPIO_NUM;
  config.pin_reset    = RESET_GPIO_NUM;
  config.xclk_freq_hz = 20000000;
  config.pixel_format = PIXFORMAT_JPEG;

  // Use PSRAM if available for higher resolution
  if (psramFound()) {
    config.frame_size   = FRAMESIZE_VGA;   // 640x480
    config.jpeg_quality = 10;
    config.fb_count     = 2;
  } else {
    config.frame_size   = FRAMESIZE_CIF;   // 352x288
    config.jpeg_quality = 12;
    config.fb_count     = 1;
  }

  esp_err_t err = esp_camera_init(&config);
  if (err != ESP_OK) {
    Serial.printf("Camera init failed with error 0x%x\n", err);
    ESP.restart();
  }
  Serial.println("[OK] Camera initialized");
}

// ─── PIR Interrupt Handler ──────────────────────────────────────
void IRAM_ATTR pirISR() {
  unsigned long now = millis();
  if (now - lastPirTriggerTime > pirCooldown) {
    pirTriggered = true;
    lastPirTriggerTime = now;
  }
}

// ─── HTTP Handlers ──────────────────────────────────────────────

// GET /pir_status
static esp_err_t pir_status_handler(httpd_req_t *req) {
  char json[128];
  snprintf(json, sizeof(json),
    "{\"pir_triggered\": %s, \"timestamp\": %lu}",
    pirTriggered ? "true" : "false",
    lastPirTriggerTime
  );

  // Auto-clear the trigger after reading
  if (pirTriggered) {
    pirTriggered = false;
  }

  httpd_resp_set_type(req, "application/json");
  httpd_resp_set_hdr(req, "Access-Control-Allow-Origin", "*");
  return httpd_resp_send(req, json, strlen(json));
}

// GET /led/on
static esp_err_t led_on_handler(httpd_req_t *req) {
  digitalWrite(LED_PIN, HIGH);
  ledState = true;
  Serial.println("[LED] ON");

  const char* json = "{\"led\": \"on\"}";
  httpd_resp_set_type(req, "application/json");
  httpd_resp_set_hdr(req, "Access-Control-Allow-Origin", "*");
  return httpd_resp_send(req, json, strlen(json));
}

// GET /led/off
static esp_err_t led_off_handler(httpd_req_t *req) {
  digitalWrite(LED_PIN, LOW);
  ledState = false;
  Serial.println("[LED] OFF");

  const char* json = "{\"led\": \"off\"}";
  httpd_resp_set_type(req, "application/json");
  httpd_resp_set_hdr(req, "Access-Control-Allow-Origin", "*");
  return httpd_resp_send(req, json, strlen(json));
}

// GET /led/status
static esp_err_t led_status_handler(httpd_req_t *req) {
  char json[64];
  snprintf(json, sizeof(json), "{\"led\": \"%s\"}", ledState ? "on" : "off");
  httpd_resp_set_type(req, "application/json");
  httpd_resp_set_hdr(req, "Access-Control-Allow-Origin", "*");
  return httpd_resp_send(req, json, strlen(json));
}

// GET / (Status page)
static esp_err_t index_handler(httpd_req_t *req) {
  char html[1024];
  snprintf(html, sizeof(html),
    "<html><head><title>ESP32-CAM Late Entry System</title>"
    "<style>body{font-family:Arial;background:#1a1a2e;color:#eee;padding:20px;}"
    "h1{color:#e94560;}a{color:#0f3460;background:#e94560;padding:8px 16px;"
    "text-decoration:none;border-radius:4px;margin:4px;display:inline-block;}</style></head>"
    "<body><h1>Late Entry Detection - ESP32-CAM</h1>"
    "<p>PIR Status: %s</p>"
    "<p>LED Status: %s</p>"
    "<p>Stream: <a href='http://%s:81/stream'>Open Stream</a></p>"
    "<p><a href='/pir_status'>PIR JSON</a> "
    "<a href='/led/on'>LED ON</a> "
    "<a href='/led/off'>LED OFF</a> "
    "<a href='/led/status'>LED Status</a></p>"
    "</body></html>",
    pirTriggered ? "TRIGGERED" : "Idle",
    ledState ? "ON" : "OFF",
    WiFi.localIP().toString().c_str()
  );
  httpd_resp_set_type(req, "text/html");
  return httpd_resp_send(req, html, strlen(html));
}

// MJPEG Stream handler
#define PART_BOUNDARY "123456789000000000000987654321"
static const char* _STREAM_CONTENT_TYPE = "multipart/x-mixed-replace;boundary=" PART_BOUNDARY;
static const char* _STREAM_BOUNDARY = "\r\n--" PART_BOUNDARY "\r\n";
static const char* _STREAM_PART = "Content-Type: image/jpeg\r\nContent-Length: %u\r\n\r\n";

static esp_err_t stream_handler(httpd_req_t *req) {
  camera_fb_t *fb = NULL;
  esp_err_t res = ESP_OK;
  char part_buf[64];

  res = httpd_resp_set_type(req, _STREAM_CONTENT_TYPE);
  if (res != ESP_OK) return res;

  httpd_resp_set_hdr(req, "Access-Control-Allow-Origin", "*");

  while (true) {
    fb = esp_camera_fb_get();
    if (!fb) {
      Serial.println("Camera capture failed");
      res = ESP_FAIL;
      break;
    }

    size_t hlen = snprintf(part_buf, 64, _STREAM_PART, fb->len);
    res = httpd_resp_send_chunk(req, _STREAM_BOUNDARY, strlen(_STREAM_BOUNDARY));
    if (res == ESP_OK) res = httpd_resp_send_chunk(req, part_buf, hlen);
    if (res == ESP_OK) res = httpd_resp_send_chunk(req, (const char *)fb->buf, fb->len);

    esp_camera_fb_return(fb);

    if (res != ESP_OK) break;
  }
  return res;
}

// ─── Start HTTP Servers ─────────────────────────────────────────
void startHTTPServer() {
  // Main server on port 80 (PIR, LED, status)
  httpd_config_t config = HTTPD_DEFAULT_CONFIG();
  config.server_port = 80;

  if (httpd_start(&camera_httpd, &config) == ESP_OK) {
    httpd_uri_t index_uri = { .uri = "/",            .method = HTTP_GET, .handler = index_handler };
    httpd_uri_t pir_uri   = { .uri = "/pir_status",  .method = HTTP_GET, .handler = pir_status_handler };
    httpd_uri_t lon_uri   = { .uri = "/led/on",      .method = HTTP_GET, .handler = led_on_handler };
    httpd_uri_t loff_uri  = { .uri = "/led/off",     .method = HTTP_GET, .handler = led_off_handler };
    httpd_uri_t lstat_uri = { .uri = "/led/status",   .method = HTTP_GET, .handler = led_status_handler };

    httpd_register_uri_handler(camera_httpd, &index_uri);
    httpd_register_uri_handler(camera_httpd, &pir_uri);
    httpd_register_uri_handler(camera_httpd, &lon_uri);
    httpd_register_uri_handler(camera_httpd, &loff_uri);
    httpd_register_uri_handler(camera_httpd, &lstat_uri);

    Serial.println("[OK] HTTP server started on port 80");
  }

  // Stream server on port 81
  httpd_config_t stream_config = HTTPD_DEFAULT_CONFIG();
  stream_config.server_port = 81;
  stream_config.ctrl_port = 32769;

  if (httpd_start(&stream_httpd, &stream_config) == ESP_OK) {
    httpd_uri_t stream_uri = { .uri = "/stream", .method = HTTP_GET, .handler = stream_handler };
    httpd_register_uri_handler(stream_httpd, &stream_uri);
    Serial.println("[OK] Stream server started on port 81");
  }
}

// ─── Setup ──────────────────────────────────────────────────────
void setup() {
  Serial.begin(115200);
  Serial.println("\n\n=== Late Entry Detection - ESP32-CAM ===");

  // Initialize PIR pin
  pinMode(PIR_PIN, INPUT);
  attachInterrupt(digitalPinToInterrupt(PIR_PIN), pirISR, RISING);
  Serial.println("[OK] PIR sensor initialized on GPIO 13");

  // Initialize LED pin
  pinMode(LED_PIN, OUTPUT);
  digitalWrite(LED_PIN, HIGH);  // Start with LED ON (system ready)
  ledState = true;
  Serial.println("[OK] LED initialized on GPIO 12 (ON = ready)");

  // Initialize Camera
  initCamera();

  // Connect to WiFi
  WiFi.begin(ssid, password);
  Serial.print("Connecting to WiFi");
  int attempts = 0;
  while (WiFi.status() != WL_CONNECTED && attempts < 30) {
    delay(500);
    Serial.print(".");
    attempts++;
  }

  if (WiFi.status() == WL_CONNECTED) {
    Serial.println("\n[OK] WiFi connected!");
    Serial.printf("     IP Address: %s\n", WiFi.localIP().toString().c_str());
    Serial.printf("     Stream URL: http://%s:81/stream\n", WiFi.localIP().toString().c_str());
    Serial.printf("     PIR Status: http://%s/pir_status\n", WiFi.localIP().toString().c_str());
    Serial.printf("     LED Control: http://%s/led/on  or  /led/off\n", WiFi.localIP().toString().c_str());
  } else {
    Serial.println("\n[ERROR] WiFi connection failed! Restarting...");
    ESP.restart();
  }

  // Start HTTP servers
  startHTTPServer();

  Serial.println("\n=== System Ready ===\n");
}

// ─── Loop ───────────────────────────────────────────────────────
void loop() {
  // PIR trigger logging (the actual detection is handled via HTTP polling from Python)
  if (pirTriggered) {
    Serial.println("[PIR] Motion detected!");
    // The pirTriggered flag will be cleared when Python polls /pir_status
  }

  delay(100);
}
