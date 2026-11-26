
#include <Wire.h>

const uint8_t UPPER_ADDR = 0x68;
const uint8_t LOWER_ADDR = 0x69;

const unsigned long SAMPLE_INTERVAL_MS = 20; // 50 Hz

// Read a signed 16-bit value from two consecutive registers
int16_t read16(uint8_t address, uint8_t reg) {
  Wire.beginTransmission(address);
  Wire.write(reg);
  if (Wire.endTransmission(false) != 0) return 0;

  Wire.requestFrom(address, (uint8_t)2);
  if (Wire.available() < 2) return 0;

  uint8_t highByte = Wire.read();
  uint8_t lowByte = Wire.read();

  return (int16_t)((highByte << 8) | lowByte);
}

bool initMPU(uint8_t address) {
  Wire.beginTransmission(address);
  Wire.write(0x6B); // Power management register
  Wire.write(0x00); // Wake up MPU-6050
  if (Wire.endTransmission() != 0) return false;

  delay(100);

  // Accelerometer range: +/- 2 g
  Wire.beginTransmission(address);
  Wire.write(0x1C);
  Wire.write(0x00);
  if (Wire.endTransmission() != 0) return false;

  // Gyroscope range: +/- 250 degrees/second
  Wire.beginTransmission(address);
  Wire.write(0x1B);
  Wire.write(0x00);
  return Wire.endTransmission() == 0;
}

void printSensor(uint8_t address) {
  // Accelerometer registers start at 0x3B
  float ax = read16(address, 0x3B) / 16384.0;
  float ay = read16(address, 0x3D) / 16384.0;
  float az = read16(address, 0x3F) / 16384.0;

  // Gyroscope registers start at 0x43
  float gx = read16(address, 0x43) / 131.0;
  float gy = read16(address, 0x45) / 131.0;
  float gz = read16(address, 0x47) / 131.0;

  Serial.print(ax, 4); Serial.print(",");
  Serial.print(ay, 4); Serial.print(",");
  Serial.print(az, 4); Serial.print(",");
  Serial.print(gx, 4); Serial.print(",");
  Serial.print(gy, 4); Serial.print(",");
  Serial.print(gz, 4);
}

void setup() {
  Serial.begin(115200);
  Wire.begin();
  Wire.setClock(400000);

  delay(500);

  bool upperOK = initMPU(UPPER_ADDR);
  bool lowerOK = initMPU(LOWER_ADDR);

  if (!upperOK || !lowerOK) {
    // Repeat the message: a single print at boot is lost if nothing is
    // listening on USB yet, and the board would look silent.
    while (true) {
      Serial.print("ERROR: MPU not responding -");
      if (!upperOK) Serial.print(" upper (0x68)");
      if (!lowerOK) Serial.print(" lower (0x69)");
      Serial.println(". Check wiring, then press reset.");
      delay(1000);
    }
  }

  Serial.println(
    "timestamp_ms,ax_upper,ay_upper,az_upper,"
    "gx_upper,gy_upper,gz_upper,ax_lower,ay_lower,"
    "az_lower,gx_lower,gy_lower,gz_lower"
  );
}

void loop() {
  static unsigned long lastSample = 0;
  unsigned long now = millis();

  if (now - lastSample >= SAMPLE_INTERVAL_MS) {
    lastSample = now;

    Serial.print(now);
    Serial.print(",");

    printSensor(UPPER_ADDR);
    Serial.print(",");

    printSensor(LOWER_ADDR);
    Serial.println();
  }
}
