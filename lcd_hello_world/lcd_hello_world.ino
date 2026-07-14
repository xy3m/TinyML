#include <Wire.h>
#include <LiquidCrystal_I2C.h>

// Set the LCD address to 0x27 for a 16 chars and 2 line display
// If nothing displays, try 0x3F instead.
LiquidCrystal_I2C lcd(0x27, 16, 2);

void setup() {
  // Initialize the I2C LCD
  lcd.init();
  
  // Turn on the blacklight
  lcd.backlight();
  
  // Clear the screen
  lcd.clear();
  
  // Print Hello World on the first line
  lcd.setCursor(0, 0); // (column, row) - 0-indexed
  lcd.print("Hello, World!");
  
  // Print a second message on the second line
  lcd.setCursor(0, 1);
  lcd.print("ESP32 WROOM-32");
}

void loop() {
  // Nothing to repeat
}
