#define MIC_PIN 34
#define SAMPLE_RATE 16000
#define DURATION 5
#define TOTAL_SAMPLES (SAMPLE_RATE * DURATION)

// 8-bit audio buffer: consumes only 80 KB (instead of 160 KB). 
// This fits easily in the ESP32's available heap without allocation failures.
uint8_t* audio_buffer = nullptr;

void setup() {
    Serial.begin(921600); // 921600 baud for high-speed stable dumps
    analogSetPinAttenuation(MIC_PIN, ADC_11db);
    
    // Allocate 80 KB dynamically on the heap
    audio_buffer = (uint8_t*)malloc(TOTAL_SAMPLES * sizeof(uint8_t));
    if (audio_buffer == nullptr) {
        Serial.println("ERROR: Heap allocation failed!");
        while (1);
    }
}

void loop() {
    // Print READY heartbeat to signal to the laptop that the ESP32 is listening
    Serial.println("READY");
    delay(500);
    
    bool triggered = false;
    while (Serial.available()) {
        char c = Serial.read();
        if (c == 's' || c == 'S') {
            triggered = true;
        }
    }
    
    if (triggered) {
        // Flush buffer
        while (Serial.available()) {
            Serial.read();
        }
        
        Serial.println("STARTING_RECORD");
        
        // Record silently into RAM to prevent serial blocking jitter
        unsigned long start_time = micros();
        float sample_interval = 1000000.0f / SAMPLE_RATE; // 62.5 microseconds
        
        for (int i = 0; i < TOTAL_SAMPLES; i++) {
            unsigned long target_time = start_time + (i * sample_interval);
            while (micros() < target_time) {
                // Wait for precise sampling interval
            }
            // Read 12-bit ADC and bit-shift right by 4 to compress into 8-bit (0-255)
            audio_buffer[i] = (uint8_t)(analogRead(MIC_PIN) >> 4);
        }
        
        // Dump the data once recording is finished
        Serial.println("START_DUMP");
        for (int i = 0; i < TOTAL_SAMPLES; i++) {
            Serial.println(audio_buffer[i]);
        }
        Serial.println("END_DUMP");
    }
}
