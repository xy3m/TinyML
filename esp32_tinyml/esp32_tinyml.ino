#include <Wire.h>
#include <LiquidCrystal_I2C.h>
#include "model_data.h"

// TensorFlow Lite Micro headers
#include <TensorFlowLite_ESP32.h>
#include "tensorflow/lite/micro/all_ops_resolver.h"
#include "tensorflow/lite/micro/micro_error_reporter.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/schema/schema_generated.h"


// Set up I2C LCD
LiquidCrystal_I2C lcd(0x27, 16, 2);

// Pin configurations
#define MIC_PIN 34

// Audio Config
#define SAMPLE_RATE 16000
#define N_MFCC 13
#define HOP_LENGTH 327
#define N_FFT 512
#define N_FRAMES 49

// Audio Buffer
static int16_t audio_buffer[SAMPLE_RATE]; // 1 second of audio (32 KB instead of 64 KB)

// Precomputed Mel filter boundaries
static float mel_f[130];

// Classes
const char* CLASSES[] = {"Normal", "Glass Break", "Scream", "Alarm", "Knock"};

// TFLite Micro Globals
const tflite::Model* model = nullptr;
tflite::MicroInterpreter* interpreter = nullptr;
TfLiteTensor* input = nullptr;
TfLiteTensor* output = nullptr;

// Allocate 30KB tensor arena (reduced to fit in internal ESP32 RAM)
const int arena_size = 30 * 1024;
uint8_t tensor_arena[arena_size];

// Cooley-Tukey Radix-2 FFT
void fft(float* real, float* imag, int n) {
    int j = 0;
    for (int i = 0; i < n - 1; i++) {
        if (i < j) {
            float temp_r = real[i];
            float temp_i = imag[i];
            real[i] = real[j];
            imag[i] = imag[j];
            real[j] = temp_r;
            imag[j] = temp_i;
        }
        int k = n / 2;
        while (k <= j) {
            j -= k;
            k /= 2;
        }
        j += k;
    }
    
    for (int size = 2; size <= n; size *= 2) {
        int half_size = size / 2;
        float tab_r = cos(-2.0f * 3.14159265f / size);
        float tab_i = sin(-2.0f * 3.14159265f / size);
        for (int i = 0; i < n; i += size) {
            float w_r = 1.0f;
            float w_i = 0.0f;
            for (int k = 0; k < half_size; k++) {
                int idx1 = i + k;
                int idx2 = i + k + half_size;
                float u_r = real[idx1];
                float u_i = imag[idx1];
                float t_r = real[idx2] * w_r - imag[idx2] * w_i;
                float t_i = real[idx2] * w_i + imag[idx2] * w_r;
                real[idx1] = u_r + t_r;
                imag[idx1] = u_i + t_i;
                real[idx2] = u_r - t_r;
                imag[idx2] = u_i - t_i;
                
                float next_w_r = w_r * tab_r - w_i * tab_i;
                float next_w_i = w_r * tab_i + w_i * tab_r;
                w_r = next_w_r;
                w_i = next_w_i;
            }
        }
    }
}

// Orthonormal DCT Type-II
void dct(const float* x, float* out, int N, int M) {
    float s1 = sqrt(1.0f / N);
    float s2 = sqrt(2.0f / N);
    for (int i = 0; i < M; i++) {
        float sum = 0;
        for (int j = 0; j < N; j++) {
            sum += x[j] * cos(3.14159265f * i * (2.0f * j + 1.0f) / (2.0f * N));
        }
        out[i] = sum * (i == 0 ? s1 : s2);
    }
}

// Precompute Mel frequencies boundary points
void init_mel_filterbank() {
    float fmin = 0.0f;
    float fmax = SAMPLE_RATE / 2.0f; // 8000 Hz
    float mel_min = 2595.0f * log10(1.0f + fmin / 700.0f);
    float mel_max = 2595.0f * log10(1.0f + fmax / 700.0f);
    for (int m = 0; m < 130; m++) {
        float mel = mel_min + m * (mel_max - mel_min) / 129.0f;
        mel_f[m] = 700.0f * (pow(10.0f, mel / 2595.0f) - 1.0f);
    }
}

// Setup TensorFlow Lite Micro
void setup_tflite() {
    model = tflite::GetModel(model_tflite);
    if (model->version() != 3) {
        Serial.println("Model schema version mismatch!");
        return;
    }
    
    static tflite::AllOpsResolver resolver;
    static tflite::MicroErrorReporter error_reporter;
    
    static tflite::MicroInterpreter static_interpreter(
        model, resolver, tensor_arena, arena_size, &error_reporter);
    interpreter = &static_interpreter;
    
    if (interpreter->AllocateTensors() != kTfLiteOk) {
        Serial.println("AllocateTensors() failed!");
        return;
    }
    
    input = interpreter->input(0);
    output = interpreter->output(0);
    
    Serial.println("TFLite Micro initialized successfully.");
}

// Helper to get window samples with reflection padding and normalize on the fly
float get_normalized_sample(int idx, const int16_t* buffer, int len, float mean, float robust_peak) {
    float raw_val = 0.0f;
    if (idx < 0) {
        int reflect_idx = -idx;
        raw_val = (reflect_idx < len) ? (float)buffer[reflect_idx] : mean;
    } else if (idx >= len) {
        int reflect_idx = len - 2 - (idx - len);
        raw_val = (reflect_idx >= 0) ? (float)buffer[reflect_idx] : mean;
    } else {
        raw_val = (float)buffer[idx];
    }
    // Robust normalization: Scale by the estimated non-glitch peak.
    return (raw_val - mean) / robust_peak;
}

void setup() {
    Serial.begin(115200);
    
    // Set ADC attenuation to 11dB for full 0-3.3V dynamic range
    analogSetPinAttenuation(MIC_PIN, ADC_11db);
    
    // Initialize LCD
    lcd.init();
    lcd.backlight();
    lcd.clear();
    lcd.setCursor(0, 0);
    lcd.print("TinyML Sound Clf");
    lcd.setCursor(0, 1);
    lcd.print("Initializing...");
    delay(1000);
    
    // Initialize DSP and ML
    init_mel_filterbank();
    setup_tflite();
    
    lcd.clear();
    lcd.setCursor(0, 0);
    lcd.print("Listening...");
}

void loop() {
    // ---- 1. AUDIO CAPTURE ----
    Serial.println("Capturing 1s of audio...");
    
    unsigned long start_time = micros();
    float sample_interval = 1000000.0f / SAMPLE_RATE; // 62.5 microseconds
    
    for (int i = 0; i < SAMPLE_RATE; i++) {
        unsigned long target_time = start_time + (i * sample_interval);
        while (micros() < target_time) {
            // Wait for precise sampling interval
        }
        audio_buffer[i] = (int16_t)analogRead(MIC_PIN);
    }
    
    // ---- 2. AUDIO NORMALIZATION (PREPARATION) ----
    Serial.println("Processing audio...");
    lcd.setCursor(0, 0);
    lcd.print("Thinking...     ");
    lcd.setCursor(0, 1);
    lcd.print("                ");
    
    // Calculate DC bias (mean)
    double sum = 0;
    for (int i = 0; i < SAMPLE_RATE; i++) {
        sum += audio_buffer[i];
    }
    float mean = (float)sum / SAMPLE_RATE;
    
    // Calculate Mean Absolute Deviation (MAD) for robust amplitude gating
    float sum_dev = 0;
    for (int i = 0; i < SAMPLE_RATE; i++) {
        sum_dev += abs((float)audio_buffer[i] - mean);
    }
    float avg_dev = sum_dev / SAMPLE_RATE;
    
    // Estimate a robust peak (non-glitch peak) from the average deviation
    float robust_peak = avg_dev * 4.0f;
    if (robust_peak > 1500.0f) robust_peak = 1500.0f; // Cap at physical ADC limits
    if (robust_peak < 150.0f) robust_peak = 150.0f;   // Prevent noise amplification
    
    // Print diagnostic metrics
    Serial.print("Average Absolute Deviation (avg_dev): ");
    Serial.println(avg_dev);
    Serial.print("Robust Peak Scale: ");
    Serial.println(robust_peak);
    
    // ---- AMPLITUDE GATE ----
    static bool lcd_needs_listening_update = true;
    
    // If the average deviation is too low, it is silence. Skip inference.
    if (avg_dev < 138.0f) {
        Serial.print("Quiet ambient sound (avg_dev: ");
        Serial.print(avg_dev);
        Serial.println("). Skipping inference.");
        
        if (lcd_needs_listening_update) {
            lcd.clear();
            lcd.setCursor(0, 0);
            lcd.print("Listening...");
            lcd.setCursor(0, 1);
            lcd.print("Normal");
            lcd_needs_listening_update = false;
        }
        delay(100); 
        return;
    }
    
    // If we pass the gate, we will need to redraw "Listening/Normal" when it goes quiet again.
    lcd_needs_listening_update = true;
    
    // ---- 3. DSP & MFCC FEATURE EXTRACTION ----
    static float mfcc_features[N_FRAMES * N_MFCC];
    static float fft_real[N_FFT];
    static float fft_imag[N_FFT];
    static float power_spectrum[N_FFT / 2 + 1];
    static float mel_energies[128];
    
    for (int f = 0; f < N_FRAMES; f++) {
        // Frame centered around f * HOP_LENGTH
        for (int i = 0; i < N_FFT; i++) {
            int sample_idx = f * HOP_LENGTH - N_FFT / 2 + i;
            float val = get_normalized_sample(sample_idx, audio_buffer, SAMPLE_RATE, mean, robust_peak);
            
            // Hann windowing
            float hann = 0.5f * (1.0f - cos(2.0f * 3.14159265f * i / (N_FFT - 1)));
            fft_real[i] = val * hann;
            fft_imag[i] = 0.0f;
        }
        
        // Run FFT
        fft(fft_real, fft_imag, N_FFT);
        
        // Compute Power Spectrum S(f)
        for (int i = 0; i < N_FFT / 2 + 1; i++) {
            power_spectrum[i] = fft_real[i] * fft_real[i] + fft_imag[i] * fft_imag[i];
        }
        
        // Apply Mel scale filterbank & Convert to DB scale
        for (int m = 0; m < 128; m++) {
            mel_energies[m] = 0.0f;
            float f_start = mel_f[m];
            float f_peak = mel_f[m+1];
            float f_end = mel_f[m+2];
            float norm = 2.0f / (f_end - f_start);
            
            for (int i = 0; i < N_FFT / 2 + 1; i++) {
                float freq = i * (float)SAMPLE_RATE / (float)N_FFT;
                if (freq >= f_start && freq <= f_end) {
                    float weight = 0.0f;
                    if (freq < f_peak) {
                        weight = (freq - f_start) / (f_peak - f_start);
                    } else {
                        weight = (f_end - freq) / (f_end - f_peak);
                    }
                    mel_energies[m] += weight * norm * power_spectrum[i];
                }
            }
            mel_energies[m] = 10.0f * log10(max(mel_energies[m], 1e-10f));
        }
        
        // Compute DCT to extract 13 coefficients
        dct(mel_energies, &mfcc_features[f * N_MFCC], 128, N_MFCC);
    }
    
    // Quantize features to int8 for TFLite Micro input
    float input_scale = input->params.scale;
    int32_t input_zero_point = input->params.zero_point;
    int8_t* input_buffer = input->data.int8;
    
    // Debug print quantization parameters
    Serial.print("Input Scale: "); Serial.print(input_scale, 6);
    Serial.print(", Zero Point: "); Serial.println(input_zero_point);
    
    for (int i = 0; i < N_FRAMES * N_MFCC; i++) {
        int32_t quantized_val = round(mfcc_features[i] / input_scale) + input_zero_point;
        input_buffer[i] = (int8_t)constrain(quantized_val, -128, 127);
    }
    
    // Debug print first 5 raw and quantized features
    Serial.print("Raw MFCCs (first 5): ");
    for (int i = 0; i < 5; i++) {
        Serial.print(mfcc_features[i]);
        Serial.print(" ");
    }
    Serial.println();
    
    Serial.print("Quantized Inputs (first 5): ");
    for (int i = 0; i < 5; i++) {
        Serial.print(input_buffer[i]);
        Serial.print(" ");
    }
    Serial.println();
    
    // Run interpreter
    if (interpreter->Invoke() != kTfLiteOk) {
        Serial.println("Inference invoke failed!");
        return;
    }
    
    // Dequantize output probabilities
    int8_t* output_buffer = output->data.int8;
    float output_scale = output->params.scale;
    int32_t output_zero_point = output->params.zero_point;
    
    float probabilities[5];
    int max_class_idx = 0;
    float max_prob = -1.0f;
    
    Serial.println("--- Class Predictions ---");
    for (int i = 0; i < 5; i++) {
        probabilities[i] = (output_buffer[i] - output_zero_point) * output_scale;
        Serial.print(CLASSES[i]);
        Serial.print(": ");
        Serial.print(probabilities[i] * 100, 2);
        Serial.println("%");
        
        if (probabilities[i] > max_prob) {
            max_prob = probabilities[i];
            max_class_idx = i;
        }
    }
    Serial.println("------------------------");
    
    // ---- 5. DISPLAY RESULTS ----
    lcd.clear();
    lcd.setCursor(0, 0);
    lcd.print("Sound Detected:");
    lcd.setCursor(0, 1);
    
    // If prediction confidence is low (below 50%), default to showing "Normal" 
    // to filter out garbage classifications.
    if (max_prob < 0.50f) {
        lcd.print("Normal ");
        lcd.print((int)(max_prob * 100));
        lcd.print("%");
    } else {
        lcd.print(CLASSES[max_class_idx]);
        lcd.print(" ");
        lcd.print((int)(max_prob * 100));
        lcd.print("%");
    }
    
    // Hold results on LCD for 2.5 seconds before starting next listening cycle
    delay(2500);
    
    // Reset LCD to Listening for the next capture cycle to prevent blank screen
    lcd.clear();
    lcd.setCursor(0, 0);
    lcd.print("Listening...");
}
