import numpy as np
import scipy.io.wavfile as wav
import os

def convert():
    txt_filename = "serial_data.txt"
    wav_filename = "recorded_audio.wav"
    
    if not os.path.exists(txt_filename):
        print(f"[ERROR] File '{txt_filename}' not found! Please create it and paste your copied serial data inside it.")
        return
        
    try:
        print(f"[INFO] Reading '{txt_filename}'...")
        with open(txt_filename, "r") as f:
            data_str = f.read().strip()
        
        # Split by comma and convert to integers
        samples = [int(x) for x in data_str.split(",") if x.strip()]
        samples = np.array(samples, dtype=np.int16)
        
        if len(samples) == 0:
            print("[ERROR] No data found in the file. Make sure the numbers are comma-separated.")
            return
            
        print(f"[INFO] Read {len(samples)} samples. Processing audio...")
        
        # Remove DC offset (subtract mean)
        samples_float = samples.astype(np.float32)
        mean_val = np.mean(samples_float)
        samples_float -= mean_val
        
        # Calculate deviation info for debugging
        max_deviation = np.max(np.abs(samples_float))
        avg_deviation = np.mean(np.abs(samples_float))
        print(f"[INFO] Audio DC Bias (Mean): {mean_val:.2f}")
        print(f"[INFO] Peak Deviation from Mean: {max_deviation:.2f}")
        print(f"[INFO] Average Absolute Deviation (MAD): {avg_deviation:.2f}")
        
        # Peak normalize to full range of 16-bit PCM ([-32768, 32767])
        if max_deviation > 0:
            samples_float = (samples_float / max_deviation) * 32767.0
        
        normalized_samples = samples_float.astype(np.int16)
        
        # Save as 16kHz Mono WAV file
        wav.write(wav_filename, 16000, normalized_samples)
        print(f"[SUCCESS] Successfully created '{wav_filename}'!")
        print("Double-click the WAV file in your explorer to listen to what the ESP32 heard!")
        
    except Exception as e:
        print(f"[ERROR] Failed to convert: {e}")

if __name__ == "__main__":
    convert()
