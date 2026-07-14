import serial
import serial.tools.list_ports
import numpy as np
import scipy.io.wavfile as wav
import time
import os

def select_port():
    ports = list(serial.tools.list_ports.comports())
    if not ports:
        print("[ERROR] No serial ports found! Make sure your ESP32 is plugged in.")
        return None
    
    print("\n--- Available COM Ports ---")
    for idx, port in enumerate(ports):
        print(f"[{idx}] {port.device} - {port.description}")
        
    if len(ports) == 1:
        print(f"Selecting {ports[0].device} automatically...")
        return ports[0].device
        
    while True:
        try:
            choice = input("\nSelect port index (or enter COM port name directly, e.g. COM3): ").strip()
            if choice.upper().startswith("COM"):
                return choice.upper()
            choice_idx = int(choice)
            if 0 <= choice_idx < len(ports):
                return ports[choice_idx].device
        except ValueError:
            pass
        print("Invalid selection. Please enter a valid number or COM port name.")

def main():
    port = select_port()
    if not port:
        return
        
    baud = 921600 # 921600 baud for high-speed stable dumps
    duration = 5.0 # Seconds of audio to record
    sample_rate = 16000
    total_samples = int(sample_rate * duration)
    
    print(f"\n[INFO] Connecting to {port} at {baud} baud...")
    try:
        ser = serial.Serial(port, baud, timeout=1.0)
        time.sleep(1.5) # Allow serial connection to reset/stabilize
        
        print("[INFO] Waiting for READY signal from ESP32...")
        ser.reset_input_buffer()
        ready_found = False
        start_wait = time.time()
        
        # Loop and read until we see "READY"
        while time.time() - start_wait < 8.0:
            if ser.in_waiting > 0:
                line = ser.readline().decode('utf-8', errors='ignore').strip()
                if "READY" in line:
                    ready_found = True
                    break
        
        if not ready_found:
            print("[WARNING] Did not see 'READY' heartbeat from ESP32. Triggering anyway...")
            
        print("\n[START] Sending trigger command to ESP32...")
        ser.write(b's') # Send trigger byte
        ser.flush()
        ser.reset_input_buffer()
        
        # Wait for STARTING_RECORD confirmation
        started_recording = False
        start_wait = time.time()
        while time.time() - start_wait < 3.0:
            if ser.in_waiting > 0:
                line = ser.readline().decode('utf-8', errors='ignore').strip()
                if "STARTING_RECORD" in line:
                    started_recording = True
                    break
        
        if not started_recording:
            print("[WARNING] Did not see 'STARTING_RECORD' confirmation. Continuing...")
            
        print(f"\n[RECORDING] ESP32 is recording silently for {duration} seconds...")
        print(">> MAKE SOME SOUND NOW! (Speak, clap, play phone audio) <<")
        
        # Wait for the recording to finish and dump to start
        dump_started = False
        start_wait = time.time()
        while time.time() - start_wait < duration + 3.0:
            if ser.in_waiting > 0:
                line = ser.readline().decode('utf-8', errors='ignore').strip()
                if "START_DUMP" in line:
                    dump_started = True
                    break
        
        if not dump_started:
            print("[ERROR] ESP32 did not start the data dump. Check wiring or serial connection.")
            ser.close()
            return
            
        print("[RECEIVING] Capturing the 8-bit recorded audio dump from ESP32...")
        samples = []
        start_dump_time = time.time()
        
        while len(samples) < total_samples:
            if ser.in_waiting > 0:
                line = ser.readline().decode('utf-8', errors='ignore').strip()
                if "END_DUMP" in line:
                    break
                if line:
                    try:
                        val = int(line)
                        if 0 <= val <= 255:
                            samples.append(val)
                    except ValueError:
                        pass
            
            # Timeout for slow dumps (generous 15s limit)
            if time.time() - start_dump_time > 15.0:
                print("\n[WARNING] Dump timeout reached.")
                break
                
        ser.close()
        
        print(f"\n[INFO] Done! Collected {len(samples)} audio samples.")
        
        # Convert list to numpy array
        samples = np.array(samples, dtype=np.uint8)
        
        if len(samples) == 0:
            print("[ERROR] No audio samples were captured.")
            return
            
        print("[INFO] Normalizing and saving WAV file...")
        samples_float = samples.astype(np.float32)
        
        # Shift 8-bit unsigned (0-255) to center around 0
        samples_float -= 128.0
        
        max_deviation = np.max(np.abs(samples_float))
        avg_deviation = np.mean(np.abs(samples_float))
        print(f"[INFO] DC Bias Shift: {np.mean(samples):.2f}")
        print(f"[INFO] Peak Deviation: {max_deviation:.2f}")
        print(f"[INFO] Average Absolute Deviation (MAD): {avg_deviation:.2f}")
        
        # Scale to fit full range of 16-bit signed PCM
        if max_deviation > 0:
            samples_float = (samples_float / max_deviation) * 32767.0
            
        normalized_samples = samples_float.astype(np.int16)
        
        wav_filename = "streamed_audio.wav"
        wav.write(wav_filename, sample_rate, normalized_samples)
        print(f"\n[SUCCESS] Audio saved successfully to '{wav_filename}'!")
        print("Double-click the file in your directory to listen to what the ESP32 heard!")
        
    except Exception as e:
        print(f"[ERROR] Failed to run recording: {e}")

if __name__ == "__main__":
    main()
