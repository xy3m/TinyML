import os
import numpy as np
import librosa
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from sklearn.model_selection import train_test_split

DATASET_PATH = "./dataset"
CLASSES = ["normal", "glass", "scream", "alarm", "knock"]
SAMPLE_RATE = 16000
DURATION = 1.0
N_MFCC = 13
HOP_LENGTH = 327  # Yields ~49 frames over 1 second (16000 samples)
N_FFT = 512

def extract_features(file_path):
    features = []
    try:
        audio, sr = librosa.load(file_path, sr=SAMPLE_RATE, duration=DURATION, mono=True)
        if len(audio) < SAMPLE_RATE:
            audio = librosa.util.fix_length(audio, size=SAMPLE_RATE)
        
        # 1. Clean Feature
        mfccs = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=N_MFCC, n_fft=N_FFT, hop_length=HOP_LENGTH)
        features.append(mfccs.T)
        
        # 2. Augmented Feature (Mild noise)
        noise_1 = audio + 0.005 * np.random.randn(len(audio))
        mfccs_1 = librosa.feature.mfcc(y=noise_1, sr=sr, n_mfcc=N_MFCC, n_fft=N_FFT, hop_length=HOP_LENGTH)
        features.append(mfccs_1.T)
        
        # 3. Augmented Feature (Moderate noise)
        noise_2 = audio + 0.012 * np.random.randn(len(audio))
        mfccs_2 = librosa.feature.mfcc(y=noise_2, sr=sr, n_mfcc=N_MFCC, n_fft=N_FFT, hop_length=HOP_LENGTH)
        features.append(mfccs_2.T)
        
    except Exception as e:
        print(f"Error loading {file_path}: {e}")
    return features

def main():
    print("[INFO] Starting feature extraction...")
    X, y = [], []
    for label_idx, label in enumerate(CLASSES):
        folder = os.path.join(DATASET_PATH, label)
        if not os.path.exists(folder):
            print(f"[WARNING] Directory {folder} does not exist. Skipping.")
            continue
        
        files = [f for f in os.listdir(folder) if f.endswith('.wav')]
        print(f"[INFO] Processing {len(files)} files in folder: {label}")
        for file in files:
            feats = extract_features(os.path.join(folder, file))
            for feat in feats:
                if feat is not None and feat.shape == (49, 13):
                    X.append(feat)
                    y.append(label_idx)

    if len(X) == 0:
        print("[ERROR] No training data found! Please add WAV files to your dataset folders first.")
        return

    X = np.array(X)[..., np.newaxis]  # Shape: (N, 49, 13, 1)
    y = np.array(y)

    print(f"[INFO] Total samples: {X.shape[0]}. Class distribution: {np.bincount(y)}")
    
    # Split Dataset
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # CNN Architecture
    model = Sequential([
        Conv2D(16, (3, 3), activation='relu', input_shape=(49, 13, 1), padding='same'),
        MaxPooling2D((2, 2)),
        Conv2D(32, (3, 3), activation='relu', padding='same'),
        MaxPooling2D((2, 2)),
        Dropout(0.25),
        Flatten(),
        Dense(64, activation='relu'),
        Dropout(0.5),
        Dense(len(CLASSES), activation='softmax')
    ])

    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    print("[INFO] Training model...")
    model.fit(X_train, y_train, epochs=30, batch_size=16, validation_data=(X_test, y_test))

    # Quantize Model to INT8 for resource optimization on ESP32
    print("[INFO] Quantizing model to INT8...")
    def representative_data_gen():
        for input_value in tf.data.Dataset.from_tensor_slices(X_train).batch(1).take(100):
            yield [tf.cast(input_value, tf.float32)]

    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = representative_data_gen
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8

    tflite_model_quant = converter.convert()

    with open("model.tflite", "wb") as f:
        f.write(tflite_model_quant)
    print("[SUCCESS] Quantized model saved as model.tflite")

if __name__ == "__main__":
    main()
