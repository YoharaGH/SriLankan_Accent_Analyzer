import os
import librosa
import numpy as np
import cv2


# =====================================
# Spectrogram Parameters
# =====================================

SAMPLE_RATE = 44100
N_FFT = 2048
HOP_LENGTH = 512
TOP_DB = 20
DB_MIN = -80
DB_MAX = 0

FIXED_DURATION = 1.0   # seconds — every clip is forced to exactly this length
FIXED_LENGTH = int(FIXED_DURATION * SAMPLE_RATE)


# =====================================
# Function
# =====================================

def create_spectrogram(audio_path, output_path):

    # -------------------------------
    # Load audio
    # -------------------------------

    y, sr = librosa.load(audio_path, sr=SAMPLE_RATE)

    # -------------------------------
    # Trim leading/trailing silence to find speech onset
    # -------------------------------

    y_trimmed, _ = librosa.effects.trim(y, top_db=TOP_DB)

    # -------------------------------
    # Force fixed length: crop if too long, pad with silence if too short.
    # This guarantees every spectrogram has the IDENTICAL width,
    # eliminating unpredictable per-recording stretch distortion.
    # -------------------------------

    if len(y_trimmed) >= FIXED_LENGTH:
        y_fixed = y_trimmed[:FIXED_LENGTH]
    else:
        pad_amount = FIXED_LENGTH - len(y_trimmed)
        y_fixed = np.pad(y_trimmed, (0, pad_amount))

    # -------------------------------
    # Short Time Fourier Transform
    # -------------------------------

    D = librosa.stft(y_fixed, n_fft=N_FFT, hop_length=HOP_LENGTH)

    # -------------------------------
    # Convert amplitude to dB, clipped to fixed range
    # -------------------------------

    S_db = librosa.amplitude_to_db(abs(D), ref=np.max)
    S_db = np.clip(S_db, DB_MIN, DB_MAX)


    # Direct array -> image conversion

    normalized = (S_db - DB_MIN) / (DB_MAX - DB_MIN)
    img = (normalized * 255).astype(np.uint8)

    img = np.flipud(img)

    # -------------------------------
    # Save image directly
    # -------------------------------

    cv2.imwrite(output_path, img)

    print("Spectrogram created:")
    print(output_path)


# =====================================
# Testing
# =====================================

if __name__ == "__main__":

    project_folder = os.path.dirname(
        os.path.dirname(os.path.abspath(__file__))
    )

    audio_file = os.path.join(project_folder, "test_input", "input.wav")
    output_file = os.path.join(project_folder, "test_input", "input.png")

    create_spectrogram(audio_file, output_file)