import os
import sounddevice as sd
from scipy.io.wavfile import write
import numpy as np


# ================================
# Parameters
# ================================

SAMPLE_RATE = 44100
DURATION = 2


# ================================
# Recording Function (reusable)
# ================================

def record_audio(wav_path):

    print("--------------------------------")
    input("Press ENTER and say 'Hello'...")

    print("Recording...")

    audio = sd.rec(
        int(DURATION * SAMPLE_RATE),
        samplerate=SAMPLE_RATE,
        channels=1
    )

    sd.wait()

    print("Recording finished")

    audio = np.squeeze(audio)

    write(wav_path, SAMPLE_RATE, audio)

    print("Saved:")
    print(wav_path)


# ================================
# Test
# ================================

if __name__ == "__main__":

    project_folder = os.path.dirname(
        os.path.dirname(os.path.abspath(__file__))
    )

    input_folder = os.path.join(project_folder, "test_input")

    os.makedirs(input_folder, exist_ok=True)

    wav_path = os.path.join(input_folder, "input.wav")

    print("--------------------------------")
    print("Accent Testing")
    print("--------------------------------")

    record_audio(wav_path)