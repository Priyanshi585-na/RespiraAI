
import soundfile as sf
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import librosa
import librosa.display
import torchaudio
import torch

# ==========================================
# 1. CONFIGURATION
# ==========================================

audio_path = "samples/102_1b1_Ar_sc_Meditron.wav"
annotation_path = "samples/102_1b1_Ar_sc_Meditron.txt"

TARGET_SR = 4000

# ==========================================
# 2. LOAD AUDIO
# ==========================================

audio, sr = sf.read(audio_path, dtype="float32")

# Convert stereo to mono
if audio.ndim > 1:
    audio = audio.mean(axis=1)

audio = torch.from_numpy(audio)

print("Original sample rate:", sr)
print("Original audio shape:", audio.shape)

# ==========================================
# 3. RESAMPLE AUDIO
# ==========================================

if sr != TARGET_SR:
    resampler = torchaudio.transforms.Resample(
        orig_freq=sr,
        new_freq=TARGET_SR
    )
    audio = resampler(audio)

    sr = TARGET_SR

audio = audio.numpy()

print("Resampled sample rate:", sr)
print("Resampled audio shape:", audio.shape)

# ==========================================
# 4. TIME AXIS
# ==========================================

time = np.arange(len(audio)) / sr

# ==========================================
# 5. RAW WAVEFORM
# ==========================================

# plt.figure(figsize=(15, 4))

# plt.plot(time, audio, linewidth=0.6)

# plt.xlabel("Time (seconds)")
# plt.ylabel("Amplitude")
# plt.title("RespiraAI - Respiratory Sound Waveform")
# plt.grid()

# plt.tight_layout()
# plt.show()

# ==========================================
# 6. RMS ENERGY ENVELOPE
# ==========================================

window_size = int(0.1 * sr)  # 100 ms
hop_size = int(0.025 * sr)   # 25 ms

rms_values = []
rms_times = []

for start in range(0, len(audio) - window_size, hop_size):

    frame = audio[start:start + window_size]

    rms = np.sqrt(np.mean(frame ** 2))

    rms_values.append(rms)
    rms_times.append((start + window_size / 2) / sr)

# plt.figure(figsize=(15, 5))

# plt.plot(rms_times, rms_values)

# plt.xlabel("Time (seconds)")
# plt.ylabel("RMS Energy")
# plt.title("RespiraAI - RMS Energy Envelope")
# plt.grid()

# plt.tight_layout()
# plt.show()

# ==========================================
# 7. AUDIO SPECTROGRAM
# ==========================================

D = librosa.amplitude_to_db(
    np.abs(
        librosa.stft(
            audio,
            n_fft=1024,
            hop_length=256
        )
    ),
    ref=np.max
)

# plt.figure(figsize=(15, 5))

# librosa.display.specshow(
#     D,
#     sr=sr,
#     hop_length=256,
#     x_axis="time",
#     y_axis="hz",
#     cmap="magma"
# )

# plt.colorbar(format="%+2.0f dB")
# plt.ylim(0, 2000)

# plt.title("RespiraAI - Audio Spectrogram")

# plt.tight_layout()
# plt.show()

# ==========================================
# 8. LOAD ICBHI ANNOTATIONS
# ==========================================

annotations = pd.read_csv(
    annotation_path,
    sep=r"\s+",
    header=None,
    names=[
        "start",
        "end",
        "crackle",
        "wheeze"
    ]
)

print("\nTotal annotated cycles:", len(annotations))

print("\nFirst 10 annotations:")
print(annotations.head(10).to_string(index=False))

# ==========================================
# 9. OVERLAY ANNOTATED CYCLE BOUNDARIES
# ==========================================

# plt.figure(figsize=(15, 5))

# plt.plot(
#     time,
#     audio,
#     linewidth=0.5,
#     label="Audio waveform"
# )

# for _, row in annotations.iterrows():

#     plt.axvspan(
#         row["start"],
#         row["end"],
#         alpha=0.2
#     )

# plt.xlabel("Time (seconds)")
# plt.ylabel("Amplitude")

# plt.title(
#     "RespiraAI - Annotated Respiratory Cycle Boundaries"
# )

# plt.grid()
# plt.tight_layout()
# plt.show()

# ==========================================
# 10. CYCLE INFORMATION
# ==========================================

annotations["duration"] = (
    annotations["end"] - annotations["start"]
)

print("\nCycle duration statistics:")
print(annotations["duration"].describe())

print("\nLabel distribution:")
print(
    annotations[["crackle", "wheeze"]]
    .value_counts()
    .rename("count")
)



# Calculate cycle boundaries and durations

boundaries = annotations["start"].tolist()
boundaries.append(annotations["end"].iloc[-1])

boundary_intervals = np.diff(boundaries)

print("Total boundaries:", len(boundaries))
print("Boundary intervals:")
print(np.round(boundary_intervals, 3))

print("\nAnnotated boundaries:")
print(np.round(boundaries, 3))




# ==========================================
# ANALYZE ENERGY AROUND ANNOTATED BOUNDARIES
# ==========================================

rms_values = np.array(rms_values)
rms_times = np.array(rms_times)

internal_boundaries = annotations["start"].iloc[1:].values

window = 0.25

for boundary in internal_boundaries:

    before = rms_values[
        (rms_times >= boundary - window) &
        (rms_times < boundary)
    ]

    after = rms_values[
        (rms_times >= boundary) &
        (rms_times <= boundary + window)
    ]

    print(f"\nBoundary: {boundary:.3f} seconds")

    print(
        "Mean RMS before:",
        round(np.mean(before), 5)
    )

    print(
        "Mean RMS after:",
        round(np.mean(after), 5)
    )

    print(
        "Energy difference:",
        round(np.mean(after) - np.mean(before), 5)
    )



# ==========================================
# SPECTRAL FLUX
# ==========================================

# STFT magnitude spectrogram
stft = np.abs(
    librosa.stft(
        audio,
        n_fft=1024,
        hop_length=100
    )
)

# Normalize each frequency frame
normalized_stft = stft / (
    np.linalg.norm(stft, axis=0, keepdims=True) + 1e-10
)

# Difference between consecutive frames
spectral_difference = np.diff(
    normalized_stft,
    axis=1
)

# Positive spectral changes
spectral_flux = np.sum(
    np.maximum(spectral_difference, 0) ** 2,
    axis=0
)

flux_times = librosa.frames_to_time(
    np.arange(len(spectral_flux)),
    sr=sr,
    hop_length=100
)

# Plot
plt.figure(figsize=(15, 5))

plt.plot(flux_times, spectral_flux)

for boundary in internal_boundaries:
    plt.axvline(
        boundary,
        color="red",
        alpha=0.4,
        linestyle="--"
    )

plt.xlabel("Time (seconds)")
plt.ylabel("Spectral Flux")
plt.title("RespiraAI - Spectral Flux and Annotated Boundaries")
plt.grid()
plt.tight_layout()
plt.show()
