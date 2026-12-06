
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio

from torchvision import models
from huggingface_hub import hf_hub_download


REPO_ID = "priyanshisalujaaa112/respiraAI"

DEVICE = torch.device("cpu")

TARGET_SR = 4000
TARGET_LENGTH = 18364
WINDOW_DURATION = TARGET_LENGTH / TARGET_SR

THRESHOLDS = [0.40, 0.44]

MEAN = torch.tensor(
    [0.485, 0.456, 0.406]
).view(1, 3, 1, 1)

STD = torch.tensor(
    [0.229, 0.224, 0.225]
).view(1, 3, 1, 1)



model_path = hf_hub_download(
    repo_id=REPO_ID,
    filename="respiraai_model.pt"
)

bundle = torch.load(
    model_path,
    map_location=DEVICE,
    weights_only=True
)

model = models.mobilenet_v2(weights=None)

model.classifier[1] = nn.Linear(
    model.last_channel,
    bundle["num_classes"]
)

model.load_state_dict(
    bundle["model_state_dict"]
)

model = model.to(DEVICE)
model.eval()

THRESHOLDS = bundle["thresholds"]

print("RespiraAI model loaded successfully!")
print("Architecture:", bundle["architecture"])
print("Labels:", bundle["labels"])
print("Thresholds:", THRESHOLDS)



def preprocess_audio(audio):

    if not isinstance(audio, torch.Tensor):
        audio = torch.tensor(
            audio,
            dtype=torch.float32
        )

    audio = audio.float()

    if audio.ndim == 1:
        audio = audio.unsqueeze(0)

    if audio.ndim != 2:
        raise ValueError(
            "Audio must have shape [samples] or [1, samples]"
        )

    if audio.shape[0] != 1:
        raise ValueError(
            "Audio must be mono"
        )

    if audio.shape[1] > TARGET_LENGTH:
        audio = audio[:, :TARGET_LENGTH]

    elif audio.shape[1] < TARGET_LENGTH:
        audio = F.pad(
            audio,
            (0, TARGET_LENGTH - audio.shape[1])
        )

    mel_transform = torchaudio.transforms.MelSpectrogram(
        sample_rate=TARGET_SR,
        n_fft=bundle["n_fft"],
        win_length=bundle["win_length"],
        hop_length=bundle["hop_length"],
        n_mels=bundle["n_mels"],
        f_min=0,
        f_max=TARGET_SR / 2
    )

    to_db = torchaudio.transforms.AmplitudeToDB()

    mel = mel_transform(audio)
    mel = to_db(mel)

    # Normalize dB values
    mel = mel.clamp(
        bundle["db_min"],
        bundle["db_max"]
    )

    mel = (
        mel - bundle["db_min"]
    ) / (
        bundle["db_max"] - bundle["db_min"]
    )

    # Resize to 224 x 224
    mel = F.interpolate(
        mel.unsqueeze(0),
        size=(
            bundle["image_size"],
            bundle["image_size"]
        ),
        mode="bilinear",
        align_corners=False
    ).squeeze(0)

    # Convert to 3 channels
    mel = mel.repeat(3, 1, 1)

    # ImageNet normalization
    mel = (
        mel.unsqueeze(0) - MEAN
    ) / STD

    return mel.to(DEVICE)

def predict(audio):
    model_input = preprocess_audio(audio)

    with torch.no_grad():

        logits = model(model_input)

        probabilities = torch.sigmoid(logits)[0]

    results = {}

    for i, label in enumerate(bundle["labels"]):

        probability = probabilities[i].item()

        results[label] = {
            "probability": round(probability, 4),
            "prediction": (
                probability >= THRESHOLDS[i]
            )
        }

    return results



def split_audio(audio):
    if not isinstance(audio, torch.Tensor):
        audio = torch.tensor(
            audio,
            dtype=torch.float32
        )

    audio = audio.float()

    if audio.ndim == 2:
        if audio.shape[0] > 1:
            raise ValueError(
                "Audio must be mono. Convert stereo to mono first."
            )
        audio = audio.squeeze(0)

    if audio.ndim != 1:
        raise ValueError(
            "Audio must be a one-dimensional mono recording."
        )

    if audio.numel() == 0:
        raise ValueError("Audio recording is empty.")

    windows = []

    for start in range(
        0,
        len(audio),
        TARGET_LENGTH
    ):

        window = audio[
            start:start + TARGET_LENGTH
        ]

        # Pad final incomplete window
        if len(window) < TARGET_LENGTH:

            window = F.pad(
                window,
                (0, TARGET_LENGTH - len(window))
            )

        windows.append(window.unsqueeze(0))

    return windows



def predict_recording(audio):
    windows = split_audio(audio)

    window_results = []

    for index, window in enumerate(windows):

        result = predict(window)

        window_results.append({
            "window": index + 1,
            "start_time": round(
                index * WINDOW_DURATION, 3
            ),
            "end_time": round(
                min(
                    (index + 1) * WINDOW_DURATION,
                    len(audio) / TARGET_SR
                ), 3
            ),
            "predictions": result
        })

    # Average probabilities across windows
    final_results = {}

    for i, label in enumerate(bundle["labels"]):

        probabilities = [
            result["predictions"][label]["probability"]
            for result in window_results
        ]

        average_probability = sum(
            probabilities
        ) / len(probabilities)

        final_results[label] = {
            "probability": round(
                average_probability, 4
            ),
            "prediction": (
                average_probability >= THRESHOLDS[i]
            )
        }

    return {
        "duration_seconds": round(
            len(audio) / TARGET_SR, 3
        ),
        "total_windows": len(windows),
        "window_results": window_results,
        "final_prediction": final_results
    }
