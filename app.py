
import io

import soundfile as sf
import torch
import torchaudio

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from model import predict_recording


# ==========================================
# 1. INITIALIZE FASTAPI
# ==========================================

app = FastAPI(
    title="RespiraAI API",
    description="Respiratory sound classification API",
    version="1.0.0"
)

# Allow local frontend connections
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5500",
        "http://127.0.0.1:5500",
        "http://localhost:3000",
        "http://127.0.0.1:3000"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)

TARGET_SR = 4000


# ==========================================
# 2. HEALTH CHECK
# ==========================================

@app.get("/")
def home():
    return {
        "message": "Welcome to RespiraAI API",
        "status": "running"
    }


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "model": "MobileNetV2",
        "device": "CPU"
    }


# ==========================================
# 3. AUDIO PREPROCESSING
# ==========================================

def process_audio(audio_bytes):

    try:
        audio, sr = sf.read(
            io.BytesIO(audio_bytes),
            dtype="float32"
        )

    except Exception:
        raise HTTPException(
            status_code=400,
            detail="Unable to read audio. Please upload a valid WAV file."
        )

    if audio.size == 0:
        raise HTTPException(
            status_code=400,
            detail="Uploaded audio is empty."
        )

    # Convert NumPy array to tensor
    audio = torch.from_numpy(audio)

    # Convert stereo to mono
    if audio.ndim == 2:
        audio = audio.mean(dim=1)

    # Resample to 4 kHz
    if sr != TARGET_SR:

        resampler = torchaudio.transforms.Resample(
            orig_freq=sr,
            new_freq=TARGET_SR
        )

        audio = resampler(audio)

    return audio, sr


# ==========================================
# 4. RECORDING PREDICTION ENDPOINT
# ==========================================

@app.post("/predict")
async def predict(file: UploadFile = File(...)):

    # Validate file extension
    if not file.filename.lower().endswith(".wav"):
        raise HTTPException(
            status_code=400,
            detail="Only WAV files are supported."
        )

    # Read uploaded file
    audio_bytes = await file.read()

    if not audio_bytes:
        raise HTTPException(
            status_code=400,
            detail="No audio file was uploaded."
        )

    # Process audio
    audio, original_sr = process_audio(audio_bytes)

    duration = len(audio) / TARGET_SR

    if duration < 0.1:
        raise HTTPException(
            status_code=400,
            detail="Audio recording is too short."
        )

    # Run model inference
    try:
        result = predict_recording(audio)

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(error)}"
        )

    # Return response
    return {
        "filename": file.filename,
        "original_sample_rate": original_sr,
        "processed_sample_rate": TARGET_SR,
        "duration_seconds": round(duration, 3),
        "total_windows": result["total_windows"],
        "window_results": result["window_results"],
        "final_prediction": result["final_prediction"]
    }
