
import io
import logging

import soundfile as sf
import torch
import torchaudio

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from starlette.concurrency import run_in_threadpool

from model import predict_recording



app = FastAPI(
    title="RespiraAI API",
    description="Experimental respiratory sound classification API",
    version="1.1.0"
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

TARGET_SR = 4000
MAX_UPLOAD_SIZE = 40 * 1024 * 1024  
MAX_DURATION = 300                 
MIN_DURATION = 0.1               

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5500",
        "http://127.0.0.1:5500",
        "http://localhost:3000",
        "http://127.0.0.1:3000"
    ],
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["*"]
)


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


def process_audio(audio_bytes):

    try:
        audio, sr = sf.read(
            io.BytesIO(audio_bytes),
            dtype="float32"
        )

    except Exception:
        raise HTTPException(
            status_code=400,
            detail="Unable to decode audio. Please upload a valid WAV file."
        )


    if not isinstance(sr, int) or sr < 1000 or sr > 192000:
        raise HTTPException(
            status_code=400,
            detail="Unsupported audio sample rate."
        )

    if audio.ndim not in (1, 2):
        raise HTTPException(
            status_code=400,
            detail="Unsupported audio format or channel configuration."
        )

    if audio.size == 0:
        raise HTTPException(
            status_code=400,
            detail="Uploaded audio is empty."
        )

    if not torch.isfinite(torch.from_numpy(audio)).all():
        raise HTTPException(
            status_code=400,
            detail="Audio contains invalid numerical values."
        )

    audio = torch.from_numpy(audio.copy())

    if audio.ndim == 2:

        if audio.shape[1] == 0 or audio.shape[1] > 8:
            raise HTTPException(
                status_code=400,
                detail="Unsupported number of audio channels."
            )

        audio = audio.mean(dim=1)

    original_duration = len(audio) / sr

    if original_duration < MIN_DURATION:
        raise HTTPException(
            status_code=400,
            detail="Audio recording is too short."
        )

    if original_duration > MAX_DURATION:
        raise HTTPException(
            status_code=400,
            detail="Recording exceeds the maximum duration of 5 minutes."
        )

    if sr != TARGET_SR:

        resampler = torchaudio.transforms.Resample(
            orig_freq=sr,
            new_freq=TARGET_SR
        )

        audio = resampler(audio)

    return audio, sr, original_duration



@app.post("/predict")
async def predict(file: UploadFile = File(...)):

    filename = file.filename or ""

    if not filename.lower().endswith(".wav"):
        raise HTTPException(
            status_code=400,
            detail="Only WAV files are supported."
        )

    audio_bytes = await file.read(MAX_UPLOAD_SIZE + 1)

    if not audio_bytes:
        raise HTTPException(
            status_code=400,
            detail="No audio file was uploaded."
        )

    if len(audio_bytes) > MAX_UPLOAD_SIZE:
        raise HTTPException(
            status_code=413,
            detail="File exceeds the maximum upload size of 40 MB."
        )

    audio, original_sr, duration = await run_in_threadpool(
        process_audio,
        audio_bytes
    )

    try:
        result = await run_in_threadpool(
            predict_recording,
            audio
        )

    except Exception:
        logger.exception("RespiraAI inference failed")

        raise HTTPException(
            status_code=500,
            detail="Prediction failed. Please try again."
        )

    return {
        "filename": filename,
        "original_sample_rate": original_sr,
        "processed_sample_rate": TARGET_SR,
        "duration_seconds": round(duration, 3),
        "total_windows": result["total_windows"],
        "window_results": result["window_results"],
        "final_prediction": result["final_prediction"]
    }
