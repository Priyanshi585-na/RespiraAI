
import torch
import torchaudio
import soundfile as sf
from model import predict_recording

audio_path = "samples/102_1b1_Ar_sc_Meditron.wav"

audio, sr = sf.read(audio_path, dtype="float32")

audio = torch.from_numpy(audio)

result = predict_recording(audio)

print(result["final_prediction"])