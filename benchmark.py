
import os
import time
import psutil
import torch
from model import model, predict  

from huggingface_hub import hf_hub_download

REPO_ID = "priyanshisalujaaa112/respiraAI"
MODEL_PATH = hf_hub_download(
    repo_id=REPO_ID,
    filename="respiraai_model.pt"
)
WINDOW_SAMPLES = 18364

total_params = sum(p.numel() for p in model.parameters())
trainable_params = sum(
    p.numel() for p in model.parameters() if p.requires_grad
)

model_size_mb = os.path.getsize(MODEL_PATH) / (1024 ** 2)

dummy_audio = torch.randn(WINDOW_SAMPLES)

for _ in range(3):
    predict(dummy_audio)

times = []
for _ in range(20):
    start = time.perf_counter()
    predict(dummy_audio)
    times.append((time.perf_counter() - start) * 1000)

process = psutil.Process(os.getpid())
memory_mb = process.memory_info().rss / (1024 ** 2)

print("\n===== RESPIRAAI BENCHMARK =====")
print(f"Parameters: {total_params:,}")
print(f"Trainable parameters: {trainable_params:,}")
print(f"Model size: {model_size_mb:.2f} MB")
print(f"Mean inference latency: {sum(times)/len(times):.2f} ms")
print(f"Min latency: {min(times):.2f} ms")
print(f"Max latency: {max(times):.2f} ms")
print(f"Process RAM: {memory_mb:.2f} MB")
print("Device: CPU")
