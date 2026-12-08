
import time
import requests
import statistics

API_URL = "http://127.0.0.1:8000/predict"  
AUDIO_PATH = "samples/102_1b1_Ar_sc_Meditron.wav"  
RUNS = 21

latencies = []

with open(AUDIO_PATH, "rb") as audio:
    audio_bytes = audio.read()

print(f"Audio size: {len(audio_bytes) / 1024:.2f} KB")
print("Running API benchmark...\n")

for i in range(RUNS):
    start = time.perf_counter()

    response = requests.post(
        API_URL,
        files={
            "file": (
                AUDIO_PATH,
                audio_bytes,
                "audio/wav"
            )
        },
        timeout=120
    )

    elapsed = (time.perf_counter() - start) * 1000

    if response.status_code != 200:
        print("API Error:", response.status_code, response.text)
        break

    latencies.append(elapsed)
    print(f"Run {i + 1}: {elapsed:.2f} ms")

measured = latencies[1:]  

print("Warm-up excluded")
print(f"Mean: {statistics.mean(measured):.2f} ms")
print(f"Median: {statistics.median(measured):.2f} ms")
print(f"P95: {sorted(measured)[int(0.95 * (len(measured)-1))]:.2f} ms")
print(f"Min: {min(measured):.2f} ms")
print(f"Max: {max(measured):.2f} ms")