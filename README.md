
# RespiraAI 
### Respiratory Sound Classification using Deep Learning

RespiraAI is an experimental deep-learning project that analyzes respiratory audio recordings to identify two types of abnormal respiratory sounds: **crackles** and **wheezes**.

It uses a multi-label classification approach built on MobileNetV2 and provides an API for audio-based inference.

> **Disclaimer:** RespiraAI is a research prototype intended for educational and experimental purposes. It is not a medical device and must not be used for clinical diagnosis or treatment decisions.

---

## Application Preview

### Homepage
![RespiraAI Homepage](images/homepage.png)

### Prediction Results
![RespiraAI Results](images/results.png)

## Features

- Respiratory sound classification for crackles and wheezes.
- Multi-label prediction: both labels can be predicted independently.
- Audio preprocessing and resampling to 4 kHz.
- Mel spectrogram-based feature representation.
- Pretrained MobileNetV2 architecture.
- Recording-level analysis through fixed-length audio windows.
- FastAPI backend for inference.
- Interactive frontend for uploading and viewing analysis results.


## System Architecture

```text
        Audio Recording (.wav)
                 |
                 v
        Audio Preprocessing
       - Mono conversion
       - Resampling to 4 kHz
       - Window segmentation
                 |
                 v
        Mel Spectrogram
       - 40 Mel bands
       - 224 x 224 resizing
                 |
                 v
           MobileNetV2
                 |
                 v
       Multi-label Classification
          /             \
     Crackles          Wheezes
          \             /
                 |
                 v
         Prediction Results
                 |
                 v
           FastAPI Backend
                 |
                 v
            Web Interface
```

## Dataset

The project uses the **ICBHI 2017 Respiratory Sound Database**, containing respiratory recordings collected from multiple patients.

The dataset contains annotated respiratory cycles with four possible label combinations:

| Crackles | Wheezes | Interpretation |
|---|---|---|
| 0 | 0 | Neither present |
| 1 | 0 | Crackles only |
| 0 | 1 | Wheezes only |
| 1 | 1 | Both present |

The model predicts crackles and wheezes as two independent binary outputs rather than treating the four combinations as mutually exclusive classes.

### Dataset Split

A patient-independent split was used to prevent recordings from the same patient from appearing across training, validation, and test sets.

| Split | Respiratory Cycles | Patients |
|---|---:|---:|
| Training | 3,809 | 81 |
| Validation | 1,386 | 19 |
| Testing | 1,703 | 26 |
| **Total** | **6,898** | **126** |

## Model Architecture

RespiraAI uses **MobileNetV2**, a lightweight convolutional neural network initialized with pretrained ImageNet weights.

The final classification layer was modified to produce two independent logits:

- Crackles
- Wheezes

### Audio Preprocessing

The respiratory audio is processed using the following configuration:

| Parameter | Value |
|---|---:|
| Sampling Rate | 4,000 Hz |
| FFT Size | 512 |
| Window Length | 400 |
| Hop Length | 160 |
| Mel Bands | 40 |
| Image Dimensions | 224 × 224 |
| Target Audio Window | 18,364 samples |

The audio is converted into a Mel spectrogram, transformed into decibel values, normalized, resized, and converted into a three-channel image for MobileNetV2.

### Training Configuration

- Loss Function: `BCEWithLogitsLoss`
- Class Imbalance Handling: Positive class weights
- Optimizer: Adam
- Fine-tuning: Final feature blocks of MobileNetV2
- Evaluation: Independent validation and test sets

## Model Performance

The following results were obtained on the held-out test set.

### Classification Metrics

| Metric | Crackles | Wheezes |
|---|---:|---:|
| Precision | 0.45 | 0.36 |
| Recall | 0.80 | 0.50 |
| F1-score | 0.58 | 0.42 |
| Accuracy | 0.53 | 0.69 |

The model demonstrates different precision-recall trade-offs for the two sound categories. These results should be interpreted in the context of the dataset, class imbalance, and experimental setup.

### Model Efficiency

| Metric | Measurement |
|---|---:|
| Parameters | 2.23 million |
| Model Size | 8.73 MB |
| Mean Model Inference Latency | 80.05 ms |
| Process Memory (RSS) | 336.42 MB |

### API Benchmark

Measured locally using 20 requests after one warm-up request:

| Metric | Measurement |
|---|---:|
| Median Latency | 129.73 ms |
| Observed P95 Latency | 186.52 ms |
| Minimum Latency | 108.72 ms |
| Maximum Latency | 6,046.79 ms |
| Mean Latency | 426.88 ms |

**Benchmark Notes:**
- API latency includes the client-server request round trip.
- One unusually slow request significantly increased the mean.
- The observed P95 is based on a small sample and should not be interpreted as a production performance guarantee.
- Measurements were collected locally on CPU; they are not cloud deployment benchmarks.

## Recording-Level Inference

The inference pipeline divides an uploaded recording into fixed-length windows of 18,364 samples.

Each window is independently evaluated by the model. The resulting window-level scores are averaged to obtain recording-level scores, which are compared against the configured thresholds:

| Label | Threshold |
|---|---:|
| Crackles | 0.40 |
| Wheezes | 0.44 |

The API returns the overall predictions alongside individual window-level results.

**Important:** These recording-level scores are experimental aggregates, not calibrated clinical probabilities. Fixed-length windows may not correspond to the annotated respiratory cycles used during training.

## Model Weights

The trained model is available on Hugging Face:

**[RespiraAI – Model Repository](https://huggingface.co/priyanshisalujaaa112/respiraAI)**

The repository contains the trained model checkpoint and inference configuration.

## Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| Deep Learning | PyTorch |
| Model Architecture | MobileNetV2 |
| Audio Processing | Torchaudio |
| Data Processing | NumPy, Pandas |
| Backend | FastAPI |
| Frontend | HTML, CSS, JavaScript |
| Model Hosting | Hugging Face |

## Running the Project

### 1. Clone the Repository

```bash
git clone <YOUR_REPOSITORY_URL>
cd RespiraAI
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Activate it:

**Windows**
```bash
venv\Scripts\activate
```

**Linux/macOS**
```bash
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Start the Backend

```bash
uvicorn app:app --reload
```

The API will be available at:

```text
http://127.0.0.1:8000
```

Interactive API documentation:

```text
http://127.0.0.1:8000/docs
```

### 5. Open the Frontend

Open the frontend's `index.html` file in your browser and upload a supported WAV recording.

> Make sure the backend is running before using the frontend.

## API Endpoints

| Endpoint | Method | Description |
|---|---|---|
| `/` | GET | Root endpoint |
| `/health` | GET | Backend health check |
| `/predict` | POST | Analyze an uploaded audio recording |

The prediction endpoint accepts a WAV audio file and returns recording-level predictions and window-level results.

## Limitations and Future Work

Current limitations include:

- Limited dataset size and patient diversity.
- Relatively low precision for both sound categories.
- Fixed-length inference windows do not necessarily align with respiratory cycles.
- Recording-level aggregation has not been clinically validated.
- Performance has only been benchmarked locally.

Potential future improvements:

- Respiratory cycle detection before classification.
- Improved generalization across patients and recording devices.
- More robust recording-level aggregation.
- External dataset evaluation.
- Model calibration and additional performance benchmarking.

## License

This project is released under the MIT License.

## Acknowledgements

- ICBHI 2017 Respiratory Sound Database.
- PyTorch and TorchAudio.
- MobileNetV2 architecture.
- Hugging Face Hub.

---

**RespiraAI — Exploring respiratory sound classification through deep learning.**
