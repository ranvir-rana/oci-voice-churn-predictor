# Predictive Churn Prevention System

AI-powered voice analytics for telecom customer retention using OCI GenAI.

## Overview

This system analyzes customer call recordings to:
- Transcribe voice conversations (English/Arabic)
- Detect sentiment and emotional tone
- Predict churn probability with risk levels
- Generate actionable retention recommendations

## Architecture

```
Audio Upload → Speech-to-Text → OCI GenAI Analysis → Dashboard
     │              │                  │                 │
   WAV/MP3    Google Speech      Sentiment +        Risk Gauge
                                 Churn Prediction   + Actions
```

## Prerequisites

- Python 3.6+
- OCI Account with GenAI access
- OCI CLI configured (`~/.oci/config`)

## Installation

```bash
# Clone repository
git clone https://github.com/your-org/oci-voice-churn-predictor.git
cd oci-voice-churn-predictor

# Create virtual environment
python3 -m venv venv
source venv/bin/activate

# IMPORTANT: Upgrade pip first (required for cryptography package)
pip install --upgrade pip setuptools wheel

# Install dependencies
pip install -r requirements.txt

# Configure environment
cp .env.example .env
# Edit .env with your OCI credentials
```

## Configuration

Edit `.env` file:

```bash
OCI_COMPARTMENT_OCID=ocid1.compartment.oc1..your-compartment-id
OCI_ENDPOINT=https://inference.generativeai.us-chicago-1.oci.oraclecloud.com
OCI_MODEL=cohere.command-r-08-2024
OCI_PROFILE_NAME=DEFAULT
OCI_CONFIG_PATH=/home/opc/.oci/config
```

## Running the Application

```bash
# Activate virtual environment
source venv/bin/activate

# Run application
python app.py
```

Access: http://localhost:5005

### Run in Background (Production)

```bash
nohup python app.py > app.log 2>&1 &
```

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | Web UI |
| `/analyze` | POST | Upload and analyze audio file |
| `/health` | GET | Health check |

### Example API Call

```bash
curl -X POST http://localhost:5005/analyze \
  -F "audio_file=@customer_call.wav"
```

### Response

```json
{
  "success": true,
  "transcript": {
    "text": "I want to cancel my subscription...",
    "language": "English",
    "confidence": 0.92,
    "word_count": 45
  },
  "sentiment": {
    "overall_sentiment": "NEGATIVE",
    "sentiment_scores": {"positive": 0.15, "neutral": 0.25, "negative": 0.60},
    "emotional_tone": "Frustrated and dissatisfied"
  },
  "churn_prediction": {
    "churn_probability": 0.78,
    "risk_level": "HIGH",
    "risk_factors": ["Customer expressed intent to cancel"],
    "recommendations": ["Immediate retention team intervention"],
    "urgency": "IMMEDIATE"
  }
}
```

## Risk Levels

| Level | Probability | Action |
|-------|-------------|--------|
| 🔴 HIGH | 65-100% | Immediate intervention |
| 🟡 MEDIUM | 35-64% | Priority follow-up |
| 🟢 LOW | 0-34% | Standard monitoring |

## Supported Audio Formats

- WAV
- MP3
- FLAC
- OGG
- M4A

Max file size: 50MB

## Sample Audio Files

Sample audio files for testing are provided in:
```
~/oci-voice-churn-predictor/sample_audio/
```

## Troubleshooting

| Issue | Solution |
|-------|----------|
| `setuptools_rust` error | Run `pip install --upgrade pip setuptools wheel` first |
| OCI connection failed | Check `.env` credentials and `~/.oci/config` |
| Audio transcription failed | Ensure clear audio, supported format |
| Port already in use | Change port in `app.py` or kill existing process |
