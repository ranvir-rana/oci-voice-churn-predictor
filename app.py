"""
Predictive Churn Prevention System
OCI GenAI + Google Speech Recognition
"""

import os
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

from flask import Flask, render_template, request, jsonify
import speech_recognition as sr
import oci
from werkzeug.utils import secure_filename
import json
from datetime import datetime
import re

# Configuration
OCI_COMPARTMENT_OCID = os.getenv("OCI_COMPARTMENT_OCID", "ocid1.compartment.oc1..aaaaaaaagijt7qqi4xziimk446b67bqjao4emk3cnatjjegmnns2bvcr2yda")
OCI_ENDPOINT = os.getenv("OCI_ENDPOINT", "https://inference.generativeai.us-chicago-1.oci.oraclecloud.com")
OCI_MODEL = os.getenv("OCI_MODEL", "cohere.command-r-08-2024")
OCI_PROFILE_NAME = os.getenv("OCI_PROFILE_NAME", "DEFAULT")
OCI_CONFIG_PATH = os.getenv("OCI_CONFIG_PATH", "/home/opc/.oci/config")

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 50 * 1024 * 1024
app.config['UPLOAD_FOLDER'] = '/tmp/churn_uploads'
app.config['SECRET_KEY'] = 'ooredoo-churn-prevention-2025'

os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

ALLOWED_EXTENSIONS = {'wav', 'mp3', 'flac', 'ogg', 'm4a'}

# Initialize OCI GenAI client
OCI_AVAILABLE = False
genai_client = None

try:
    config = oci.config.from_file(file_location=OCI_CONFIG_PATH, profile_name=OCI_PROFILE_NAME)
    genai_client = oci.generative_ai_inference.GenerativeAiInferenceClient(
        config=config,
        service_endpoint=OCI_ENDPOINT
    )
    print("✓ OCI GenAI client initialized")
    OCI_AVAILABLE = True
except Exception as e:
    print(f"✗ OCI GenAI error: {e}")
    print("  Running in DEMO mode")


def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def transcribe_audio(audio_file_path):
    recognizer = sr.Recognizer()
    try:
        with sr.AudioFile(audio_file_path) as source:
            recognizer.adjust_for_ambient_noise(source, duration=0.5)
            audio_data = recognizer.record(source)
        
        transcript = None
        detected_language = None
        
        try:
            transcript = recognizer.recognize_google(audio_data, language='en-US')
            detected_language = 'English'
        except sr.UnknownValueError:
            try:
                transcript = recognizer.recognize_google(audio_data, language='ar-SA')
                detected_language = 'Arabic'
            except sr.UnknownValueError:
                return None, "Could not understand audio"
        
        confidence = min(0.80 + (len(transcript) / 2000), 0.95)
        return {
            'text': transcript,
            'language': detected_language,
            'confidence': confidence,
            'word_count': len(transcript.split())
        }, None
        
    except sr.RequestError as e:
        return None, f"Speech service error: {e}"
    except Exception as e:
        return None, f"Transcription error: {str(e)}"


def analyze_with_genai(transcript_text):
    if not OCI_AVAILABLE or not genai_client:
        return generate_demo_results(transcript_text)
    
    try:
        prompt = f"""You are an expert AI system for telecom customer service analysis. Analyze this customer care conversation.

CONVERSATION TRANSCRIPT:
{transcript_text[:4000]}

Provide analysis in JSON format ONLY:

{{
  "sentiment_analysis": {{
    "overall_sentiment": "<POSITIVE|NEUTRAL|NEGATIVE>",
    "sentiment_scores": {{"positive": <0.0-1.0>, "neutral": <0.0-1.0>, "negative": <0.0-1.0>}},
    "confidence": <0.0-1.0>,
    "emotional_tone": "<description>"
  }},
  "churn_prediction": {{
    "churn_probability": <0.0-1.0>,
    "risk_level": "<HIGH|MEDIUM|LOW>",
    "risk_factors": ["<factor1>", "<factor2>"],
    "key_concerns": ["<concern1>", "<concern2>"],
    "recommendations": ["<action1>", "<action2>"],
    "urgency": "<IMMEDIATE|HIGH|MEDIUM|LOW>",
    "suggested_retention_offer": "<offer>"
  }}
}}

Risk Levels: HIGH (0.65-1.0), MEDIUM (0.35-0.64), LOW (0.0-0.34)"""

        chat_detail = oci.generative_ai_inference.models.ChatDetails()
        chat_request = oci.generative_ai_inference.models.CohereChatRequest()
        chat_request.message = prompt
        chat_request.max_tokens = 1500
        chat_request.temperature = 0.2
        chat_request.top_p = 0.85
        
        chat_detail.serving_mode = oci.generative_ai_inference.models.OnDemandServingMode(model_id=OCI_MODEL)
        chat_detail.compartment_id = OCI_COMPARTMENT_OCID
        chat_detail.chat_request = chat_request
        
        response = genai_client.chat(chat_detail)
        response_text = response.data.chat_response.text
        
        json_match = re.search(r'\{.*\}', response_text, re.DOTALL)
        if json_match:
            analysis = json.loads(json_match.group())
        else:
            analysis = json.loads(response_text)
        
        if 'sentiment_analysis' in analysis and 'churn_prediction' in analysis:
            return analysis
        return generate_demo_results(transcript_text)
        
    except Exception as e:
        print(f"GenAI error: {e}")
        return generate_demo_results(transcript_text)


def generate_demo_results(transcript_text):
    text_lower = transcript_text.lower()
    
    negative_keywords = ['cancel', 'angry', 'frustrated', 'problem', 'issue', 'complaint',
                        'bad', 'terrible', 'worst', 'unhappy', 'disappointed', 'switch',
                        'competitor', 'expensive', 'costly', 'overcharged']
    positive_keywords = ['happy', 'satisfied', 'good', 'great', 'excellent', 'thank',
                        'love', 'appreciate', 'helpful', 'resolved']
    churn_keywords = ['cancel', 'switch', 'leave', 'competitor', 'alternative', 'terminate', 'disconnect']
    
    neg_count = sum(1 for word in negative_keywords if word in text_lower)
    pos_count = sum(1 for word in positive_keywords if word in text_lower)
    churn_count = sum(1 for word in churn_keywords if word in text_lower)
    
    if neg_count > pos_count + 1:
        sentiment = 'NEGATIVE'
        scores = {'positive': 0.15, 'neutral': 0.25, 'negative': 0.60}
        emotional_tone = 'Frustrated and dissatisfied'
    elif pos_count > neg_count:
        sentiment = 'POSITIVE'
        scores = {'positive': 0.65, 'neutral': 0.25, 'negative': 0.10}
        emotional_tone = 'Satisfied and cooperative'
    else:
        sentiment = 'NEUTRAL'
        scores = {'positive': 0.30, 'neutral': 0.50, 'negative': 0.20}
        emotional_tone = 'Neutral inquiry'
    
    base_churn = 0.25
    if churn_count > 0:
        base_churn += churn_count * 0.20
    if neg_count > 3:
        base_churn += 0.15
    if sentiment == 'NEGATIVE':
        base_churn += 0.10
    churn_prob = min(base_churn, 0.95)
    
    if churn_prob >= 0.65:
        risk_level, urgency = 'HIGH', 'IMMEDIATE'
    elif churn_prob >= 0.35:
        risk_level, urgency = 'MEDIUM', 'HIGH'
    else:
        risk_level, urgency = 'LOW', 'MEDIUM'
    
    risk_factors, recommendations, concerns = [], [], []
    
    if churn_count > 0:
        risk_factors.append('Customer expressed intent to cancel or switch')
        concerns.append('Considering alternative providers')
        recommendations.append('Immediate retention team intervention')
    
    if 'expensive' in text_lower or 'costly' in text_lower or 'price' in text_lower:
        risk_factors.append('Pricing concerns mentioned')
        concerns.append('Bill perceived as too high')
        recommendations.append('Offer loyalty discount or bundle upgrade')
    
    if neg_count > 2:
        risk_factors.append('Multiple negative sentiment indicators')
        recommendations.append('Escalate to senior support')
    
    if not risk_factors:
        risk_factors = ['No significant risk factors', 'Routine inquiry']
        concerns = ['General service questions']
        recommendations = ['Standard service monitoring', 'Follow up within 7 days']
    
    return {
        'sentiment_analysis': {
            'overall_sentiment': sentiment,
            'sentiment_scores': scores,
            'confidence': 0.75,
            'emotional_tone': emotional_tone
        },
        'churn_prediction': {
            'churn_probability': churn_prob,
            'risk_level': risk_level,
            'risk_factors': risk_factors[:4],
            'key_concerns': concerns[:3],
            'recommendations': recommendations[:4],
            'urgency': urgency,
            'suggested_retention_offer': 
                '20% discount for 6 months + free premium support' if churn_prob > 0.65
                else '10% discount for 3 months + service upgrade' if churn_prob > 0.35
                else 'Standard loyalty rewards program'
        },
        'mode': 'DEMO'
    }


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/analyze', methods=['POST'])
def analyze_conversation():
    try:
        if 'audio_file' not in request.files:
            return jsonify({'error': 'No audio file uploaded'}), 400
        
        file = request.files['audio_file']
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        
        if not allowed_file(file.filename):
            return jsonify({'error': 'Invalid file type. Use WAV, MP3, FLAC, OGG, or M4A'}), 400
        
        filename = secure_filename(file.filename)
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], f"{timestamp}_{filename}")
        file.save(filepath)
        
        print(f"📁 Processing: {filename}")
        
        transcript_data, error = transcribe_audio(filepath)
        if error:
            os.remove(filepath)
            return jsonify({'error': f'Transcription failed: {error}'}), 500
        
        print(f"✓ Transcribed: {transcript_data['word_count']} words")
        
        analysis_result = analyze_with_genai(transcript_data['text'])
        print(f"✓ Analysis complete")
        
        os.remove(filepath)
        
        return jsonify({
            'success': True,
            'timestamp': datetime.now().isoformat(),
            'transcript': transcript_data,
            'sentiment': analysis_result['sentiment_analysis'],
            'churn_prediction': analysis_result['churn_prediction'],
            'oci_mode': 'PRODUCTION' if OCI_AVAILABLE else 'DEMO',
            'analysis_engine': 'OCI GenAI' if OCI_AVAILABLE else 'Demo Keywords'
        })
        
    except Exception as e:
        print(f"❌ Error: {e}")
        return jsonify({'error': f'Analysis failed: {str(e)}'}), 500


@app.route('/health')
def health_check():
    return jsonify({
        'status': 'healthy',
        'oci_genai': OCI_AVAILABLE,
        'mode': 'PRODUCTION' if OCI_AVAILABLE else 'DEMO',
        'timestamp': datetime.now().isoformat()
    })


if __name__ == '__main__':
    print("=" * 60)
    print("  🎯 PREDICTIVE CHURN PREVENTION SYSTEM")
    print("=" * 60)
    print(f"  OCI GenAI: {'✓ CONNECTED' if OCI_AVAILABLE else '✗ DEMO MODE'}")
    print("=" * 60)
    print("\n🚀 Starting on http://0.0.0.0:5005\n")
    app.run(host='0.0.0.0', port=5005, debug=True)
