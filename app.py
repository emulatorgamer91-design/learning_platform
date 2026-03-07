#!/usr/bin/env python3
"""
Video Learning Platform - Flask Backend API
Provides transcription services and file handling for the learning platform.
"""

import os
import sys
import subprocess
import shutil

# ─── Auto-restart under venv Python ──────────────────────────────────────────
# When run directly (python app.py) from the system Python, re-exec under
# .venv/Scripts/python.exe BEFORE any 3rd-party imports.  This avoids the
# transformers/tokenizers version mismatch entirely.
if __name__ == '__main__':
    _venv_python = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        '.venv', 'Scripts', 'python.exe'
    )
    if os.path.exists(_venv_python):
        _cur = os.path.normcase(os.path.abspath(sys.executable))
        _venv = os.path.normcase(os.path.abspath(_venv_python))
        if _cur != _venv:
            print(f"[app.py] Re-launching under venv Python: {_venv_python}")
            sys.exit(subprocess.run([_venv_python] + sys.argv).returncode)
# ─────────────────────────────────────────────────────────────────────────────

# ─── Hugging Face cache default (project preference) ─────────────────────────
# Keep model downloads off C: by default for this app. Users can still override
# by setting HF_HOME / HUGGINGFACE_HUB_CACHE / HF_HUB_CACHE explicitly.
_default_hf_home = r'D:\HF'
if not os.environ.get('HF_HOME'):
    os.environ['HF_HOME'] = _default_hf_home

_default_hf_hub = os.path.join(os.environ['HF_HOME'], 'hub')
if not os.environ.get('HUGGINGFACE_HUB_CACHE'):
    os.environ['HUGGINGFACE_HUB_CACHE'] = _default_hf_hub
if not os.environ.get('HF_HUB_CACHE'):
    os.environ['HF_HUB_CACHE'] = _default_hf_hub

os.makedirs(os.environ['HF_HOME'], exist_ok=True)
os.makedirs(os.environ['HUGGINGFACE_HUB_CACHE'], exist_ok=True)
# ─────────────────────────────────────────────────────────────────────────────

import json
import io
import base64
import tempfile
import uuid
import re
import random
from datetime import datetime, timedelta
from urllib.parse import quote
from urllib.request import Request, urlopen
from pathlib import Path


from flask import Flask, request, jsonify, send_file, send_from_directory, Response, after_this_request
from flask_cors import CORS
from werkzeug.utils import secure_filename
import threading
import requests

# Add parent directory to path to import video_transcriber
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from video_transcriber import VideoTranscriber, TranscriptionConfig

# Import yt-dlp for YouTube downloads
try:
    import yt_dlp
    YTDLP_AVAILABLE = True
except ImportError:
    YTDLP_AVAILABLE = False
    print("Warning: yt-dlp not installed. YouTube support disabled.")

try:
    from deep_translator import GoogleTranslator
    DEEP_TRANSLATOR_AVAILABLE = True
except ImportError:
    GoogleTranslator = None
    DEEP_TRANSLATOR_AVAILABLE = False
    print("Warning: deep-translator not installed. Falling back to MyMemory translation.")

app = Flask(__name__)
CORS(app)

# Configuration
UPLOAD_FOLDER = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'uploads')
TRANSCRIPT_FOLDER = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'transcripts')
ALLOWED_EXTENSIONS = {'mp4', 'mov', 'avi', 'mkv', 'webm', 'm4v', 'mp3', 'wav', 'm4a', 'pdf', 'txt'}

# Create directories
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(TRANSCRIPT_FOLDER, exist_ok=True)

# Store transcription jobs
transcription_jobs = {}

# Ollama configuration
OLLAMA_BASE_URL = os.environ.get('OLLAMA_URL', 'http://localhost:11434')
OLLAMA_MODEL = os.environ.get('OLLAMA_MODEL', 'llama3.2')

STOPWORDS = {
    'the', 'and', 'that', 'this', 'with', 'from', 'have', 'were', 'what',
    'when', 'where', 'which', 'about', 'into', 'there', 'their', 'your',
    'will', 'would', 'could', 'should', 'they', 'them', 'then', 'than',
    'because', 'while', 'after', 'before', 'been', 'being', 'does', 'did',
    'done', 'also', 'just', 'very', 'more', 'most', 'some', 'such', 'only',
    'like', 'each', 'much', 'many', 'over', 'under', 'between', 'through',
    'across', 'using', 'used', 'user', 'users', 'video', 'audio', 'segment',
    'transcript', 'learning', 'platform', 'into', 'onto', 'than', 'these',
    'those', 'here', 'there', 'ours', 'theirs', 'ourselves', 'yourself',
    'itself', 'himself', 'herself', 'themselves', 'because', 'therefore',
    'however', 'within', 'without', 'again', 'further', 'once', 'same',
    'both', 'either', 'neither', 'under', 'above', 'below', 'might', 'must',
    'shall', 'cannot', 'cant', 'dont', 'isnt', 'wasnt', 'arent', 'hasnt',
    'hadnt', 'a', 'an', 'in', 'on', 'at', 'to', 'of', 'for', 'by', 'or',
    'is', 'are', 'was', 'be', 'as', 'it', 'if', 'we', 'you', 'he', 'she',
    'i', 'my', 'me', 'our', 'us', 'his', 'her', 'its', 'do', 'no', 'yes'
}


def check_ollama_available():
    """Check if Ollama is running and accessible"""
    try:
        response = requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=5)
        return response.status_code == 200
    except Exception:
        return False


def get_ollama_models():
    """Get list of available Ollama models"""
    try:
        response = requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=5)
        if response.status_code == 200:
            data = response.json()
            return [model['name'] for model in data.get('models', [])]
    except Exception:
        pass
    return []


def chat_with_ollama(message, context=None, model=None, context_type=None):
    """Send a chat message to Ollama with optional context"""
    model = model or OLLAMA_MODEL

    # Build the prompt with context
    if context and context_type == 'document':
        system_prompt = f"""You are a helpful AI assistant analyzing a document. Use the following document content to answer questions:

DOCUMENT CONTENT:
{context}

Instructions:
- Answer questions based on the document content provided above
- If the answer is not in the document, say so clearly
- Be concise but thorough in your responses
- You may quote relevant passages when helpful"""
    elif context:
        system_prompt = f"""You are a helpful AI assistant analyzing video content. Use the following transcription context to answer questions:

TRANSCRIPTION CONTEXT:
{context}

Instructions:
- Answer questions based on the transcription content provided above
- If the answer is not in the transcription, say so clearly
- Be concise but thorough in your responses
- You can reference specific timestamps if relevant"""
    else:
        system_prompt = "You are a helpful AI assistant. Answer questions about the content provided."
    
    payload = {
        "model": model,
        "prompt": message,
        "system": system_prompt,
        "stream": False,
        "options": {
            "temperature": 0.7,
            "num_predict": 2048
        }
    }
    
    response = requests.post(
        f"{OLLAMA_BASE_URL}/api/generate",
        json=payload,
        timeout=120
    )
    
    if response.status_code == 200:
        return response.json().get('response', '')
    else:
        raise Exception(f"Ollama API error: {response.status_code}")


def format_transcription_for_context(result):
    """Format transcription result into context string for LLM"""
    if not result:
        return ""
    
    context_parts = []
    context_parts.append(f"Full Transcription:\n{result.get('text', '')}\n")
    context_parts.append("Segments with timestamps:")
    
    for seg in result.get('segments', []):
        start = seg.get('start', 0)
        minutes = int(start // 60)
        seconds = int(start % 60)
        timestamp = f"[{minutes:02d}:{seconds:02d}]"
        text = seg.get('text', '').strip()
        context_parts.append(f"{timestamp} {text}")
    
    return "\n".join(context_parts)


def _extract_json_object(text):
    """Extract JSON object from a raw text response."""
    if not text or not isinstance(text, str):
        return None

    text = text.strip()
    try:
        return json.loads(text)
    except Exception:
        pass

    match = re.search(r'\{[\s\S]*\}', text)
    if not match:
        return None

    try:
        return json.loads(match.group(0))
    except Exception:
        return None


def _clamp_question_count(value, default=6, min_value=3, max_value=12):
    """Validate and clamp quiz question count."""
    try:
        parsed = int(value)
    except Exception:
        parsed = default
    return max(min_value, min(max_value, parsed))


def _first_sentence(text, fallback=''):
    """Return first sentence-like chunk from text."""
    if not text:
        return fallback
    cleaned = re.sub(r'\s+', ' ', text).strip()
    if not cleaned:
        return fallback
    parts = re.split(r'(?<=[.!?])\s+', cleaned)
    candidate = parts[0].strip() if parts else cleaned
    return candidate[:220]


def _to_iso_utc(dt):
    """Serialize datetime in ISO UTC format."""
    return dt.replace(microsecond=0).isoformat() + 'Z'


def _parse_iso_utc(value):
    """Parse ISO datetime with optional Z suffix."""
    if not value or not isinstance(value, str):
        return None
    text = value.strip()
    if not text:
        return None
    if text.endswith('Z'):
        text = text[:-1]
    try:
        return datetime.fromisoformat(text)
    except Exception:
        return None


def _build_segments(result):
    """Normalize transcript segments for API responses."""
    grouped_segments = []
    current_group = None
    sentence_break_chars = ('.',)

    def flush_group():
        nonlocal current_group
        if not current_group:
            return
        current_group['text'] = ' '.join(current_group['parts']).strip()
        current_group.pop('parts', None)
        grouped_segments.append(current_group)
        current_group = None

    for seg in (result or {}).get('segments', []):
        text = (seg.get('text') or '').strip()
        if not text:
            continue

        if current_group is None:
            current_group = {
                'id': seg.get('id', 0),
                'start': seg.get('start', 0),
                'end': seg.get('end', 0),
                'words': list(seg.get('words', [])),
                'parts': [text],
            }
        else:
            current_group['end'] = seg.get('end', current_group['end'])
            current_group['words'].extend(seg.get('words', []))
            current_group['parts'].append(text)

        if text.endswith(sentence_break_chars):
            flush_group()

    flush_group()
    return grouped_segments


def _restore_job_from_disk(job_id):
    """Restore a completed transcription job from persisted transcript JSON."""
    if job_id in transcription_jobs:
        return transcription_jobs[job_id]

    transcript_path = os.path.join(TRANSCRIPT_FOLDER, f"{job_id}.json")
    if not os.path.exists(transcript_path):
        return None

    try:
        with open(transcript_path, 'r', encoding='utf-8') as f:
            result = json.load(f)
    except Exception:
        return None

    upload_match = next(Path(UPLOAD_FOLDER).glob(f"{job_id}_*"), None)
    video_path = str(upload_match) if upload_match else None
    original_filename = upload_match.name.split('_', 1)[1] if upload_match and '_' in upload_match.name else f"{job_id}.mp4"

    transcription_jobs[job_id] = {
        'id': job_id,
        'status': 'completed',
        'video_path': video_path,
        'filename': original_filename,
        'result': result,
        'transcript_path': transcript_path,
        'created_at': json.dumps({})
    }
    return transcription_jobs[job_id]


def allowed_file(filename):
    """Check if a filename has an allowed extension."""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def is_youtube_url(url):
    """Return True if url looks like a YouTube link."""
    return bool(re.search(r'(youtube\.com|youtu\.be)', url or ''))


def download_youtube_video(url, output_path):
    """Download a YouTube video with yt-dlp. Returns (title, duration)."""
    if not YTDLP_AVAILABLE:
        raise RuntimeError("yt-dlp is not installed. Run: pip install yt-dlp")

    ydl_opts = {
        'format': 'bestvideo[ext=mp4]+bestaudio[ext=m4a]/best[ext=mp4]/best',
        'outtmpl': output_path,
        'merge_output_format': 'mp4',
        'quiet': True,
        'no_warnings': True,
    }
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=True)
    return info.get('title', 'YouTube Video'), info.get('duration', 0)


def transcribe_video_async(job_id, video_path, language=None, model_size='base'):
    """Transcribe video/audio in the current thread and update transcription_jobs."""
    try:
        transcription_jobs[job_id]['status'] = 'processing'

        config = TranscriptionConfig(
            model_size=model_size,
            language=language,
            word_timestamps=True,
            verbose=False,
        )
        transcriber = VideoTranscriber(config)
        transcriber.load_model(use_faster=True)

        ext = Path(video_path).suffix.lower()
        if ext in ['.mp3', '.wav', '.m4a']:
            result = transcriber.transcribe(video_path)
        else:
            result = transcriber.transcribe_video(video_path)

        # Ensure duration is populated
        if not result.get('duration'):
            segs = result.get('segments', [])
            result['duration'] = segs[-1]['end'] if segs else 0

        transcript_path = os.path.join(TRANSCRIPT_FOLDER, f"{job_id}.json")
        with open(transcript_path, 'w', encoding='utf-8') as f:
            json.dump(result, f, ensure_ascii=False)

        transcription_jobs[job_id].update({
            'status': 'completed',
            'result': result,
            'transcript_path': transcript_path,
        })

    except Exception as e:
        transcription_jobs[job_id]['status'] = 'error'
        transcription_jobs[job_id]['error'] = str(e)


def process_document_async(job_id, file_path):
    """Extract text from a PDF or TXT file and store the result in transcription_jobs."""
    try:
        transcription_jobs[job_id]['status'] = 'processing'

        ext = Path(file_path).suffix.lower()
        text = ''

        if ext == '.txt':
            with open(file_path, 'r', encoding='utf-8', errors='replace') as f:
                text = f.read()
        elif ext == '.pdf':
            try:
                import pdfplumber
                with pdfplumber.open(file_path) as pdf:
                    text = '\n\n'.join(page.extract_text() or '' for page in pdf.pages)
            except ImportError:
                try:
                    import PyPDF2
                    with open(file_path, 'rb') as f:
                        reader = PyPDF2.PdfReader(f)
                        text = '\n\n'.join(p.extract_text() or '' for p in reader.pages)
                except ImportError:
                    raise RuntimeError(
                        "PDF extraction requires pdfplumber or PyPDF2. "
                        "Install with: pip install pdfplumber"
                    )

        paragraphs = [p.strip() for p in text.splitlines() if p.strip()]
        segments = [
            {'id': i, 'start': i * 5.0, 'end': (i + 1) * 5.0, 'text': p, 'words': []}
            for i, p in enumerate(paragraphs)
        ]
        result = {
            'text': text,
            'segments': segments,
            'language': 'unknown',
            'duration': len(segments) * 5.0,
        }

        transcript_path = os.path.join(TRANSCRIPT_FOLDER, f"{job_id}.json")
        with open(transcript_path, 'w', encoding='utf-8') as f:
            json.dump(result, f, ensure_ascii=False)

        transcription_jobs[job_id].update({
            'status': 'completed',
            'result': result,
            'transcript_path': transcript_path,
        })

    except Exception as e:
        transcription_jobs[job_id]['status'] = 'error'
        transcription_jobs[job_id]['error'] = str(e)


@app.route('/api/youtube', methods=['POST'])
def download_youtube():
    """Download YouTube video and start transcription"""
    data = request.get_json()
    
    if not data or 'url' not in data:
        return jsonify({'error': 'No YouTube URL provided'}), 400
    
    url = data['url']
    
    if not is_youtube_url(url):
        return jsonify({'error': 'Invalid YouTube URL'}), 400
    
    # Generate unique job ID
    job_id = str(uuid.uuid4())
    
    # Get transcription options
    language = data.get('language', None)
    model_size = data.get('model_size', 'base')
    
    # Initialize job
    transcription_jobs[job_id] = {
        'id': job_id,
        'status': 'downloading',
        'video_path': None,
        'filename': 'youtube_video.mp4',
        'youtube_url': url,
        'created_at': json.dumps({})
    }
    
    # Start download and transcription in background
    def process_youtube():
        try:
            video_path = os.path.join(UPLOAD_FOLDER, f"{job_id}_youtube_video.mp4")
            title, duration = download_youtube_video(url, video_path)
            
            transcription_jobs[job_id]['status'] = 'downloaded'
            transcription_jobs[job_id]['video_path'] = video_path
            transcription_jobs[job_id]['title'] = title
            transcription_jobs[job_id]['duration'] = duration
            
            # Start transcription
            transcribe_video_async(job_id, video_path, language, model_size)
            
        except Exception as e:
            transcription_jobs[job_id]['status'] = 'error'
            transcription_jobs[job_id]['error'] = str(e)
    
    thread = threading.Thread(target=process_youtube)
    thread.start()
    
    return jsonify({
        'job_id': job_id,
        'status': 'downloading',
        'message': 'YouTube video download started'
    })


@app.route('/api/upload', methods=['POST'])
def upload_video():
    """Handle video upload and start transcription"""
    if 'video' not in request.files:
        return jsonify({'error': 'No video file provided'}), 400
    
    file = request.files['video']
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400
    
    if not allowed_file(file.filename):
        return jsonify({'error': 'Invalid file type'}), 400
    
    # Generate unique job ID
    job_id = str(uuid.uuid4())
    
    # Save uploaded file
    filename = secure_filename(file.filename)
    video_path = os.path.join(UPLOAD_FOLDER, f"{job_id}_{filename}")
    file.save(video_path)
    
    # Get transcription options
    language = request.form.get('language', None)
    model_size = request.form.get('model_size', 'base')
    
    # Initialize job
    transcription_jobs[job_id] = {
        'id': job_id,
        'status': 'uploaded',
        'video_path': video_path,
        'filename': filename,
        'created_at': json.dumps({})
    }
    
    ext = filename.rsplit('.', 1)[1].lower()
    if ext in ['pdf', 'txt']:
        # Start document processing in background
        thread = threading.Thread(
            target=process_document_async,
            args=(job_id, video_path)
        )
        thread.start()
        return jsonify({
            'job_id': job_id,
            'status': 'uploaded',
            'message': 'Document uploaded and processing started'
        })
    
    # Start transcription in background
    thread = threading.Thread(
        target=transcribe_video_async,
        args=(job_id, video_path, language if language else None, model_size)
    )
    thread.start()
    
    return jsonify({
        'job_id': job_id,
        'status': 'uploaded',
        'message': 'Video uploaded and transcription started'
    })


@app.route('/api/status/<job_id>', methods=['GET'])
def get_status(job_id):
    """Get transcription status"""
    if job_id not in transcription_jobs:
        restored = _restore_job_from_disk(job_id)
        if not restored:
            return jsonify({'error': 'Job not found'}), 404
    
    job = transcription_jobs[job_id]
    response = {
        'job_id': job_id,
        'status': job['status'],
        'filename': job['filename']
    }
    
    if job['status'] == 'completed':
        result = job['result']
        response['transcription'] = {
            'text': result.get('text', ''),
            'segments': _build_segments(result),
            'language': result.get('language', 'unknown'),
            'duration': result.get('duration', 0)
        }
    elif job['status'] == 'error':
        response['error'] = job.get('error', 'Unknown error')
    
    return jsonify(response)


@app.route('/api/video/<job_id>', methods=['GET'])
def get_video(job_id):
    """Serve video file"""
    if job_id not in transcription_jobs:
        restored = _restore_job_from_disk(job_id)
        if not restored:
            return jsonify({'error': 'Job not found'}), 404
    
    video_path = transcription_jobs[job_id].get('video_path')
    
    # Check if video_path exists and is not None
    if not video_path:
        return jsonify({'error': 'Video not ready yet. Still downloading...'}), 503
    
    if not os.path.exists(video_path):
        return jsonify({'error': 'Video file not found'}), 404
    
    return send_file(video_path, mimetype='video/mp4')


@app.route('/api/export/<job_id>/<format>', methods=['GET'])
def export_transcription(job_id, format):
    """Export transcription in various formats"""
    if job_id not in transcription_jobs:
        return jsonify({'error': 'Job not found'}), 404
    
    job = transcription_jobs[job_id]
    if job['status'] != 'completed':
        return jsonify({'error': 'Transcription not completed'}), 400
    
    result = job['result']
    filename_base = Path(job['filename']).stem
    
    if format == 'txt':
        # Plain text export
        output_path = os.path.join(TRANSCRIPT_FOLDER, f"{job_id}.txt")
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(result.get('text', ''))
        return send_file(output_path, as_attachment=True, download_name=f"{filename_base}.txt")
    
    elif format == 'srt':
        # SRT subtitle format
        output_path = os.path.join(TRANSCRIPT_FOLDER, f"{job_id}.srt")
        transcriber = VideoTranscriber()
        transcriber.save_transcription(result, output_path.replace('.srt', ''), 'srt')
        return send_file(output_path, as_attachment=True, download_name=f"{filename_base}.srt")
    
    elif format == 'vtt':
        # VTT subtitle format
        output_path = os.path.join(TRANSCRIPT_FOLDER, f"{job_id}.vtt")
        transcriber = VideoTranscriber()
        transcriber.save_transcription(result, output_path.replace('.vtt', ''), 'vtt')
        return send_file(output_path, as_attachment=True, download_name=f"{filename_base}.vtt")
    
    elif format == 'json':
        # JSON format with full details
        output_path = os.path.join(TRANSCRIPT_FOLDER, f"{job_id}_full.json")
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
        return send_file(output_path, as_attachment=True, download_name=f"{filename_base}.json")
    
    else:
        return jsonify({'error': 'Invalid format'}), 400


@app.route('/api/pdf/<job_id>', methods=['POST'])
def export_pdf(job_id):
    """Export transcription as PDF"""
    if job_id not in transcription_jobs:
        return jsonify({'error': 'Job not found'}), 404
    
    job = transcription_jobs[job_id]
    if job['status'] != 'completed':
        return jsonify({'error': 'Transcription not completed'}), 400
    
    try:
        from fpdf import FPDF
        
        result = job['result']
        filename_base = Path(job['filename']).stem
        output_path = os.path.join(TRANSCRIPT_FOLDER, f"{job_id}.pdf")
        
        # Get PDF options from request
        data = request.get_json() or {}
        text_color = data.get('textColor', '#333333')
        font_size = data.get('fontSize', 12)
        line_height = data.get('lineHeight', 1.5)
        include_timestamps = data.get('includeTimestamps', True)
        title = data.get('title', f"Transcription: {filename_base}")
        
        # Create PDF
        pdf = FPDF()
        pdf.add_page()
        pdf.set_auto_page_break(auto=True, margin=15)
        
        # Convert hex color to RGB
        r = int(text_color[1:3], 16) if len(text_color) >= 7 else 51
        g = int(text_color[3:5], 16) if len(text_color) >= 7 else 51
        b = int(text_color[5:7], 16) if len(text_color) >= 7 else 51
        
        # Title
        pdf.set_font("Arial", 'B', 16)
        pdf.cell(0, 10, title, ln=True)
        pdf.ln(5)
        
        # Metadata
        pdf.set_font("Arial", '', 10)
        pdf.set_text_color(128, 128, 128)
        pdf.cell(0, 5, f"Duration: {result.get('duration', 0):.1f}s | Language: {result.get('language', 'unknown')}", ln=True)
        pdf.ln(5)
        
        # Content
        pdf.set_text_color(r, g, b)
        pdf.set_font("Arial", '', font_size)
        
        for segment in result.get('segments', []):
            if include_timestamps:
                start = segment.get('start', 0)
                minutes = int(start // 60)
                seconds = int(start % 60)
                timestamp = f"[{minutes:02d}:{seconds:02d}] "
                pdf.set_font("Arial", 'B', font_size)
                pdf.write(font_size * line_height * 0.5, timestamp)
            
            pdf.set_font("Arial", '', font_size)
            text = segment.get('text', '').strip()
            pdf.multi_cell(0, font_size * line_height * 0.5, text)
            pdf.ln(2)
        
        pdf.output(output_path)
        
        return send_file(output_path, as_attachment=True, download_name=f"{filename_base}.pdf")
        
    except ImportError:
        return jsonify({'error': 'PDF generation requires fpdf. Install with: pip install fpdf'}), 500
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/notes/<job_id>', methods=['POST', 'GET'])
def handle_notes(job_id):
    """Save or retrieve notes for a transcription"""
    notes_path = os.path.join(TRANSCRIPT_FOLDER, f"{job_id}_notes.json")
    
    if request.method == 'POST':
        data = request.get_json()
        with open(notes_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2)
        return jsonify({'message': 'Notes saved'})
    
    else:
        if os.path.exists(notes_path):
            with open(notes_path, 'r', encoding='utf-8') as f:
                return jsonify(json.load(f))
        return jsonify({'highlights': [], 'annotations': []})


# ─── Translation helper functions ─────────────────────────────────────────────

def _normalize_lang_code(code):
    """Normalize a language code to lowercase, e.g. 'EN' -> 'en', 'zh-CN' -> 'zh-cn'."""
    if not code or not isinstance(code, str):
        return code
    return code.strip().lower()


def _is_bad_translation(translated, original):
    """Return True if the translation looks useless (empty, identical, or garbage)."""
    if not translated or not isinstance(translated, str):
        return True
    t = translated.strip().lower()
    o = (original or '').strip().lower()
    if not t:
        return True
    # Identical means nothing was translated
    if t == o:
        return True
    # If the translation is just punctuation / whitespace
    if not re.sub(r'[\s\W]+', '', t):
        return True
    return False


def _translate_text(text, target_language, source_language='en'):
    """Translate a single text string using Google Translate or MyMemory fallback.

    Returns (translated_text, provider_name).
    """
    if not text or not isinstance(text, str) or not text.strip():
        return text, 'passthrough'

    target_language = _normalize_lang_code(target_language)
    source_language = _normalize_lang_code(source_language) or 'auto'

    # Strategy 1: deep-translator GoogleTranslator
    if DEEP_TRANSLATOR_AVAILABLE:
        try:
            translated = GoogleTranslator(
                source=source_language, target=target_language
            ).translate(text)
            if translated and not _is_bad_translation(translated, text):
                return translated, 'google'
        except Exception as e:
            print(f"[translate] GoogleTranslator failed: {e}")

    # Strategy 2: MyMemory free API
    try:
        lang_pair = f"{source_language}|{target_language}"
        encoded_text = quote(text[:500])  # MyMemory has a limit
        url = f"https://api.mymemory.translated.net/get?q={encoded_text}&langpair={lang_pair}"
        req = Request(url, headers={'User-Agent': 'LearningPlatform/1.0'})
        with urlopen(req, timeout=10) as resp:
            data = json.loads(resp.read().decode('utf-8'))
            translated = data.get('responseData', {}).get('translatedText', '')
            if translated and not _is_bad_translation(translated, text):
                return translated, 'mymemory'
    except Exception as e:
        print(f"[translate] MyMemory failed: {e}")

    # Nothing worked — return original
    return text, 'passthrough'


@app.route('/api/translate/batch', methods=['POST'])
def translate_batch_api():
    """Translate an array of transcript segments using Google Translate (streaming NDJSON).

    Accepts: { segments: [{id, start, end, text}, ...], target_language: "es" }
    Streams back one NDJSON line per segment so the client can show live progress.
    NOTE: Ollama is NOT used here – only GoogleTranslator / MyMemory.
    """
    data = request.get_json() or {}
    segments = data.get('segments')
    target_language = data.get('target_language') or data.get('targetLanguage')
    source_language = data.get('source_language') or data.get('sourceLanguage') or 'en'

    if not segments or not isinstance(segments, list) or len(segments) == 0:
        return jsonify({'error': 'Provide a "segments" array'}), 400
    if not target_language:
        return jsonify({'error': 'Provide a "target_language"'}), 400

    def generate_stream():
        total = len(segments)
        translated_count = 0

        yield json.dumps({
            'type': 'status',
            'message': f'Translating to {target_language}...',
            'phase': 'translating',
            'done': 0,
            'total': total,
        }) + '\n'

        for idx, seg in enumerate(segments):
            sid = seg.get('id')
            original = (seg.get('text') or '').strip()

            if not original:
                translated_text = ''
            else:
                try:
                    translated_text, _provider = _translate_text(
                        original, target_language, source_language
                    )
                except Exception as e:
                    print(f"[batch-translate] Segment {sid} failed: {e}")
                    translated_text = original

            is_translated = bool(translated_text and translated_text != original)
            if is_translated:
                translated_count += 1

            yield json.dumps({
                'type': 'segment',
                'id': sid,
                'start': seg.get('start', 0),
                'end': seg.get('end', 0),
                'original': original,
                'text': translated_text,
                'done': idx + 1,
                'total': total,
            }) + '\n'

        yield json.dumps({
            'type': 'done',
            'total': total,
            'translated': translated_count,
            'provider': 'google',
            'target_language': target_language,
        }) + '\n'

    return Response(
        generate_stream(),
        mimetype='application/x-ndjson',
        headers={'X-Accel-Buffering': 'no', 'Cache-Control': 'no-cache'},
    )


@app.route('/api/translate', methods=['POST'])
def translate_text_api():
    """Translate text into a target language."""
    data = request.get_json() or {}
    text = (data.get('text') or '').strip()
    target_language = data.get('target_language') or data.get('targetLanguage')
    source_language = data.get('source_language') or data.get('sourceLanguage') or 'en'

    if not text:
        return jsonify({'error': 'No text provided'}), 400

    if not target_language:
        return jsonify({'error': 'No target language provided'}), 400

    try:
        translated_text, provider = _translate_text(text, target_language, source_language)
        return jsonify({
            'translated_text': translated_text,
            'target_language': _normalize_lang_code(target_language),
            'source_language': _normalize_lang_code(source_language) or 'auto',
            'provider': provider
        })
    except Exception as e:
        return jsonify({'error': f'Translation failed: {str(e)}'}), 502


# ─── Hinglish Translation ────────────────────────────────────────────────────

# Comprehensive English-to-Hinglish word map (Roman script Hindi)
_HINGLISH_WORDS = {
    # Pronouns
    'i': 'main', 'me': 'mujhe', 'my': 'mera', 'mine': 'mera',
    'we': 'hum', 'us': 'humein', 'our': 'hamara', 'ours': 'hamara',
    'you': 'tum', 'your': 'tumhara', 'yours': 'tumhara',
    'he': 'woh', 'him': 'usse', 'his': 'uska',
    'she': 'woh', 'her': 'uski',
    'it': 'yeh', 'its': 'iska',
    'they': 'woh log', 'them': 'unhe', 'their': 'unka',
    'this': 'yeh', 'that': 'woh', 'these': 'yeh sab', 'those': 'woh sab',
    'myself': 'khud', 'yourself': 'khud', 'himself': 'khud',
    'herself': 'khud', 'themselves': 'khud',
    'everyone': 'sab log', 'everybody': 'sab log', 'someone': 'koi',
    'somebody': 'koi', 'nobody': 'koi nahi', 'nothing': 'kuch nahi',
    'something': 'kuch', 'everything': 'sab kuch', 'anything': 'kuch bhi',

    # Common verbs
    'is': 'hai', 'am': 'hoon', 'are': 'hain', 'was': 'tha', 'were': 'the',
    'be': 'hona', 'been': 'hua', 'being': 'ho raha',
    'have': 'hai', 'has': 'hai', 'had': 'tha',
    'do': 'karo', 'does': 'karta hai', 'did': 'kiya', 'done': 'ho gaya',
    'will': 'karenge', 'would': 'karte', 'shall': 'karenge',
    'can': 'sakta hai', 'could': 'sakta tha', 'may': 'shayad',
    'might': 'ho sakta hai', 'must': 'zaroor', 'should': 'chahiye',
    'go': 'jao', 'going': 'ja rahe', 'gone': 'chala gaya', 'went': 'gaya',
    'come': 'aao', 'coming': 'aa rahe', 'came': 'aaya',
    'see': 'dekho', 'seeing': 'dekh rahe', 'saw': 'dekha', 'seen': 'dekha',
    'know': 'jaante ho', 'knowing': 'jaante hue', 'knew': 'jaanta tha', 'known': 'jaana jaata',
    'think': 'socho', 'thinking': 'soch rahe', 'thought': 'socha',
    'want': 'chahte ho', 'wanted': 'chahta tha', 'wanting': 'chahte hue',
    'need': 'zaroorat hai', 'needed': 'zaroorat thi',
    'get': 'lo', 'getting': 'mil raha', 'got': 'mila',
    'make': 'banao', 'making': 'bana rahe', 'made': 'banaya',
    'take': 'lo', 'taking': 'le rahe', 'took': 'liya', 'taken': 'liya',
    'give': 'do', 'giving': 'de rahe', 'gave': 'diya', 'given': 'diya gaya',
    'tell': 'batao', 'telling': 'bata rahe', 'told': 'bataya',
    'say': 'bolo', 'saying': 'bol rahe', 'said': 'bola',
    'ask': 'pucho', 'asking': 'puch rahe', 'asked': 'pucha',
    'use': 'istemaal karo', 'using': 'istemaal kar rahe', 'used': 'istemaal kiya',
    'find': 'dhundho', 'finding': 'dhundh rahe', 'found': 'mila',
    'try': 'koshish karo', 'trying': 'koshish kar rahe', 'tried': 'koshish ki',
    'work': 'kaam karo', 'working': 'kaam kar rahe', 'worked': 'kaam kiya',
    'call': 'bulao', 'calling': 'bula rahe', 'called': 'bulaya',
    'feel': 'mehsoos karo', 'feeling': 'mehsoos ho raha', 'felt': 'mehsoos hua',
    'keep': 'rakho', 'keeping': 'rakh rahe', 'kept': 'rakha',
    'let': 'do', 'leave': 'chodo', 'leaving': 'chod rahe', 'left': 'choda',
    'put': 'rakho', 'putting': 'rakh rahe',
    'start': 'shuru karo', 'starting': 'shuru ho raha', 'started': 'shuru kiya',
    'begin': 'shuru karo', 'beginning': 'shuru ho raha', 'began': 'shuru hua',
    'help': 'madad karo', 'helping': 'madad kar rahe', 'helped': 'madad ki',
    'show': 'dikhao', 'showing': 'dikha rahe', 'showed': 'dikhaya',
    'hear': 'suno', 'hearing': 'sun rahe', 'heard': 'suna',
    'play': 'khelo', 'playing': 'khel rahe', 'played': 'khela',
    'run': 'bhaago', 'running': 'bhaag rahe', 'ran': 'bhaaga',
    'move': 'hilo', 'moving': 'hil rahe', 'moved': 'hila',
    'live': 'raho', 'living': 'reh rahe', 'lived': 'raha',
    'believe': 'vishwaas karo', 'believed': 'vishwaas kiya',
    'happen': 'hota hai', 'happened': 'hua', 'happening': 'ho raha hai',
    'write': 'likho', 'writing': 'likh rahe', 'wrote': 'likha', 'written': 'likha gaya',
    'sit': 'baitho', 'sitting': 'baithe hue', 'sat': 'baitha',
    'stand': 'khade ho', 'standing': 'khade hue', 'stood': 'khada hua',
    'understand': 'samjho', 'understanding': 'samajh rahe', 'understood': 'samjha',
    'watch': 'dekho', 'watching': 'dekh rahe', 'watched': 'dekha',
    'follow': 'follow karo', 'following': 'follow kar rahe', 'followed': 'follow kiya',
    'stop': 'ruko', 'stopping': 'ruk rahe', 'stopped': 'ruka',
    'create': 'banao', 'creating': 'bana rahe', 'created': 'banaya',
    'speak': 'bolo', 'speaking': 'bol rahe', 'spoke': 'bola', 'spoken': 'bola gaya',
    'read': 'padho', 'reading': 'padh rahe',
    'learn': 'seekho', 'learning': 'seekh rahe', 'learned': 'seekha',
    'change': 'badlo', 'changing': 'badal rahe', 'changed': 'badla',
    'open': 'kholo', 'opening': 'khol rahe', 'opened': 'khola',
    'close': 'band karo', 'closing': 'band kar rahe', 'closed': 'band kiya',
    'walk': 'chalo', 'walking': 'chal rahe', 'walked': 'chala',
    'win': 'jeeto', 'winning': 'jeet rahe', 'won': 'jeeta',
    'remember': 'yaad karo', 'remembered': 'yaad kiya',
    'buy': 'kharido', 'buying': 'kharid rahe', 'bought': 'kharida',
    'wait': 'ruko', 'waiting': 'intezaar kar rahe', 'waited': 'intezaar kiya',
    'send': 'bhejo', 'sending': 'bhej rahe', 'sent': 'bheja',
    'build': 'banao', 'building': 'bana rahe', 'built': 'banaya',
    'stay': 'raho', 'staying': 'reh rahe', 'stayed': 'raha',
    'fall': 'giro', 'falling': 'gir rahe', 'fell': 'gira',
    'eat': 'khao', 'eating': 'kha rahe', 'ate': 'khaya',
    'drink': 'piyo', 'drinking': 'pi rahe', 'drank': 'piya',
    'sleep': 'so jao', 'sleeping': 'so rahe', 'slept': 'soya',
    'wake': 'utho', 'waking': 'uth rahe', 'woke': 'utha',
    'bring': 'lao', 'bringing': 'la rahe', 'brought': 'laaya',
    'pay': 'paisa do', 'paying': 'paisa de rahe', 'paid': 'paisa diya',
    'meet': 'milo', 'meeting': 'mil rahe', 'met': 'mila',
    'look': 'dekho', 'looking': 'dekh rahe', 'looked': 'dekha',
    'talk': 'baat karo', 'talking': 'baat kar rahe', 'talked': 'baat ki',
    'die': 'mar', 'dying': 'mar raha', 'died': 'mar gaya',
    'grow': 'badho', 'growing': 'badh raha', 'grew': 'badha',
    'sell': 'becho', 'selling': 'bech rahe', 'sold': 'becha',
    'decide': 'faisla karo', 'decided': 'faisla kiya',
    'explain': 'samjhao', 'explained': 'samjhaya', 'explaining': 'samjha rahe',
    'turn': 'mudo', 'turning': 'mud rahe', 'turned': 'muda',
    'break': 'todo', 'breaking': 'tod rahe', 'broke': 'toda', 'broken': 'toota',
    'carry': 'uthao', 'carrying': 'utha rahe', 'carried': 'uthaya',
    'pick': 'choose karo', 'picked': 'chuna', 'picking': 'chun rahe',
    'hold': 'pakdo', 'holding': 'pakde hue', 'held': 'pakda',
    'fight': 'lado', 'fighting': 'lad rahe', 'fought': 'lada',
    'spend': 'kharch karo', 'spending': 'kharch kar rahe', 'spent': 'kharch kiya',
    'love': 'pyaar karo', 'loving': 'pyaar kar rahe', 'loved': 'pyaar kiya',
    'hate': 'nafrat', 'hating': 'nafrat kar rahe',
    'enjoy': 'maza lo', 'enjoying': 'maza le rahe', 'enjoyed': 'maza aaya',
    'fail': 'fail ho gaya', 'failed': 'fail hua',
    'pass': 'pass ho gaya', 'passed': 'pass hua',

    # Common nouns
    'time': 'waqt', 'day': 'din', 'night': 'raat', 'today': 'aaj',
    'tomorrow': 'kal', 'yesterday': 'kal', 'morning': 'subah',
    'evening': 'shaam', 'year': 'saal', 'month': 'mahina', 'week': 'hafta',
    'hour': 'ghanta', 'minute': 'minute', 'second': 'second',
    'people': 'log', 'person': 'insaan', 'man': 'aadmi', 'woman': 'aurat',
    'boy': 'ladka', 'girl': 'ladki', 'child': 'bachcha', 'children': 'bachche',
    'baby': 'bachcha', 'friend': 'dost', 'friends': 'dost',
    'family': 'family', 'father': 'papa', 'mother': 'mummy',
    'brother': 'bhai', 'sister': 'behen', 'son': 'beta', 'daughter': 'beti',
    'husband': 'pati', 'wife': 'patni',
    'teacher': 'teacher', 'student': 'student', 'doctor': 'doctor',
    'world': 'duniya', 'country': 'desh', 'city': 'shehar',
    'home': 'ghar', 'house': 'ghar', 'room': 'kamra', 'door': 'darwaza',
    'water': 'paani', 'food': 'khana', 'money': 'paisa', 'book': 'kitaab',
    'school': 'school', 'road': 'rasta', 'car': 'gaadi',
    'phone': 'phone', 'computer': 'computer', 'internet': 'internet',
    'name': 'naam', 'place': 'jagah', 'thing': 'cheez', 'things': 'cheezein',
    'life': 'zindagi', 'death': 'maut', 'heart': 'dil', 'mind': 'dimag',
    'hand': 'haath', 'eye': 'aankh', 'eyes': 'aankhein', 'head': 'sir',
    'face': 'chehra', 'body': 'sharir', 'voice': 'awaaz',
    'word': 'shabd', 'words': 'shabd', 'language': 'bhaasha',
    'story': 'kahani', 'answer': 'jawaab', 'question': 'sawaal',
    'problem': 'problem', 'idea': 'idea', 'reason': 'wajah',
    'way': 'tarika', 'part': 'hissa', 'side': 'taraf',
    'end': 'ant', 'point': 'point', 'fact': 'fact',
    'power': 'taakat', 'love': 'pyaar', 'luck': 'kismat',
    'truth': 'sach', 'lie': 'jhooth', 'dream': 'sapna', 'hope': 'umeed',
    'fear': 'dar', 'pain': 'dard', 'happiness': 'khushi', 'anger': 'gussa',
    'peace': 'shaanti', 'war': 'jung', 'fight': 'ladai',
    'game': 'game', 'song': 'gaana', 'movie': 'film',
    'picture': 'tasveer', 'news': 'khabar',
    'weather': 'mausam', 'rain': 'baarish', 'sun': 'suraj',
    'fire': 'aag', 'air': 'hawa', 'earth': 'dharti',

    # Adjectives
    'good': 'accha', 'bad': 'bura', 'great': 'bahut accha', 'best': 'sabse accha',
    'worst': 'sabse bura', 'big': 'bada', 'small': 'chhota',
    'long': 'lamba', 'short': 'chhota', 'tall': 'lamba',
    'new': 'naya', 'old': 'purana', 'young': 'jawaan',
    'first': 'pehla', 'last': 'aakhri', 'next': 'agla',
    'right': 'sahi', 'wrong': 'galat', 'true': 'sach', 'false': 'jhootha',
    'important': 'important', 'different': 'alag', 'same': 'same',
    'beautiful': 'sundar', 'ugly': 'badsurat',
    'happy': 'khush', 'sad': 'udaas', 'angry': 'gussa',
    'strong': 'mazboot', 'weak': 'kamzor',
    'fast': 'tez', 'slow': 'dheere', 'quick': 'jaldi',
    'hard': 'mushkil', 'easy': 'aasaan', 'difficult': 'mushkil',
    'sure': 'pakka', 'ready': 'tayyar', 'clear': 'saaf',
    'free': 'free', 'full': 'bhara', 'empty': 'khaali',
    'hot': 'garam', 'cold': 'thanda', 'warm': 'garam',
    'rich': 'ameer', 'poor': 'gareeb',
    'simple': 'simple', 'real': 'asli', 'fake': 'nakli',
    'possible': 'mumkin', 'impossible': 'namumkin',
    'enough': 'kaafi', 'many': 'bahut saare', 'much': 'bahut',
    'few': 'kuch', 'little': 'thoda', 'more': 'aur zyada', 'less': 'kam',
    'other': 'doosra', 'another': 'ek aur', 'every': 'har',
    'each': 'har ek', 'own': 'apna', 'only': 'sirf', 'very': 'bahut',

    # Adverbs & connectors
    'not': 'nahi', 'no': 'nahi', 'yes': 'haan', 'also': 'bhi',
    'too': 'bhi', 'very': 'bahut', 'really': 'sach mein', 'actually': 'actually',
    'just': 'bas', 'still': 'abhi bhi', 'already': 'pehle se',
    'never': 'kabhi nahi', 'always': 'hamesha', 'sometimes': 'kabhi kabhi',
    'often': 'aksar', 'usually': 'aam taur pe', 'maybe': 'shayad',
    'probably': 'shayad', 'definitely': 'pakka', 'certainly': 'bilkul',
    'here': 'yahan', 'there': 'wahan', 'now': 'ab', 'then': 'phir',
    'again': 'phir se', 'well': 'accha', 'almost': 'lagbhag',
    'soon': 'jaldi', 'later': 'baad mein', 'early': 'jaldi',
    'together': 'saath mein', 'alone': 'akele',
    'please': 'please', 'sorry': 'sorry', 'thank': 'shukriya',
    'thanks': 'shukriya', 'okay': 'theek hai', 'ok': 'theek hai',

    # Prepositions & conjunctions
    'in': 'mein', 'on': 'pe', 'at': 'pe', 'to': 'ko',
    'for': 'ke liye', 'with': 'ke saath', 'from': 'se',
    'by': 'se', 'about': 'ke baare mein', 'between': 'ke beech',
    'after': 'ke baad', 'before': 'se pehle', 'during': 'ke dauraan',
    'without': 'ke bina', 'through': 'se', 'into': 'mein',
    'of': 'ka', 'up': 'upar', 'down': 'neeche', 'out': 'bahar',
    'over': 'upar', 'under': 'neeche', 'above': 'upar', 'below': 'neeche',
    'around': 'aas paas', 'near': 'paas', 'far': 'door',
    'and': 'aur', 'but': 'lekin', 'or': 'ya', 'so': 'toh',
    'because': 'kyunki', 'if': 'agar', 'when': 'jab', 'while': 'jab tak',
    'where': 'jahan', 'what': 'kya', 'who': 'kaun', 'why': 'kyun',
    'how': 'kaise', 'which': 'kaunsa', 'whether': 'ya nahi',
    'although': 'haalankeh', 'though': 'lekin', 'since': 'jab se',
    'until': 'jab tak', 'unless': 'jab tak nahi',
    'than': 'se', 'like': 'jaise', 'as': 'jaise',

    # Numbers
    'one': 'ek', 'two': 'do', 'three': 'teen', 'four': 'chaar',
    'five': 'paanch', 'six': 'chheh', 'seven': 'saat', 'eight': 'aath',
    'nine': 'nau', 'ten': 'das', 'hundred': 'sau', 'thousand': 'hazaar',
    'million': 'das lakh', 'first': 'pehla', 'second': 'doosra', 'third': 'teesra',

    # Common phrases (multi-word keys handled separately)
    'of course': 'bilkul', 'a lot': 'bahut zyada', 'right now': 'abhi',
    'at least': 'kam se kam', 'at all': 'bilkul bhi',
    'each other': 'ek doosre', 'kind of': 'thoda sa',
    'sort of': 'thoda sa', 'in fact': 'asal mein',
    'as well': 'bhi', 'no one': 'koi nahi',
    'come on': 'chalo', 'let me': 'mujhe do', 'let us': 'chalo',
}

# Multi-word Hinglish phrases (matched first, before word-level)
_HINGLISH_PHRASES = {
    'of course': 'bilkul',
    'a lot': 'bahut zyada',
    'right now': 'abhi',
    'at least': 'kam se kam',
    'not at all': 'bilkul nahi',
    'at all': 'bilkul bhi',
    'each other': 'ek doosre ko',
    'i am': 'main hoon',
    'i was': 'main tha',
    'you are': 'tum ho',
    'you were': 'tum the',
    'he is': 'woh hai',
    'she is': 'woh hai',
    'they are': 'woh log hain',
    'we are': 'hum hain',
    'it is': 'yeh hai',
    'there is': 'wahan hai',
    'there are': 'wahan hain',
    'do not': 'mat karo',
    "don't": 'mat karo',
    'did not': 'nahi kiya',
    "didn't": 'nahi kiya',
    'will not': 'nahi karenge',
    "won't": 'nahi karenge',
    'can not': 'nahi kar sakte',
    "can't": 'nahi kar sakte',
    'could not': 'nahi kar sake',
    "couldn't": 'nahi kar sake',
    'should not': 'nahi karna chahiye',
    "shouldn't": 'nahi karna chahiye',
    'would not': 'nahi karte',
    "wouldn't": 'nahi karte',
    'have to': 'karna padega',
    'has to': 'karna padega',
    'had to': 'karna pada',
    'want to': 'karna chahte ho',
    'going to': 'karne waale hain',
    'used to': 'karte the',
    'kind of': 'thoda sa',
    'sort of': 'thoda sa',
    'a bit': 'thoda',
    'in fact': 'asal mein',
    'as well': 'bhi',
    'no one': 'koi nahi',
    'come on': 'chalo yaar',
    'let me': 'mujhe karne do',
    'let us': 'chalo hum',
    "let's": 'chalo',
    'look at': 'dekho',
    'listen to': 'suno',
    'talk to': 'baat karo',
    'think about': 'socho',
    'what is': 'kya hai',
    'how is': 'kaisa hai',
    'who is': 'kaun hai',
    'where is': 'kahan hai',
    'when is': 'kab hai',
    'why is': 'kyun hai',
    'what are': 'kya hain',
    'how are': 'kaise hain',
    'how are you': 'kaise ho tum',
    'thank you': 'shukriya',
    'good morning': 'suprabhat',
    'good night': 'shubh ratri',
    'excuse me': 'suniye',
    'i think': 'mujhe lagta hai',
    'i know': 'mujhe pata hai',
    'i want': 'mujhe chahiye',
    'i need': 'mujhe zaroorat hai',
    'i like': 'mujhe pasand hai',
    'i love': 'mujhe pyaar hai',
    'you know': 'pata hai na',
    'you know what': 'pata hai kya',
    'by the way': 'waise',
    'on the other hand': 'doosri taraf',
    'as soon as possible': 'jitna jaldi ho sake',
    'once upon a time': 'ek baar ki baat hai',
    'long time ago': 'bahut pehle ki baat hai',
    'for example': 'jaise ki',
    'in other words': 'matlab',
    'such as': 'jaise',
}


def _hinglish_word_translate(text):
    """Translate English text to Hinglish using word/phrase mapping (fallback)."""
    if not text or not isinstance(text, str):
        return text

    result = text.lower().strip()

    # Phase 1 — replace multi-word phrases (longest first)
    for phrase in sorted(_HINGLISH_PHRASES, key=len, reverse=True):
        if phrase in result:
            result = result.replace(phrase, _HINGLISH_PHRASES[phrase])

    # Phase 2 — word-level replacement
    tokens = result.split()
    out = []
    for token in tokens:
        # Separate trailing punctuation
        punct = ''
        core = token
        while core and core[-1] in '.,!?;:\'")-':
            punct = core[-1] + punct
            core = core[:-1]
        lead = ''
        while core and core[0] in '(\'"':
            lead += core[0]
            core = core[1:]

        replacement = _HINGLISH_WORDS.get(core)
        if replacement is None:
            # Try stripping common suffixes
            for suffix in ('ing', 'ed', 'es', 'ies', 'ied', 's', 'ly', 'er', 'est'):
                base = re.sub(f'{suffix}$', '', core)
                if base and base != core:
                    replacement = _HINGLISH_WORDS.get(base)
                    if replacement:
                        break
        out.append(lead + (replacement if replacement else core) + punct)

    return ' '.join(out)


# ─── Hinglish model ──────────────────────────────────────────────────────────
HINGLISH_MODEL = os.environ.get('HINGLISH_MODEL', 'glm-4.7:cloud')

_HINGLISH_SYSTEM_PROMPT = """You are an expert Hinglish translator. Convert the given English text into natural Hinglish — the casual mix of Hindi and English that Indians use in everyday conversation.

RULES:
1. Write everything in ROMAN SCRIPT (Latin alphabet) — NO Devanagari.
2. Keep English technical terms, brand names, and commonly used English words as-is (e.g., phone, computer, internet, video, app, problem, idea, school, office, meeting, etc.)
3. Convert common English verbs, adjectives, and filler words to their Hindi equivalents in Roman script.
4. Use natural Hindi grammar structure where appropriate.
5. Add natural Hinglish filler words where they feel organic: "yaar", "na", "toh", "bhai", "accha", "matlab", "basically", etc.
6. Maintain the original meaning and tone.
7. Make it sound like how an educated Indian would naturally speak — not formal Hindi, not pure English.
8. Return ONLY the translated text, nothing else."""


def _hinglish_via_ollama(text, model=None):
    """Use Ollama LLM (GLM4) for high-quality Hinglish translation of a single text block."""
    model = model or HINGLISH_MODEL

    payload = {
        "model": model,
        "prompt": f"Translate this English text to Hinglish:\n\n{text}",
        "system": _HINGLISH_SYSTEM_PROMPT,
        "stream": False,
        "options": {
            "temperature": 0.6,
            "num_predict": 2048
        }
    }

    response = requests.post(
        f"{OLLAMA_BASE_URL}/api/generate",
        json=payload,
        timeout=120
    )

    if response.status_code == 200:
        result = response.json().get('response', '').strip()
        # Clean up: remove any quotes wrapping the response
        if result.startswith('"') and result.endswith('"'):
            result = result[1:-1]
        if result.startswith("'") and result.endswith("'"):
            result = result[1:-1]
        return result
    else:
        raise Exception(f"Ollama API error: {response.status_code}")


def _hinglish_batch_via_ollama(segments, model=None):
    """Translate an entire transcript (list of segments) via Ollama GLM4 in one shot.

    Sends all segments with their IDs to the LLM.  The LLM is asked to
    return a JSON array with {id, text} for each translated segment.
    Falls back to line-by-line parsing if JSON is not valid.
    """
    model = model or HINGLISH_MODEL

    # Build numbered transcript for the prompt
    seg_lines = []
    for seg in segments:
        seg_id = seg.get('id', 0)
        start = seg.get('start', 0)
        minutes = int(start // 60)
        seconds = int(start % 60)
        timestamp = f"{minutes:02d}:{seconds:02d}"
        text = (seg.get('text') or '').strip()
        seg_lines.append(f"[{seg_id}] [{timestamp}] {text}")

    transcript_block = "\n".join(seg_lines)

    system = _HINGLISH_SYSTEM_PROMPT + """

ADDITIONAL INSTRUCTIONS FOR BATCH TRANSLATION:
- You will receive a full transcript with numbered segments in this format:
  [ID] [TIMESTAMP] English text
- Translate EACH segment to Hinglish individually, preserving the ID.
- Return a valid JSON array where each element is: {"id": <number>, "text": "<hinglish translation>"}
- Translate EVERY segment — do NOT skip any.
- Do NOT include timestamps in the translated text.
- Return ONLY the JSON array, nothing else — no markdown, no explanation.

EXAMPLE INPUT:
[0] [00:00] Hello everyone, welcome to today's lecture.
[1] [00:05] Today we will discuss machine learning concepts.

EXAMPLE OUTPUT:
[{"id": 0, "text": "Hello everyone, aaj ki lecture mein aapka swagat hai."},{"id": 1, "text": "Aaj hum machine learning ke concepts discuss karenge."}]"""

    prompt = f"Translate this entire transcript to Hinglish:\n\n{transcript_block}"

    # Calculate generous token budget: ~3x source length
    total_chars = sum(len(seg.get('text', '')) for seg in segments)
    num_predict = max(4096, int(total_chars * 3))

    payload = {
        "model": model,
        "prompt": prompt,
        "system": system,
        "stream": False,
        "options": {
            "temperature": 0.5,
            "num_predict": num_predict
        }
    }

    response = requests.post(
        f"{OLLAMA_BASE_URL}/api/generate",
        json=payload,
        timeout=600   # generous timeout for long transcripts
    )

    if response.status_code != 200:
        raise Exception(f"Ollama API error: {response.status_code}")

    raw = response.json().get('response', '').strip()

    # ── Parse the response ──────────────────────────────────────────
    result_map = {}  # id -> translated text

    # Strategy 1: try to parse as JSON array
    try:
        # Strip markdown code fences if present
        cleaned = raw
        if cleaned.startswith('```'):
            cleaned = re.sub(r'^```(?:json)?\s*', '', cleaned)
            cleaned = re.sub(r'\s*```$', '', cleaned)

        parsed = json.loads(cleaned)
        if isinstance(parsed, list):
            for item in parsed:
                if isinstance(item, dict) and 'id' in item and 'text' in item:
                    result_map[int(item['id'])] = str(item['text']).strip()
    except (json.JSONDecodeError, ValueError):
        pass

    # Strategy 2: extract individual JSON objects from the text
    if not result_map:
        for m in re.finditer(r'\{\s*"id"\s*:\s*(\d+)\s*,\s*"text"\s*:\s*"((?:[^"\\]|\\.)*)"\s*\}', raw):
            seg_id = int(m.group(1))
            text = m.group(2).replace('\\"', '"').replace('\\n', '\n')
            result_map[seg_id] = text.strip()

    # Strategy 3: line-by-line fallback — look for [ID] prefix pattern
    if not result_map:
        for line in raw.split('\n'):
            line = line.strip()
            m = re.match(r'^\[?(\d+)\]?\s*[:\-–]?\s*(.+)$', line)
            if m:
                seg_id = int(m.group(1))
                text = m.group(2).strip().strip('"').strip("'")
                if text:
                    result_map[seg_id] = text

    return result_map


def _translate_to_hinglish(text, model=None):
    """Translate English text to Hinglish with Ollama → Google+Transliterate → dictionary fallback."""
    if not text or not isinstance(text, str):
        return text, 'passthrough'

    text = text.strip()
    if not text:
        return text, 'passthrough'

    # Strategy 1: Ollama LLM (best quality)
    if check_ollama_available():
        try:
            result = _hinglish_via_ollama(text, model)
            if result and not _is_bad_translation(result, text):
                return result, 'ollama-hinglish'
        except Exception as e:
            print(f"[Hinglish] Ollama failed: {e}")

    # Strategy 2: Google Translate to Hindi → then we transliterate back
    # (This gives Devanagari, so we transliterate it to Roman script)
    if DEEP_TRANSLATOR_AVAILABLE:
        try:
            hindi_text = GoogleTranslator(source='en', target='hi').translate(text)
            if hindi_text and not _is_bad_translation(hindi_text, text):
                # Transliterate Devanagari to Roman script
                roman = _devanagari_to_roman(hindi_text)
                if roman and roman != hindi_text:
                    return roman, 'google-transliterated'
        except Exception as e:
            print(f"[Hinglish] Google+Transliterate failed: {e}")

    # Strategy 3: Dictionary-based word replacement (offline fallback)
    try:
        result = _hinglish_word_translate(text)
        if result and result.lower().strip() != text.lower().strip():
            return result, 'dictionary-hinglish'
    except Exception as e:
        print(f"[Hinglish] Dictionary fallback failed: {e}")

    return text, 'passthrough'


# ─── Devanagari → Roman transliteration ──────────────────────────────────────

# Consonants map to base sound (WITHOUT inherent 'a')
_DEVA_CONSONANTS = {
    'क': 'k', 'ख': 'kh', 'ग': 'g', 'घ': 'gh', 'ङ': 'ng',
    'च': 'ch', 'छ': 'chh', 'ज': 'j', 'झ': 'jh', 'ञ': 'ny',
    'ट': 't', 'ठ': 'th', 'ड': 'd', 'ढ': 'dh', 'ण': 'n',
    'त': 't', 'थ': 'th', 'द': 'd', 'ध': 'dh', 'न': 'n',
    'प': 'p', 'फ': 'ph', 'ब': 'b', 'भ': 'bh', 'म': 'm',
    'य': 'y', 'र': 'r', 'ल': 'l', 'व': 'v', 'श': 'sh',
    'ष': 'sh', 'स': 's', 'ह': 'h',
    # Nukta variants
    'क़': 'q', 'ख़': 'kh', 'ग़': 'gh', 'ज़': 'z', 'फ़': 'f',
    'ड़': 'r', 'ढ़': 'rh',
}

# Independent vowels (at word start)
_DEVA_VOWELS = {
    'अ': 'a', 'आ': 'aa', 'इ': 'i', 'ई': 'ee', 'उ': 'u', 'ऊ': 'oo',
    'ए': 'e', 'ऐ': 'ai', 'ओ': 'o', 'औ': 'au', 'ऋ': 'ri',
}

# Vowel marks (matras) — attached to consonants
_DEVA_MATRAS = {
    'ा': 'aa', 'ि': 'i', 'ी': 'ee', 'ु': 'u', 'ू': 'oo',
    'े': 'e', 'ै': 'ai', 'ो': 'o', 'ौ': 'au', 'ृ': 'ri',
}

_HALANT = '्'

_DEVA_SPECIAL = {
    'ं': 'n', 'ँ': 'n', 'ः': 'h', '।': '.', '॥': '.',
}


def _is_devanagari_consonant(ch):
    return ch in _DEVA_CONSONANTS

def _is_devanagari_matra(ch):
    return ch in _DEVA_MATRAS


def _devanagari_to_roman(text):
    """Transliterate Devanagari script to Roman (Latin) script.

    Handles inherent vowel 'a' correctly:
    - Consonant + matra → consonant + matra sound (no inherent 'a')
    - Consonant + halant → just consonant (halant kills inherent vowel)
    - Consonant at word end → consonant only (modern Hindi drops word-final 'a')
    - Consonant + consonant → first consonant + 'a' (schwa between consonants)
    """
    if not text:
        return text

    result = []
    i = 0
    length = len(text)

    while i < length:
        char = text[i]

        # Check for two-char conjuncts (क्ष, त्र, ज्ञ)
        if i + 2 < length and text[i+1] == _HALANT:
            conjunct = text[i:i+3]
            conjunct_map = {'क्ष': 'ksh', 'त्र': 'tr', 'ज्ञ': 'gy'}
            if conjunct in conjunct_map:
                base = conjunct_map[conjunct]
                i += 3
                # Check what follows the conjunct
                if i < length and text[i] in _DEVA_MATRAS:
                    result.append(base + _DEVA_MATRAS[text[i]])
                    i += 1
                elif i < length and text[i] == _HALANT:
                    result.append(base)
                    i += 1
                elif i >= length or text[i] == ' ' or not (_is_devanagari_consonant(text[i]) or text[i] in _DEVA_VOWELS):
                    result.append(base)
                else:
                    result.append(base + 'a')
                continue

        # Independent vowel
        if char in _DEVA_VOWELS:
            result.append(_DEVA_VOWELS[char])
            i += 1
            continue

        # Consonant
        if _is_devanagari_consonant(char):
            base = _DEVA_CONSONANTS[char]
            i += 1

            if i < length:
                nxt = text[i]
                if nxt == _HALANT:
                    # Halant: suppress inherent vowel, just output consonant
                    result.append(base)
                    i += 1
                elif _is_devanagari_matra(nxt):
                    # Matra: replace inherent vowel
                    result.append(base + _DEVA_MATRAS[nxt])
                    i += 1
                elif nxt == ' ' or nxt in _DEVA_SPECIAL or not (_is_devanagari_consonant(nxt) or nxt in _DEVA_VOWELS):
                    # Word boundary or non-Devanagari: drop inherent 'a' (modern Hindi)
                    result.append(base)
                else:
                    # Followed by another consonant or vowel: add inherent 'a'
                    result.append(base + 'a')
            else:
                # End of string: drop inherent 'a'
                result.append(base)
            continue

        # Special marks
        if char in _DEVA_SPECIAL:
            result.append(_DEVA_SPECIAL[char])
            i += 1
            continue

        # ASCII, spaces, and everything else pass through
        result.append(char)
        i += 1

    return ''.join(result)


@app.route('/api/translate/hinglish', methods=['POST'])
def translate_hinglish_api():
    """Translate text to Hinglish (Hindi-English mix in Roman script).

    Accepts either a single text string or a full transcript with segments.
    """
    data = request.get_json() or {}
    model = data.get('model') or HINGLISH_MODEL

    # ── Single-text mode ─────────────────────────────────────────────
    text = (data.get('text') or '').strip()
    if text and 'segments' not in data:
        try:
            translated_text, provider = _translate_to_hinglish(text, model)
            return jsonify({
                'translated_text': translated_text,
                'target_language': 'hinglish',
                'source_language': 'en',
                'provider': provider
            })
        except Exception as e:
            return jsonify({'error': f'Hinglish translation failed: {str(e)}'}), 502

    # ── Batch / full-transcript mode (streaming NDJSON) ──────────────
    segments = data.get('segments')
    if not segments or not isinstance(segments, list) or len(segments) == 0:
        return jsonify({'error': 'Provide either "text" or "segments" array'}), 400

    def generate_stream():
        """Yield NDJSON lines: one per translated segment, plus a final summary."""
        total = len(segments)
        result_map = {}  # id -> translated text
        ollama_ok = check_ollama_available()

        # ── Phase 1: Try batch GLM4 call ─────────────────────────────
        # Send a progress event so the client knows we're starting
        yield json.dumps({'type': 'status', 'message': 'Sending transcript to GLM4...', 'phase': 'batch', 'done': 0, 'total': total}) + '\n'

        if ollama_ok:
            try:
                result_map = _hinglish_batch_via_ollama(segments, model)
                print(f"[Hinglish-batch] GLM4 returned {len(result_map)}/{total} segments")
            except Exception as e:
                print(f"[Hinglish-batch] Batch call failed: {e}")
                yield json.dumps({'type': 'status', 'message': f'Batch call failed, falling back per-segment...', 'phase': 'fallback'}) + '\n'

        # ── Phase 2: Stream each segment result to client ────────────
        translated_count = 0
        for idx, seg in enumerate(segments):
            sid = seg.get('id')
            original = (seg.get('text') or '').strip()

            # Check if batch already translated this segment
            if sid in result_map:
                translated_text = result_map[sid]
            else:
                # Per-segment fallback
                if not original:
                    translated_text = ''
                else:
                    try:
                        translated_text, _prov = _translate_to_hinglish(original, model)
                    except Exception:
                        translated_text = original

            is_translated = bool(translated_text and translated_text != original)
            if is_translated:
                translated_count += 1

            # Emit this segment's result
            yield json.dumps({
                'type': 'segment',
                'id': sid,
                'start': seg.get('start', 0),
                'end': seg.get('end', 0),
                'original': original,
                'text': translated_text,
                'done': idx + 1,
                'total': total,
            }) + '\n'

        # ── Final summary ────────────────────────────────────────────
        yield json.dumps({
            'type': 'done',
            'total': total,
            'translated': translated_count,
            'provider': 'glm4-batch' if ollama_ok else 'fallback',
            'model': model,
        }) + '\n'

    return Response(
        generate_stream(),
        mimetype='application/x-ndjson',
        headers={'X-Accel-Buffering': 'no', 'Cache-Control': 'no-cache'},
    )


@app.route('/api/ollama/status', methods=['GET'])
def ollama_status():
    """Check if Ollama is available and return available models"""
    available = check_ollama_available()
    models = get_ollama_models() if available else []
    
    return jsonify({
        'available': available,
        'models': models,
        'default_model': OLLAMA_MODEL,
        'url': OLLAMA_BASE_URL
    })


@app.route('/api/ollama/chat', methods=['POST'])
def ollama_chat():
    """Chat with Ollama about video transcription or document content"""
    data = request.get_json() or {}
    job_id = data.get('job_id')
    message = (data.get('message') or '').strip()
    model = data.get('model', OLLAMA_MODEL)
    document_text = (data.get('document_text') or '').strip()

    if not message:
        return jsonify({'error': 'No message provided'}), 400

    # Check if Ollama is available
    if not check_ollama_available():
        return jsonify({
            'error': 'Ollama is not available. Please make sure Ollama is running.',
            'hint': 'Start Ollama with: ollama serve'
        }), 503

    # 1. Try transcription job context first
    context = None
    context_type = None
    if job_id and job_id in transcription_jobs:
        job = transcription_jobs[job_id]
        if job['status'] == 'completed':
            context = format_transcription_for_context(job.get('result'))
            context_type = 'transcription'
    elif job_id:
        job = _restore_job_from_disk(job_id)
        if job and job.get('status') == 'completed':
            context = format_transcription_for_context(job.get('result'))
            context_type = 'transcription'

    # 2. Fall back to document text sent directly from the frontend
    if not context and document_text:
        context = document_text
        context_type = 'document'

    try:
        response = chat_with_ollama(message, context, model, context_type=context_type)
        return jsonify({
            'response': response,
            'model': model,
            'has_context': context is not None,
            'context_type': context_type,
        })
    except Exception as e:
        return jsonify({'error': f'Chat failed: {str(e)}'}), 502












@app.route('/')
def index():
    """Serve the main HTML file"""
    return send_from_directory('.', 'index.html')


@app.route('/<path:path>')
def static_files(path):
    """Serve static files"""
    return send_from_directory('.', path)


if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000, threaded=True)
