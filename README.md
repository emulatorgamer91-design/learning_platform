# Video Learning Platform

A comprehensive web-based learning platform with split-screen interface for video transcription and study.

## Features

### Core Features

- **Drag-and-Drop Video Upload**: Upload MP4, MOV, AVI, MKV, WebM video files
- **Auto-Transcription**: Automatic transcription using OpenAI Whisper AI
- **Split-Screen Layout**: Video player (60%) + Synchronized transcript panel (40%)

### Customization Options

- **Theme Presets**: Default, Dark Mode, Sepia, High Contrast
- **Text Color Control**: Color picker with HEX support
- **Font Size Adjustment**: Slider from 12px to 24px
- **Line Height Control**: Adjustable from 1.0 to 2.5
- **Auto-Save Preferences**: Settings saved to LocalStorage

### Learning Enhancements

- **Timestamp Sync**: Click any transcript segment to jump to that timestamp
- **Auto-Follow**: Transcript automatically scrolls to current video position
- **Highlight Segments**: Mark important sections for review
- **Study Notes**: Add annotations to specific transcript segments
- **Text Selection**: Select text and add notes to specific phrases
- **Search**: Find specific words or phrases in the transcript

### Export Options

- **TXT**: Plain text export
- **SRT**: Subtitle format for video players
- **VTT**: WebVTT subtitle format
- **JSON**: Full transcription data
- **PDF**: Formatted document with customizable styling

## Tech Stack

- **Backend**: Flask (Python) with OpenAI Whisper
- **Frontend**: React 18 + Tailwind CSS (CDN-based, no build step)
- **AI Transcription**: OpenAI Whisper models (tiny to large)
- **Storage**: LocalStorage for preferences, File system for uploads

## Installation

### Prerequisites

- Python 3.8+
- ffmpeg installed on your system
- Ollama installed on your system (Download from [ollama.com](https://ollama.com/))
- For GPU support: CUDA-compatible NVIDIA GPU

### Setup

1. Navigate to the learning platform directory:

```bash
cd learning_platform
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Start the application:

```bash
python start.py
```

Or directly with Flask:

```bash
python app.py
```

4. Open your browser to `http://localhost:5000`

## Usage

### Upload a Video

1. Click "Upload Video" button or drag and drop a video file
2. Select the transcription model size (bigger = more accurate but slower)
3. Wait for transcription to complete

### Navigate

- **Click transcript segments** to jump to that timestamp
- **Use video controls** to play/pause and seek
- **Search box** to find specific content

### Customize Display

1. Click the settings (⚙️) icon
2. Choose your preferred theme
3. Adjust font size and line height
4. Select custom text colors

### Take Notes

- Click the highlight (🖍️) button on any segment
- Click the note (📝) button to add study notes
- Notes are automatically saved

### Export

1. Click "Export" button
2. Choose your preferred format (TXT, SRT, VTT, JSON, PDF)
3. Configure export options
4. Download the file

## Transcription Models

| Model  | Speed   | Accuracy | VRAM Required |
| ------ | ------- | -------- | ------------- |
| tiny   | Fastest | Basic    | ~1 GB         |
| base   | Fast    | Good     | ~1 GB         |
| small  | Medium  | Better   | ~2 GB         |
| medium | Slow    | Great    | ~5 GB         |
| large  | Slowest | Best     | ~10 GB        |

## Project Structure

```
learning_platform/
├── app.py              # Flask backend API
├── start.py            # Startup script with browser launch
├── index.html          # Main React frontend (single file)
├── requirements.txt    # Python dependencies
├── uploads/            # Uploaded video files (auto-created)
├── transcripts/        # Saved transcriptions (auto-created)
└── README.md          # This file
```

## API Endpoints

- `POST /api/upload` - Upload video and start transcription
- `GET /api/status/<job_id>` - Check transcription status
- `GET /api/video/<job_id>` - Stream video file
- `GET /api/export/<job_id>/<format>` - Export transcript (txt, srt, vtt, json)
- `POST /api/pdf/<job_id>` - Export as PDF
- `GET/POST /api/notes/<job_id>` - Get/save notes and highlights
- `POST /api/translate` - Translate text to a target language (including Hindi)

## Browser Compatibility

- Chrome 80+
- Firefox 75+
- Safari 13.1+
- Edge 80+

## Troubleshooting

### Transcription is slow

- Use a smaller model (tiny or base)
- Ensure GPU is available for acceleration
- Close other applications

### Video won't play

- Check that the video format is supported
- Try converting to MP4 first

### Browser can't connect

- Make sure port 5000 is not in use
- Check firewall settings
- Try: `python app.py` and access `http://localhost:5000`

## License

MIT License - Feel free to use and modify!
