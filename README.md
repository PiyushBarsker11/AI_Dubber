# AI Dubbing System with RAG

An intelligent video dubbing system that uses Retrieval-Augmented Generation (RAG) to provide context-aware translations and voice cloning for multilingual video dubbing.

## Features

- **Video Processing**: Supports YouTube URLs and local video files
- **Speech-to-Text**: Automatic transcription using OpenAI Whisper
- **RAG-Enhanced Translation**: Context-aware translation using LLM with retrieval from previous dubbing results
- **Voice Cloning**: Clone original speaker's voice for natural-sounding dubs
- **Multi-language Support**: Support for 30+ languages
- **Persistent Learning**: Stores translation patterns in vector database for improved consistency

## Architecture

The system processes videos through a pipeline:
1. Video ingestion (YouTube or local files)
2. Audio extraction
3. Speech-to-text transcription
4. RAG retrieval of similar previous translations
5. Context-aware translation using LLM
6. Voice cloning from original audio
7. Text-to-speech generation
8. Video assembly with new audio track

## Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd "AI DUBBER"
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Install FFmpeg (required for video processing):
   - Windows: Download from https://ffmpeg.org/download.html
   - macOS: `brew install ffmpeg`
   - Linux: `sudo apt-get install ffmpeg`

4. Set up environment variables:
Create a `.env` file in the project root:
```env
# API Keys (at least one required)
OPENAI_API_KEY=your_openai_key
ANTHROPIC_API_KEY=your_anthropic_key
ELEVENLABS_API_KEY=your_elevenlabs_key

# Optional Configuration
TRANSCRIPTION_MODEL=base
TRANSLATION_MODEL=gpt-4
EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
VOICE_CLONING_PROVIDER=elevenlabs
RAG_TOP_K=5
RAG_SIMILARITY_THRESHOLD=0.7
```

## Usage

### Command Line Interface

Basic usage:
```bash
python main.py <video_source> <target_language>
```

Examples:
```bash
# Dub a YouTube video to Spanish
python main.py "https://www.youtube.com/watch?v=VIDEO_ID" es

# Dub a local video file to French
python main.py "path/to/video.mp4" fr

# Specify source language (optional, auto-detected if not provided)
python main.py "video.mp4" de --source-language en

# Specify output path
python main.py "video.mp4" es --output "output/dubbed_video.mp4"
```

### Supported Languages

Common languages supported:
- `en` - English
- `es` - Spanish
- `fr` - French
- `de` - German
- `it` - Italian
- `pt` - Portuguese
- `ru` - Russian
- `ja` - Japanese
- `ko` - Korean
- `zh` - Chinese
- `hi` - Hindi
- `ar` - Arabic
- And 20+ more languages

## Project Structure

```
AI DUBBER/
├── ingestion/          # Video processing and audio extraction
├── transcription/      # Speech-to-text transcription
├── rag/               # RAG system (vector store, retriever, embeddings)
├── translation/       # Context-aware translation
├── voice_cloning/     # Voice cloning and TTS
├── assembly/          # Video assembly
├── storage/           # Database and RAG storage
├── config.py          # Configuration settings
├── main.py            # Main application entry point
└── requirements.txt   # Python dependencies
```

## How RAG Works

The system uses RAG (Retrieval-Augmented Generation) to improve translation quality:

1. **Storage**: Each dubbing result is stored in a vector database with embeddings
2. **Retrieval**: When translating new content, similar previous translations are retrieved
3. **Context Injection**: Retrieved translations provide context to the LLM for consistent terminology and style
4. **Learning**: The system learns from each dubbing to improve future translations

## Configuration

Key configuration options in `config.py`:

- **Transcription Model**: `tiny`, `base`, `small`, `medium`, `large` (larger = more accurate, slower)
- **Translation Model**: `gpt-4`, `gpt-3.5-turbo`, `claude-3-opus`
- **Voice Cloning Provider**: `elevenlabs` or `coqui`
- **RAG Parameters**: Top-K retrieval count and similarity threshold

## Requirements

- Python 3.8+
- FFmpeg
- API keys for at least one service:
  - OpenAI (for transcription/translation)
  - Anthropic (alternative for translation)
  - ElevenLabs (for voice cloning)

## Limitations

- Processing time depends on video length and model sizes
- API costs can be significant for long videos
- Voice cloning quality depends on source audio quality
- Some languages may have limited TTS support

## Troubleshooting

**FFmpeg not found**: Ensure FFmpeg is installed and in your PATH

**API errors**: Check that API keys are correctly set in `.env` file

**Memory issues**: Use smaller transcription models (`tiny` or `base`) for long videos

**Voice cloning fails**: Ensure source audio is clear and at least 30 seconds long

## License

[Specify your license here]

## Contributing

[Contributing guidelines if applicable]
