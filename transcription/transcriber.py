"""
Audio transcription module using OpenAI Whisper.
Generates timestamped transcripts from audio files.
"""
import whisper
from pathlib import Path
from typing import List, Dict, Optional
from config import settings


class Transcriber:
    """Handles audio transcription using Whisper."""
    
    def __init__(self, model_name: Optional[str] = None):
        """
        Initialize transcriber with Whisper model.
        
        Args:
            model_name: Whisper model name (tiny, base, small, medium, large)
        """
        self.model_name = model_name or settings.transcription_model
        self.model = None
        self._load_model()
    
    def _load_model(self):
        """Load Whisper model."""
        try:
            self.model = whisper.load_model(self.model_name)
        except Exception as e:
            raise Exception(f"Failed to load Whisper model '{self.model_name}': {str(e)}")
    
    def transcribe(
        self,
        audio_path: Path,
        language: Optional[str] = None,
        task: str = "transcribe"
    ) -> Dict:
        """
        Transcribe audio file to text with timestamps.
        
        Args:
            audio_path: Path to audio file
            language: Optional language code (e.g., 'en', 'es', 'fr')
                     If None, will auto-detect
            task: 'transcribe' or 'translate'
            
        Returns:
            Dictionary with transcription results:
            {
                'text': full transcript text,
                'language': detected language,
                'segments': [
                    {
                        'id': segment_id,
                        'start': start_time,
                        'end': end_time,
                        'text': segment_text
                    },
                    ...
                ]
            }
        """
        if not audio_path.exists():
            raise FileNotFoundError(f"Audio file not found: {audio_path}")
        
        try:
            # Transcribe with word-level timestamps
            result = self.model.transcribe(
                str(audio_path),
                language=language,
                task=task,
                word_timestamps=True
            )
            
            # Format segments
            formatted_segments = []
            for i, segment in enumerate(result.get('segments', [])):
                formatted_segments.append({
                    'id': i,
                    'start': segment['start'],
                    'end': segment['end'],
                    'text': segment['text'].strip(),
                    'words': segment.get('words', [])
                })
            
            return {
                'text': result['text'].strip(),
                'language': result.get('language', 'unknown'),
                'segments': formatted_segments
            }
        except Exception as e:
            raise Exception(f"Transcription failed: {str(e)}")
    
    def get_segments_text(self, transcription_result: Dict) -> List[str]:
        """
        Extract just the text from segments.
        
        Args:
            transcription_result: Result from transcribe() method
            
        Returns:
            List of segment texts
        """
        return [seg['text'] for seg in transcription_result['segments']]
    
    def get_segments_with_timestamps(self, transcription_result: Dict) -> List[Dict]:
        """
        Get segments with timestamps.
        
        Args:
            transcription_result: Result from transcribe() method
            
        Returns:
            List of segment dictionaries with id, start, end, text
        """
        return transcription_result['segments']
