"""
Voice cloning module for generating speech in target language
with cloned voice characteristics.
"""
from pathlib import Path
from typing import Optional, List
import numpy as np
from config import settings


class VoiceCloner:
    """Handles voice cloning and TTS generation."""
    
    def __init__(self, provider: Optional[str] = None):
        """
        Initialize voice cloner.
        
        Args:
            provider: Voice cloning provider ('elevenlabs' or 'coqui')
        """
        self.provider = provider or settings.voice_cloning_provider
        self.client = None
        self._init_client()
    
    def _init_client(self):
        """Initialize voice cloning client."""
        if self.provider == "elevenlabs":
            self._init_elevenlabs()
        elif self.provider == "coqui":
            self._init_coqui()
        else:
            raise ValueError(f"Unsupported voice cloning provider: {self.provider}")
    
    def _init_elevenlabs(self):
        """Initialize ElevenLabs client."""
        try:
            from elevenlabs import ElevenLabs, VoiceSettings
            if not settings.elevenlabs_api_key:
                raise ValueError("ELEVENLABS_API_KEY not set")
            self.client = ElevenLabs(api_key=settings.elevenlabs_api_key)
            self.VoiceSettings = VoiceSettings
        except ImportError:
            raise ImportError("elevenlabs package not installed")
    
    def _init_coqui(self):
        """Initialize Coqui TTS client."""
        try:
            from TTS.api import TTS
            self.tts_model = TTS(model_name="tts_models/multilingual/multi-dataset/xtts_v2", gpu=False)
        except ImportError:
            raise ImportError("coqui-tts package not installed")
        except Exception as e:
            raise Exception(f"Failed to initialize Coqui TTS: {str(e)}")
    
    def clone_voice_from_audio(
        self,
        audio_path: Path,
        voice_name: Optional[str] = None
    ) -> str:
        """
        Clone voice from audio file and create a voice profile.
        
        Args:
            audio_path: Path to audio file with target voice
            voice_name: Optional name for the cloned voice
            
        Returns:
            Voice ID or name for use in TTS generation
        """
        if not audio_path.exists():
            raise FileNotFoundError(f"Audio file not found: {audio_path}")
        
        if self.provider == "elevenlabs":
            return self._clone_voice_elevenlabs(audio_path, voice_name)
        elif self.provider == "coqui":
            return self._clone_voice_coqui(audio_path, voice_name)
        else:
            raise ValueError(f"Unsupported provider: {self.provider}")
    
    def _clone_voice_elevenlabs(self, audio_path: Path, voice_name: Optional[str]) -> str:
        """Clone voice using ElevenLabs."""
        try:
            voice_name = voice_name or f"cloned_voice_{audio_path.stem}"
            
            # Read audio file
            with open(audio_path, "rb") as audio_file:
                # Create voice clone
                voice = self.client.clone(
                    name=voice_name,
                    files=[audio_file]
                )
            
            return voice.voice_id
        except Exception as e:
            raise Exception(f"ElevenLabs voice cloning failed: {str(e)}")
    
    def _clone_voice_coqui(self, audio_path: Path, voice_name: Optional[str]) -> str:
        """Clone voice using Coqui TTS (voice is embedded in model)."""
        # Coqui XTTS v2 doesn't require separate cloning step
        # The voice is extracted on-the-fly during TTS
        return str(audio_path)  # Return audio path as voice reference
    
    def generate_speech(
        self,
        text: str,
        voice_id: str,
        language: str,
        output_path: Optional[Path] = None
    ) -> Path:
        """
        Generate speech from text using cloned voice.
        
        Args:
            text: Text to convert to speech
            voice_id: Voice ID from clone_voice_from_audio()
            language: Target language code (e.g., 'en', 'es', 'fr')
            output_path: Optional output path for audio file
            
        Returns:
            Path to generated audio file
        """
        if output_path is None:
            from config import settings
            output_path = settings.temp_dir / f"tts_output_{hash(text)}.wav"
        
        if self.provider == "elevenlabs":
            return self._generate_speech_elevenlabs(text, voice_id, language, output_path)
        elif self.provider == "coqui":
            return self._generate_speech_coqui(text, voice_id, language, output_path)
        else:
            raise ValueError(f"Unsupported provider: {self.provider}")
    
    def _generate_speech_elevenlabs(
        self,
        text: str,
        voice_id: str,
        language: str,
        output_path: Path
    ) -> Path:
        """Generate speech using ElevenLabs."""
        try:
            voice_settings = self.VoiceSettings(
                stability=settings.voice_stability,
                similarity_boost=settings.voice_similarity_boost
            )
            
            audio = self.client.generate(
                text=text,
                voice=voice_id,
                model="eleven_multilingual_v2",
                voice_settings=voice_settings
            )
            
            # Save audio
            with open(output_path, "wb") as f:
                for chunk in audio:
                    f.write(chunk)
            
            return output_path
        except Exception as e:
            raise Exception(f"ElevenLabs TTS generation failed: {str(e)}")
    
    def _generate_speech_coqui(
        self,
        text: str,
        voice_id: str,  # This is the audio path for Coqui
        language: str,
        output_path: Path
    ) -> Path:
        """Generate speech using Coqui TTS."""
        try:
            # Coqui XTTS uses the audio file directly as voice reference
            self.tts_model.tts_to_file(
                text=text,
                file_path=str(output_path),
                speaker_wav=str(voice_id),  # Path to reference audio
                language=language
            )
            
            return output_path
        except Exception as e:
            raise Exception(f"Coqui TTS generation failed: {str(e)}")
    
    def generate_speech_for_segments(
        self,
        segments: List[Dict],
        voice_id: str,
        language: str,
        output_dir: Optional[Path] = None
    ) -> List[Path]:
        """
        Generate speech for multiple text segments.
        
        Args:
            segments: List of segment dicts with 'translated_text'
            voice_id: Voice ID from clone_voice_from_audio()
            language: Target language code
            output_dir: Optional output directory for audio files
            
        Returns:
            List of paths to generated audio files
        """
        if output_dir is None:
            from config import settings
            output_dir = settings.temp_dir / "tts_segments"
        output_dir.mkdir(parents=True, exist_ok=True)
        
        audio_files = []
        for i, segment in enumerate(segments):
            text = segment.get('translated_text', segment.get('text', ''))
            if not text:
                continue
            
            output_path = output_dir / f"segment_{i}.wav"
            audio_path = self.generate_speech(
                text=text,
                voice_id=voice_id,
                language=language,
                output_path=output_path
            )
            audio_files.append(audio_path)
        
        return audio_files
