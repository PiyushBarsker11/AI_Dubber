"""
Configuration settings for AI Dubbing System.
Loads from environment variables using .env file.
"""
import os
from pathlib import Path
from typing import Optional
try:
    from pydantic_settings import BaseSettings
except ImportError:
    # Fallback for older pydantic versions
    from pydantic import BaseSettings
from pydantic import Field
from dotenv import load_dotenv

load_dotenv()


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""
    
    # API Keys
    openai_api_key: Optional[str] = Field(default=None, env="OPENAI_API_KEY")
    anthropic_api_key: Optional[str] = Field(default=None, env="ANTHROPIC_API_KEY")
    elevenlabs_api_key: Optional[str] = Field(default=None, env="ELEVENLABS_API_KEY")
    
    # Model Configurations
    transcription_model: str = Field(default="base", env="TRANSCRIPTION_MODEL")  # tiny, base, small, medium, large
    translation_model: str = Field(default="gpt-4", env="TRANSLATION_MODEL")  # gpt-4, gpt-3.5-turbo, claude-3-opus
    embedding_model: str = Field(default="sentence-transformers/all-MiniLM-L6-v2", env="EMBEDDING_MODEL")
    
    # Path Settings
    project_root: Path = Path(__file__).parent
    input_dir: Path = Field(default=project_root / "input", env="INPUT_DIR")
    output_dir: Path = Field(default=project_root / "output", env="OUTPUT_DIR")
    temp_dir: Path = Field(default=project_root / "temp", env="TEMP_DIR")
    db_path: Path = Field(default=project_root / "data" / "dubbing.db", env="DB_PATH")
    vector_db_path: Path = Field(default=project_root / "data" / "vector_db", env="VECTOR_DB_PATH")
    
    # RAG Parameters
    rag_top_k: int = Field(default=5, env="RAG_TOP_K")
    rag_similarity_threshold: float = Field(default=0.7, env="RAG_SIMILARITY_THRESHOLD")
    
    # Processing Settings
    max_video_duration: int = Field(default=3600, env="MAX_VIDEO_DURATION")  # seconds
    audio_sample_rate: int = Field(default=44100, env="AUDIO_SAMPLE_RATE")
    
    # Voice Cloning Settings
    voice_cloning_provider: str = Field(default="elevenlabs", env="VOICE_CLONING_PROVIDER")  # elevenlabs, coqui
    voice_stability: float = Field(default=0.5, env="VOICE_STABILITY")
    voice_similarity_boost: float = Field(default=0.75, env="VOICE_SIMILARITY_BOOST")
    
    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        case_sensitive = False


# Global settings instance
settings = Settings()

# Create necessary directories
settings.input_dir.mkdir(parents=True, exist_ok=True)
settings.output_dir.mkdir(parents=True, exist_ok=True)
settings.temp_dir.mkdir(parents=True, exist_ok=True)
settings.db_path.parent.mkdir(parents=True, exist_ok=True)
settings.vector_db_path.parent.mkdir(parents=True, exist_ok=True)
