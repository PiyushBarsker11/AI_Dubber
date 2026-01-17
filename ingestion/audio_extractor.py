"""
Audio extraction utilities.
This module provides helper functions for audio processing.
"""
from pathlib import Path
from typing import Optional
from ingestion.video_processor import VideoProcessor


def extract_audio_from_video(video_path: Path, output_path: Optional[Path] = None) -> Path:
    """
    Convenience function to extract audio from a video file.
    
    Args:
        video_path: Path to video file
        output_path: Optional output path for audio file
        
    Returns:
        Path to extracted audio file
    """
    processor = VideoProcessor()
    return processor.extract_audio(video_path, output_path)
