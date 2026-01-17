"""
Video assembly module for combining dubbed audio with original video.
"""
from pathlib import Path
from typing import List, Optional
from moviepy.editor import VideoFileClip, AudioFileClip, concatenate_audioclips
from pydub import AudioSegment
import numpy as np
from config import settings


class VideoBuilder:
    """Handles video assembly with dubbed audio."""
    
    def __init__(self):
        """Initialize video builder."""
        pass
    
    def combine_audio_segments(
        self,
        audio_segments: List[Path],
        output_path: Optional[Path] = None,
        sample_rate: int = 44100
    ) -> Path:
        """
        Combine multiple audio segments into a single audio file.
        
        Args:
            audio_segments: List of paths to audio segment files
            output_path: Optional output path for combined audio
            sample_rate: Audio sample rate
            
        Returns:
            Path to combined audio file
        """
        if not audio_segments:
            raise ValueError("No audio segments provided")
        
        if output_path is None:
            output_path = settings.temp_dir / "combined_audio.wav"
        
        try:
            # Load all audio segments
            audio_clips = []
            for segment_path in audio_segments:
                if segment_path.exists():
                    clip = AudioFileClip(str(segment_path))
                    audio_clips.append(clip)
            
            if not audio_clips:
                raise ValueError("No valid audio segments found")
            
            # Concatenate audio clips
            final_audio = concatenate_audioclips(audio_clips)
            
            # Write combined audio
            final_audio.write_audiofile(
                str(output_path),
                fps=sample_rate,
                codec='pcm_s16le',
                verbose=False,
                logger=None
            )
            
            # Close clips
            for clip in audio_clips:
                clip.close()
            final_audio.close()
            
            return output_path
        except Exception as e:
            raise Exception(f"Failed to combine audio segments: {str(e)}")
    
    def replace_audio_track(
        self,
        video_path: Path,
        audio_path: Path,
        output_path: Optional[Path] = None
    ) -> Path:
        """
        Replace audio track in video with new audio.
        
        Args:
            video_path: Path to original video file
            audio_path: Path to new audio file
            output_path: Optional output path for final video
            
        Returns:
            Path to final dubbed video
        """
        if not video_path.exists():
            raise FileNotFoundError(f"Video file not found: {video_path}")
        if not audio_path.exists():
            raise FileNotFoundError(f"Audio file not found: {audio_path}")
        
        if output_path is None:
            output_path = settings.output_dir / f"{video_path.stem}_dubbed.mp4"
        
        try:
            # Load video and audio
            video = VideoFileClip(str(video_path))
            audio = AudioFileClip(str(audio_path))
            
            # Ensure audio duration matches video (pad or trim if needed)
            if audio.duration < video.duration:
                # Pad audio with silence
                from moviepy.audio.AudioClip import CompositeAudioClip
                from moviepy.audio.fx import all as afx
                silence = audio.subclip(0, 0).set_duration(video.duration - audio.duration)
                audio = CompositeAudioClip([audio, silence.set_start(audio.duration)])
            elif audio.duration > video.duration:
                # Trim audio to video duration
                audio = audio.subclip(0, video.duration)
            
            # Set audio to video
            final_video = video.set_audio(audio)
            
            # Write final video
            final_video.write_videofile(
                str(output_path),
                codec='libx264',
                audio_codec='aac',
                temp_audiofile=str(settings.temp_dir / "temp_audio.m4a"),
                remove_temp=True,
                verbose=False,
                logger=None
            )
            
            # Close clips
            audio.close()
            video.close()
            final_video.close()
            
            return output_path
        except Exception as e:
            raise Exception(f"Failed to replace audio track: {str(e)}")
    
    def build_dubbed_video(
        self,
        video_path: Path,
        audio_segments: List[Path],
        output_path: Optional[Path] = None
    ) -> Path:
        """
        Build complete dubbed video from video and audio segments.
        
        Args:
            video_path: Path to original video
            audio_segments: List of paths to audio segment files
            output_path: Optional output path for final video
            
        Returns:
            Path to final dubbed video
        """
        # First combine audio segments
        combined_audio = self.combine_audio_segments(audio_segments)
        
        # Then replace audio in video
        final_video = self.replace_audio_track(video_path, combined_audio, output_path)
        
        return final_video
    
    def adjust_audio_timing(
        self,
        audio_path: Path,
        target_duration: float,
        output_path: Optional[Path] = None
    ) -> Path:
        """
        Adjust audio timing to match target duration (for lip-sync).
        
        Args:
            audio_path: Path to audio file
            target_duration: Target duration in seconds
            output_path: Optional output path
            
        Returns:
            Path to adjusted audio file
        """
        if output_path is None:
            output_path = settings.temp_dir / f"{audio_path.stem}_adjusted.wav"
        
        try:
            audio = AudioFileClip(str(audio_path))
            current_duration = audio.duration
            
            if abs(current_duration - target_duration) < 0.1:
                # Close enough, just copy
                audio.write_audiofile(
                    str(output_path),
                    fps=settings.audio_sample_rate,
                    verbose=False,
                    logger=None
                )
                audio.close()
                return output_path
            
            # Speed up or slow down audio
            speed_factor = current_duration / target_duration
            adjusted_audio = audio.fx(lambda clip: clip.set_fps(clip.fps * speed_factor).set_duration(target_duration))
            
            adjusted_audio.write_audiofile(
                str(output_path),
                fps=settings.audio_sample_rate,
                verbose=False,
                logger=None
            )
            
            audio.close()
            adjusted_audio.close()
            
            return output_path
        except Exception as e:
            raise Exception(f"Failed to adjust audio timing: {str(e)}")
