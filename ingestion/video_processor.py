"""
Video processing module for downloading and extracting audio from videos.
Supports YouTube links and local video files.
"""
import os
import re
from pathlib import Path
from typing import Optional, Tuple
import yt_dlp
from moviepy.editor import VideoFileClip
import ffmpeg
from config import settings


class VideoProcessor:
    """Handles video downloading and audio extraction."""
    
    def __init__(self):
        self.temp_dir = settings.temp_dir
        self.input_dir = settings.input_dir
        
    def is_youtube_url(self, url: str) -> bool:
        """Check if the provided URL is a YouTube link."""
        youtube_pattern = re.compile(
            r'(https?://)?(www\.)?(youtube|youtu|youtube-nocookie)\.(com|be)/'
            r'(watch\?v=|embed/|v/|.+\?v=)?([^&=%\?]{11})'
        )
        return bool(youtube_pattern.match(url))
    
    def download_youtube_video(self, url: str, output_path: Optional[Path] = None) -> Path:
        """
        Download video from YouTube URL.
        
        Args:
            url: YouTube video URL
            output_path: Optional output path for downloaded video
            
        Returns:
            Path to downloaded video file
        """
        if not self.is_youtube_url(url):
            raise ValueError(f"Invalid YouTube URL: {url}")
        
        if output_path is None:
            output_path = self.temp_dir / "downloaded_video.mp4"
        
        ydl_opts = {
            'format': 'bestvideo[ext=mp4]+bestaudio[ext=m4a]/best[ext=mp4]/best',
            'outtmpl': str(output_path.with_suffix('')),
            'merge_output_format': 'mp4',
            'quiet': False,
            'no_warnings': False,
        }
        
        try:
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                ydl.download([url])
                # yt-dlp may add extension, so find the actual file
                if output_path.exists():
                    return output_path
                # Try to find the downloaded file
                downloaded_files = list(self.temp_dir.glob("downloaded_video*"))
                if downloaded_files:
                    return downloaded_files[0]
                raise FileNotFoundError("Downloaded video file not found")
        except Exception as e:
            raise Exception(f"Failed to download YouTube video: {str(e)}")
    
    def extract_audio(self, video_path: Path, output_path: Optional[Path] = None) -> Path:
        """
        Extract audio track from video file.
        
        Args:
            video_path: Path to video file
            output_path: Optional output path for audio file
            
        Returns:
            Path to extracted audio file
        """
        if not video_path.exists():
            raise FileNotFoundError(f"Video file not found: {video_path}")
        
        if output_path is None:
            output_path = self.temp_dir / f"{video_path.stem}_audio.wav"
        
        try:
            # Use moviepy for audio extraction
            video = VideoFileClip(str(video_path))
            audio = video.audio
            
            # Write audio file
            audio.write_audiofile(
                str(output_path),
                fps=settings.audio_sample_rate,
                codec='pcm_s16le',
                verbose=False,
                logger=None
            )
            
            audio.close()
            video.close()
            
            return output_path
        except Exception as e:
            # Fallback to ffmpeg if moviepy fails
            try:
                (
                    ffmpeg
                    .input(str(video_path))
                    .output(
                        str(output_path),
                        acodec='pcm_s16le',
                        ac=1,
                        ar=settings.audio_sample_rate
                    )
                    .overwrite_output()
                    .run(quiet=True)
                )
                return output_path
            except Exception as ffmpeg_error:
                raise Exception(f"Failed to extract audio: {str(e)}, ffmpeg error: {str(ffmpeg_error)}")
    
    def get_video_metadata(self, video_path: Path) -> dict:
        """
        Extract metadata from video file.
        
        Args:
            video_path: Path to video file
            
        Returns:
            Dictionary with video metadata (duration, resolution, fps, etc.)
        """
        if not video_path.exists():
            raise FileNotFoundError(f"Video file not found: {video_path}")
        
        try:
            video = VideoFileClip(str(video_path))
            metadata = {
                'duration': video.duration,
                'fps': video.fps,
                'size': video.size,  # (width, height)
                'filename': video_path.name,
                'path': str(video_path)
            }
            video.close()
            return metadata
        except Exception as e:
            raise Exception(f"Failed to extract video metadata: {str(e)}")
    
    def process_video(self, source: str, output_audio_path: Optional[Path] = None) -> Tuple[Path, Path, dict]:
        """
        Process video from URL or local path.
        
        Args:
            source: YouTube URL or local file path
            output_audio_path: Optional output path for audio file
            
        Returns:
            Tuple of (video_path, audio_path, metadata)
        """
        video_path = None
        
        # Check if it's a YouTube URL or local file
        if self.is_youtube_url(source):
            video_path = self.download_youtube_video(source)
        else:
            video_path = Path(source)
            if not video_path.exists():
                raise FileNotFoundError(f"Video file not found: {source}")
        
        # Extract audio
        audio_path = self.extract_audio(video_path, output_audio_path)
        
        # Get metadata
        metadata = self.get_video_metadata(video_path)
        
        return video_path, audio_path, metadata
