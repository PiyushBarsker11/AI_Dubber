"""
Database module for storing dubbing metadata and history.
Uses SQLite for local storage.
"""
from pathlib import Path
from typing import Optional, List, Dict
from datetime import datetime
from sqlalchemy import create_engine, Column, String, Integer, Float, DateTime, Text, ForeignKey
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker, Session, relationship
from config import settings

Base = declarative_base()


class Video(Base):
    """Video metadata table."""
    __tablename__ = "videos"
    
    id = Column(String, primary_key=True)
    source_url = Column(String)
    local_path = Column(String)
    duration = Column(Float)
    source_language = Column(String)
    target_language = Column(String)
    created_at = Column(DateTime, default=datetime.utcnow)
    output_path = Column(String)
    
    # Relationships
    segments = relationship("Segment", back_populates="video", cascade="all, delete-orphan")


class Segment(Base):
    """Translation segment table."""
    __tablename__ = "segments"
    
    id = Column(Integer, primary_key=True, autoincrement=True)
    video_id = Column(String, ForeignKey("videos.id"))
    segment_index = Column(Integer)
    start_time = Column(Float)
    end_time = Column(Float)
    original_text = Column(Text)
    translated_text = Column(Text)
    audio_path = Column(String)
    
    # Relationships
    video = relationship("Video", back_populates="segments")


class DubbingDatabase:
    """Manages dubbing database operations."""
    
    def __init__(self, db_path: Optional[Path] = None):
        """
        Initialize database.
        
        Args:
            db_path: Optional path to database file
        """
        self.db_path = db_path or settings.db_path
        self.engine = create_engine(f"sqlite:///{self.db_path}", echo=False)
        self.SessionLocal = sessionmaker(bind=self.engine)
        self._init_database()
    
    def _init_database(self):
        """Initialize database tables."""
        Base.metadata.create_all(self.engine)
    
    def create_video_record(
        self,
        video_id: str,
        source_url: Optional[str] = None,
        local_path: Optional[str] = None,
        duration: Optional[float] = None,
        source_language: Optional[str] = None,
        target_language: Optional[str] = None,
        output_path: Optional[str] = None
    ) -> Video:
        """
        Create a new video record.
        
        Args:
            video_id: Unique video identifier
            source_url: Source URL (YouTube or file path)
            local_path: Local path to video file
            duration: Video duration in seconds
            source_language: Source language code
            target_language: Target language code
            output_path: Path to output dubbed video
            
        Returns:
            Video record
        """
        session = self.SessionLocal()
        try:
            video = Video(
                id=video_id,
                source_url=source_url,
                local_path=local_path,
                duration=duration,
                source_language=source_language,
                target_language=target_language,
                output_path=output_path
            )
            session.add(video)
            session.commit()
            session.refresh(video)
            return video
        except Exception as e:
            session.rollback()
            raise Exception(f"Failed to create video record: {str(e)}")
        finally:
            session.close()
    
    def get_video(self, video_id: str) -> Optional[Video]:
        """
        Get video record by ID.
        
        Args:
            video_id: Video identifier
            
        Returns:
            Video record or None
        """
        session = self.SessionLocal()
        try:
            return session.query(Video).filter(Video.id == video_id).first()
        finally:
            session.close()
    
    def create_segment_record(
        self,
        video_id: str,
        segment_index: int,
        start_time: float,
        end_time: float,
        original_text: str,
        translated_text: str,
        audio_path: Optional[str] = None
    ) -> Segment:
        """
        Create a new segment record.
        
        Args:
            video_id: Video identifier
            segment_index: Segment index in video
            start_time: Start time in seconds
            end_time: End time in seconds
            original_text: Original transcript text
            translated_text: Translated text
            audio_path: Optional path to segment audio file
            
        Returns:
            Segment record
        """
        session = self.SessionLocal()
        try:
            segment = Segment(
                video_id=video_id,
                segment_index=segment_index,
                start_time=start_time,
                end_time=end_time,
                original_text=original_text,
                translated_text=translated_text,
                audio_path=audio_path
            )
            session.add(segment)
            session.commit()
            session.refresh(segment)
            return segment
        except Exception as e:
            session.rollback()
            raise Exception(f"Failed to create segment record: {str(e)}")
        finally:
            session.close()
    
    def get_video_segments(self, video_id: str) -> List[Segment]:
        """
        Get all segments for a video.
        
        Args:
            video_id: Video identifier
            
        Returns:
            List of segment records
        """
        session = self.SessionLocal()
        try:
            return session.query(Segment).filter(Segment.video_id == video_id).order_by(Segment.segment_index).all()
        finally:
            session.close()
    
    def get_all_videos(self, limit: Optional[int] = None) -> List[Video]:
        """
        Get all video records.
        
        Args:
            limit: Optional limit on number of records
            
        Returns:
            List of video records
        """
        session = self.SessionLocal()
        try:
            query = session.query(Video).order_by(Video.created_at.desc())
            if limit:
                query = query.limit(limit)
            return query.all()
        finally:
            session.close()
    
    def update_video_output_path(self, video_id: str, output_path: str):
        """
        Update video output path.
        
        Args:
            video_id: Video identifier
            output_path: Path to output video
        """
        session = self.SessionLocal()
        try:
            video = session.query(Video).filter(Video.id == video_id).first()
            if video:
                video.output_path = output_path
                session.commit()
        except Exception as e:
            session.rollback()
            raise Exception(f"Failed to update video: {str(e)}")
        finally:
            session.close()
    
    def delete_video(self, video_id: str):
        """
        Delete video and all associated segments.
        
        Args:
            video_id: Video identifier
        """
        session = self.SessionLocal()
        try:
            video = session.query(Video).filter(Video.id == video_id).first()
            if video:
                session.delete(video)
                session.commit()
        except Exception as e:
            session.rollback()
            raise Exception(f"Failed to delete video: {str(e)}")
        finally:
            session.close()
