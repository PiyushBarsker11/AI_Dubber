"""
Integration between database and RAG vector store.
Stores dubbing results in both SQL database and vector database.
"""
from typing import List, Dict, Optional
from pathlib import Path
from storage.database import DubbingDatabase
from rag.vector_store import VectorStore
from config import settings


class RAGStorage:
    """Manages storage in both SQL database and vector store."""
    
    def __init__(self, db: Optional[DubbingDatabase] = None, vector_store: Optional[VectorStore] = None):
        """
        Initialize RAG storage.
        
        Args:
            db: Optional DubbingDatabase instance
            vector_store: Optional VectorStore instance
        """
        self.db = db or DubbingDatabase()
        self.vector_store = vector_store or VectorStore()
    
    def store_dubbing_result(
        self,
        video_id: str,
        segments: List[Dict],
        source_language: str,
        target_language: str,
        video_metadata: Optional[Dict] = None
    ):
        """
        Store complete dubbing result in both databases.
        
        Args:
            video_id: Video identifier
            segments: List of segment dicts with translation data
            source_language: Source language code
            target_language: Target language code
            video_metadata: Optional video metadata dict
        """
        # Store in SQL database
        if video_metadata:
            self.db.create_video_record(
                video_id=video_id,
                source_url=video_metadata.get('source_url'),
                local_path=video_metadata.get('local_path'),
                duration=video_metadata.get('duration'),
                source_language=source_language,
                target_language=target_language,
                output_path=video_metadata.get('output_path')
            )
        
        # Store segments in SQL database and vector store
        for i, segment in enumerate(segments):
            # SQL database
            self.db.create_segment_record(
                video_id=video_id,
                segment_index=i,
                start_time=segment.get('start', 0),
                end_time=segment.get('end', 0),
                original_text=segment.get('text', ''),
                translated_text=segment.get('translated_text', ''),
                audio_path=segment.get('audio_path')
            )
            
            # Vector store (for RAG retrieval)
            self.vector_store.add_dubbing_result(
                original_text=segment.get('text', ''),
                translated_text=segment.get('translated_text', ''),
                source_language=source_language,
                target_language=target_language,
                video_id=video_id,
                segment_id=i,
                metadata={
                    'start_time': segment.get('start', 0),
                    'end_time': segment.get('end', 0)
                }
            )
    
    def retrieve_similar_translations(
        self,
        query_text: str,
        source_language: str,
        target_language: str,
        top_k: Optional[int] = None
    ) -> List[Dict]:
        """
        Retrieve similar translations from vector store.
        
        Args:
            query_text: Text to search for
            source_language: Source language
            target_language: Target language
            top_k: Number of results
            
        Returns:
            List of similar translation results
        """
        return self.vector_store.search_similar(
            query_text=query_text,
            top_k=top_k,
            source_language=source_language,
            target_language=target_language
        )
    
    def get_video_history(self, video_id: str) -> Dict:
        """
        Get complete dubbing history for a video.
        
        Args:
            video_id: Video identifier
            
        Returns:
            Dictionary with video and segments data
        """
        video = self.db.get_video(video_id)
        if not video:
            return None
        
        segments = self.db.get_video_segments(video_id)
        
        return {
            'video': {
                'id': video.id,
                'source_url': video.source_url,
                'local_path': video.local_path,
                'duration': video.duration,
                'source_language': video.source_language,
                'target_language': video.target_language,
                'output_path': video.output_path,
                'created_at': video.created_at.isoformat() if video.created_at else None
            },
            'segments': [
                {
                    'index': seg.segment_index,
                    'start_time': seg.start_time,
                    'end_time': seg.end_time,
                    'original_text': seg.original_text,
                    'translated_text': seg.translated_text,
                    'audio_path': seg.audio_path
                }
                for seg in segments
            ]
        }
    
    def delete_video_data(self, video_id: str):
        """
        Delete all data for a video from both databases.
        
        Args:
            video_id: Video identifier
        """
        # Delete from vector store
        self.vector_store.delete_by_video_id(video_id)
        
        # Delete from SQL database
        self.db.delete_video(video_id)
