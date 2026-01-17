"""
Vector database management for RAG system.
Uses ChromaDB for storing and querying embeddings.
"""
from pathlib import Path
from typing import List, Dict, Optional, Tuple
import chromadb
from chromadb.config import Settings as ChromaSettings
import numpy as np
from config import settings
from rag.embeddings import EmbeddingGenerator


class VectorStore:
    """Manages vector database for storing dubbing results."""
    
    def __init__(self, collection_name: str = "dubbing_results"):
        """
        Initialize vector store.
        
        Args:
            collection_name: Name of the ChromaDB collection
        """
        self.collection_name = collection_name
        self.embedding_generator = EmbeddingGenerator()
        self.client = None
        self.collection = None
        self._init_client()
    
    def _init_client(self):
        """Initialize ChromaDB client and collection."""
        try:
            # Use persistent storage
            self.client = chromadb.PersistentClient(
                path=str(settings.vector_db_path),
                settings=ChromaSettings(anonymized_telemetry=False)
            )
            
            # Get or create collection
            self.collection = self.client.get_or_create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"}
            )
        except Exception as e:
            raise Exception(f"Failed to initialize vector store: {str(e)}")
    
    def add_dubbing_result(
        self,
        original_text: str,
        translated_text: str,
        source_language: str,
        target_language: str,
        video_id: Optional[str] = None,
        segment_id: Optional[int] = None,
        metadata: Optional[Dict] = None
    ) -> str:
        """
        Add a dubbing result to the vector store.
        
        Args:
            original_text: Original transcript text
            translated_text: Translated text
            source_language: Source language code
            target_language: Target language code
            video_id: Optional video identifier
            segment_id: Optional segment identifier
            metadata: Optional additional metadata
            
        Returns:
            ID of the added document
        """
        # Generate embedding from original text
        embedding = self.embedding_generator.generate_embedding(original_text)
        
        # Prepare metadata
        doc_metadata = {
            'source_language': source_language,
            'target_language': target_language,
            'original_text': original_text,
            'translated_text': translated_text,
        }
        
        if video_id:
            doc_metadata['video_id'] = video_id
        if segment_id is not None:
            doc_metadata['segment_id'] = segment_id
        if metadata:
            doc_metadata.update(metadata)
        
        # Generate unique ID
        doc_id = f"{video_id}_{segment_id}" if video_id and segment_id is not None else f"doc_{len(self.collection.get()['ids'])}"
        
        # Add to collection
        self.collection.add(
            ids=[doc_id],
            embeddings=[embedding.tolist()],
            documents=[original_text],
            metadatas=[doc_metadata]
        )
        
        return doc_id
    
    def search_similar(
        self,
        query_text: str,
        top_k: Optional[int] = None,
        source_language: Optional[str] = None,
        target_language: Optional[str] = None,
        similarity_threshold: Optional[float] = None
    ) -> List[Dict]:
        """
        Search for similar dubbing results.
        
        Args:
            query_text: Text to search for
            top_k: Number of results to return
            source_language: Filter by source language
            target_language: Filter by target language
            similarity_threshold: Minimum similarity score (0-1)
            
        Returns:
            List of similar results with metadata:
            [
                {
                    'id': document_id,
                    'distance': similarity_distance,
                    'original_text': original_text,
                    'translated_text': translated_text,
                    'metadata': {...}
                },
                ...
            ]
        """
        top_k = top_k or settings.rag_top_k
        similarity_threshold = similarity_threshold or settings.rag_similarity_threshold
        
        # Generate query embedding
        query_embedding = self.embedding_generator.generate_embedding(query_text)
        
        # Build where clause for filtering
        where_clause = {}
        if source_language:
            where_clause['source_language'] = source_language
        if target_language:
            where_clause['target_language'] = target_language
        
        # Query collection
        results = self.collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=top_k,
            where=where_clause if where_clause else None
        )
        
        # Format results
        formatted_results = []
        if results['ids'] and len(results['ids'][0]) > 0:
            for i in range(len(results['ids'][0])):
                distance = results['distances'][0][i]
                # Convert distance to similarity (ChromaDB uses cosine distance)
                similarity = 1 - distance
                
                if similarity >= similarity_threshold:
                    formatted_results.append({
                        'id': results['ids'][0][i],
                        'distance': distance,
                        'similarity': similarity,
                        'original_text': results['documents'][0][i],
                        'translated_text': results['metadatas'][0][i].get('translated_text', ''),
                        'metadata': results['metadatas'][0][i]
                    })
        
        return formatted_results
    
    def get_all_results(self, limit: Optional[int] = None) -> List[Dict]:
        """
        Get all stored results (for debugging/testing).
        
        Args:
            limit: Maximum number of results to return
            
        Returns:
            List of all results
        """
        results = self.collection.get(limit=limit)
        
        formatted_results = []
        for i in range(len(results['ids'])):
            formatted_results.append({
                'id': results['ids'][i],
                'original_text': results['documents'][i],
                'translated_text': results['metadatas'][i].get('translated_text', ''),
                'metadata': results['metadatas'][i]
            })
        
        return formatted_results
    
    def delete_by_video_id(self, video_id: str):
        """
        Delete all results for a specific video.
        
        Args:
            video_id: Video identifier
        """
        # Get all documents with this video_id
        results = self.collection.get(
            where={'video_id': video_id}
        )
        
        if results['ids']:
            self.collection.delete(ids=results['ids'])
