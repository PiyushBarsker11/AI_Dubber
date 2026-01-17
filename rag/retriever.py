"""
RAG retriever for fetching relevant context from previous dubbing results.
"""
from typing import List, Dict, Optional
from rag.vector_store import VectorStore
from config import settings


class RAGRetriever:
    """Retrieves relevant context from previous dubbing results."""
    
    def __init__(self, vector_store: Optional[VectorStore] = None):
        """
        Initialize RAG retriever.
        
        Args:
            vector_store: Optional VectorStore instance (creates new if None)
        """
        self.vector_store = vector_store or VectorStore()
    
    def retrieve_context(
        self,
        query_text: str,
        source_language: str,
        target_language: str,
        top_k: Optional[int] = None
    ) -> List[Dict]:
        """
        Retrieve relevant context for translation.
        
        Args:
            query_text: Text segment to translate
            source_language: Source language code
            target_language: Target language code
            top_k: Number of similar results to retrieve
            
        Returns:
            List of similar previous translations with context
        """
        top_k = top_k or settings.rag_top_k
        
        # Search for similar segments
        similar_results = self.vector_store.search_similar(
            query_text=query_text,
            top_k=top_k,
            source_language=source_language,
            target_language=target_language
        )
        
        return similar_results
    
    def format_context_for_llm(self, retrieved_results: List[Dict]) -> str:
        """
        Format retrieved context for LLM prompt.
        
        Args:
            retrieved_results: Results from retrieve_context()
            
        Returns:
            Formatted context string for LLM
        """
        if not retrieved_results:
            return ""
        
        context_parts = ["Previous similar translations:"]
        for i, result in enumerate(retrieved_results, 1):
            context_parts.append(
                f"{i}. Original: {result['original_text']}\n   Translated: {result['translated_text']}"
            )
        
        return "\n".join(context_parts)
    
    def get_terminology_context(
        self,
        query_text: str,
        target_language: str,
        top_k: int = 3
    ) -> Dict[str, str]:
        """
        Extract terminology patterns from previous translations.
        
        Args:
            query_text: Text to analyze
            target_language: Target language
            top_k: Number of results to analyze
            
        Returns:
            Dictionary of potential terminology mappings
        """
        # Search across all source languages by passing None
        results = self.vector_store.search_similar(
            query_text=query_text,
            top_k=top_k,
            source_language=None,  # Search across all source languages
            target_language=target_language
        )
        
        # Extract common terminology patterns
        terminology = {}
        for result in results:
            # Simple extraction - can be enhanced with NLP
            orig_words = result['original_text'].lower().split()
            trans_words = result['translated_text'].lower().split()
            
            # Store potential mappings (simplified)
            if len(orig_words) == len(trans_words) == 1:
                terminology[orig_words[0]] = trans_words[0]
        
        return terminology
