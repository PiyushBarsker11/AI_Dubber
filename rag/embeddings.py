"""
Text embedding generation for RAG system.
Supports OpenAI embeddings and sentence-transformers.
"""
from typing import List, Optional
import numpy as np
from config import settings


class EmbeddingGenerator:
    """Generates text embeddings for semantic search."""
    
    def __init__(self, model_name: Optional[str] = None):
        """
        Initialize embedding generator.
        
        Args:
            model_name: Model name for embeddings
        """
        self.model_name = model_name or settings.embedding_model
        self.model = None
        self.use_openai = False
        
        # Check if using OpenAI embeddings
        if self.model_name.startswith("text-embedding") or "openai" in self.model_name.lower():
            self.use_openai = True
            self._init_openai()
        else:
            self._init_sentence_transformers()
    
    def _init_openai(self):
        """Initialize OpenAI embeddings."""
        try:
            import openai
            if not settings.openai_api_key:
                raise ValueError("OPENAI_API_KEY not set in environment")
            self.client = openai.OpenAI(api_key=settings.openai_api_key)
        except ImportError:
            raise ImportError("openai package not installed")
    
    def _init_sentence_transformers(self):
        """Initialize sentence-transformers model."""
        try:
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer(self.model_name)
        except ImportError:
            raise ImportError("sentence-transformers package not installed")
        except Exception as e:
            raise Exception(f"Failed to load sentence-transformers model: {str(e)}")
    
    def generate_embeddings(self, texts: List[str]) -> np.ndarray:
        """
        Generate embeddings for a list of texts.
        
        Args:
            texts: List of text strings to embed
            
        Returns:
            Numpy array of embeddings (n_texts, embedding_dim)
        """
        if not texts:
            return np.array([])
        
        if self.use_openai:
            return self._generate_openai_embeddings(texts)
        else:
            return self._generate_sentence_transformer_embeddings(texts)
    
    def _generate_openai_embeddings(self, texts: List[str]) -> np.ndarray:
        """Generate embeddings using OpenAI API."""
        try:
            # Use text-embedding-3-small as default if model name is generic
            model = self.model_name if "text-embedding" in self.model_name else "text-embedding-3-small"
            
            response = self.client.embeddings.create(
                model=model,
                input=texts
            )
            
            embeddings = [item.embedding for item in response.data]
            return np.array(embeddings)
        except Exception as e:
            raise Exception(f"OpenAI embedding generation failed: {str(e)}")
    
    def _generate_sentence_transformer_embeddings(self, texts: List[str]) -> np.ndarray:
        """Generate embeddings using sentence-transformers."""
        try:
            embeddings = self.model.encode(
                texts,
                convert_to_numpy=True,
                show_progress_bar=False
            )
            return embeddings
        except Exception as e:
            raise Exception(f"Sentence-transformer embedding generation failed: {str(e)}")
    
    def generate_embedding(self, text: str) -> np.ndarray:
        """
        Generate embedding for a single text.
        
        Args:
            text: Text string to embed
            
        Returns:
            Numpy array of embedding (embedding_dim,)
        """
        embeddings = self.generate_embeddings([text])
        return embeddings[0]
