"""
Translation module with RAG-enhanced context-aware translation.
Uses LLM (OpenAI GPT or Claude) for high-quality translations.
"""
from typing import List, Dict, Optional
from rag.retriever import RAGRetriever
from config import settings


class Translator:
    """Handles context-aware translation using LLM with RAG."""
    
    def __init__(self, model_name: Optional[str] = None, rag_retriever: Optional[RAGRetriever] = None):
        """
        Initialize translator.
        
        Args:
            model_name: LLM model name (gpt-4, gpt-3.5-turbo, claude-3-opus)
            rag_retriever: Optional RAGRetriever instance
        """
        self.model_name = model_name or settings.translation_model
        self.rag_retriever = rag_retriever or RAGRetriever()
        self.client = None
        self._init_client()
    
    def _init_client(self):
        """Initialize LLM client based on model."""
        if "gpt" in self.model_name.lower() or "openai" in self.model_name.lower():
            try:
                import openai
                if not settings.openai_api_key:
                    raise ValueError("OPENAI_API_KEY not set")
                self.client_type = "openai"
                self.client = openai.OpenAI(api_key=settings.openai_api_key)
            except ImportError:
                raise ImportError("openai package not installed")
        elif "claude" in self.model_name.lower() or "anthropic" in self.model_name.lower():
            try:
                import anthropic
                if not settings.anthropic_api_key:
                    raise ValueError("ANTHROPIC_API_KEY not set")
                self.client_type = "anthropic"
                self.client = anthropic.Anthropic(api_key=settings.anthropic_api_key)
            except ImportError:
                raise ImportError("anthropic package not installed")
        else:
            raise ValueError(f"Unsupported model: {self.model_name}")
    
    def translate_segment(
        self,
        text: str,
        source_language: str,
        target_language: str,
        context: Optional[List[Dict]] = None
    ) -> str:
        """
        Translate a single text segment with RAG context.
        
        Args:
            text: Text to translate
            source_language: Source language name (e.g., "English")
            target_language: Target language name (e.g., "Spanish")
            context: Optional list of context dictionaries from RAG
            
        Returns:
            Translated text
        """
        # Retrieve RAG context if not provided
        if context is None:
            rag_results = self.rag_retriever.retrieve_context(
                query_text=text,
                source_language=source_language,
                target_language=target_language
            )
            context = rag_results
        
        # Format context for prompt
        context_str = self.rag_retriever.format_context_for_llm(context) if context else ""
        
        # Build prompt
        prompt = self._build_translation_prompt(
            text=text,
            source_language=source_language,
            target_language=target_language,
            context=context_str
        )
        
        # Call LLM
        translated_text = self._call_llm(prompt)
        
        return translated_text.strip()
    
    def translate_segments(
        self,
        segments: List[Dict],
        source_language: str,
        target_language: str
    ) -> List[Dict]:
        """
        Translate multiple segments with context.
        
        Args:
            segments: List of segment dicts with 'text', 'start', 'end', 'id'
            source_language: Source language name
            target_language: Target language name
            
        Returns:
            List of translated segments with 'translated_text' added
        """
        translated_segments = []
        
        for segment in segments:
            text = segment['text']
            
            # Translate with context
            translated_text = self.translate_segment(
                text=text,
                source_language=source_language,
                target_language=target_language
            )
            
            # Add translation to segment
            translated_segment = segment.copy()
            translated_segment['translated_text'] = translated_text
            translated_segments.append(translated_segment)
        
        return translated_segments
    
    def _build_translation_prompt(
        self,
        text: str,
        source_language: str,
        target_language: str,
        context: str
    ) -> str:
        """Build translation prompt for LLM."""
        prompt = f"""You are a professional translator. Translate the following text from {source_language} to {target_language}.

{context if context else "No previous context available."}

Instructions:
- Maintain the original meaning and tone
- Keep the translation natural and fluent in {target_language}
- Preserve any technical terms or proper nouns when appropriate
- If context is provided, use similar terminology and style from previous translations
- Do not add explanations or notes, only provide the translation

Text to translate:
{text}

Translation:"""
        return prompt
    
    def _call_llm(self, prompt: str) -> str:
        """Call LLM API and return response."""
        if self.client_type == "openai":
            try:
                response = self.client.chat.completions.create(
                    model=self.model_name,
                    messages=[
                        {"role": "system", "content": "You are a professional translator."},
                        {"role": "user", "content": prompt}
                    ],
                    temperature=0.3,
                    max_tokens=1000
                )
                return response.choices[0].message.content
            except Exception as e:
                raise Exception(f"OpenAI API error: {str(e)}")
        
        elif self.client_type == "anthropic":
            try:
                response = self.client.messages.create(
                    model=self.model_name,
                    max_tokens=1000,
                    temperature=0.3,
                    messages=[
                        {"role": "user", "content": prompt}
                    ]
                )
                return response.content[0].text
            except Exception as e:
                raise Exception(f"Anthropic API error: {str(e)}")
        
        else:
            raise ValueError(f"Unsupported client type: {self.client_type}")
