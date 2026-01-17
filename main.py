"""
Main application for AI Dubbing System with RAG.
Orchestrates the complete dubbing pipeline.
"""
import argparse
import sys
from pathlib import Path
from typing import Optional
import uuid
from datetime import datetime

from ingestion.video_processor import VideoProcessor
from transcription.transcriber import Transcriber
from translation.translator import Translator
from voice_cloning.cloner import VoiceCloner
from assembly.video_builder import VideoBuilder
from storage.rag_storage import RAGStorage
from config import settings


class AIDubber:
    """Main orchestrator for AI dubbing pipeline."""
    
    def __init__(self):
        """Initialize AI Dubber with all components."""
        self.video_processor = VideoProcessor()
        self.transcriber = Transcriber()
        self.translator = Translator()
        self.voice_cloner = VoiceCloner()
        self.video_builder = VideoBuilder()
        self.storage = RAGStorage()
    
    def dub_video(
        self,
        video_source: str,
        target_language: str,
        source_language: Optional[str] = None,
        output_path: Optional[Path] = None
    ) -> Path:
        """
        Complete dubbing pipeline for a video.
        
        Args:
            video_source: YouTube URL or local file path
            target_language: Target language code (e.g., 'es', 'fr', 'de')
            source_language: Optional source language code (auto-detect if None)
            output_path: Optional output path for dubbed video
            
        Returns:
            Path to final dubbed video
        """
        print(f"Starting dubbing process for: {video_source}")
        print(f"Target language: {target_language}")
        
        # Generate unique video ID
        video_id = str(uuid.uuid4())
        
        try:
            # Step 1: Process video and extract audio
            print("\n[1/8] Processing video and extracting audio...")
            video_path, audio_path, video_metadata = self.video_processor.process_video(video_source)
            print(f"✓ Video processed: {video_path}")
            print(f"✓ Audio extracted: {audio_path}")
            
            # Step 2: Transcribe audio
            print("\n[2/8] Transcribing audio...")
            transcription_result = self.transcriber.transcribe(
                audio_path=audio_path,
                language=source_language
            )
            detected_language = transcription_result['language']
            segments = transcription_result['segments']
            print(f"✓ Transcription complete. Detected language: {detected_language}")
            print(f"✓ Found {len(segments)} segments")
            
            # Update source language if auto-detected
            if source_language is None:
                source_language = detected_language
            
            # Step 3: Translate segments with RAG context
            print("\n[3/8] Translating segments with RAG context...")
            translated_segments = self.translator.translate_segments(
                segments=segments,
                source_language=self._get_language_name(source_language),
                target_language=self._get_language_name(target_language)
            )
            print(f"✓ Translation complete for {len(translated_segments)} segments")
            
            # Step 4: Clone voice from original audio
            print("\n[4/8] Cloning voice from original audio...")
            voice_id = self.voice_cloner.clone_voice_from_audio(
                audio_path=audio_path,
                voice_name=f"voice_{video_id}"
            )
            print(f"✓ Voice cloned: {voice_id}")
            
            # Step 5: Generate speech for each segment
            print("\n[5/8] Generating speech for translated segments...")
            audio_segments = []
            for i, segment in enumerate(translated_segments):
                print(f"  Generating segment {i+1}/{len(translated_segments)}...")
                segment_audio = self.voice_cloner.generate_speech(
                    text=segment['translated_text'],
                    voice_id=voice_id,
                    language=target_language,
                    output_path=settings.temp_dir / f"segment_{i}_{video_id}.wav"
                )
                audio_segments.append(segment_audio)
                segment['audio_path'] = str(segment_audio)
            print(f"✓ Generated {len(audio_segments)} audio segments")
            
            # Step 6: Combine audio segments
            print("\n[6/8] Combining audio segments...")
            combined_audio = self.video_builder.combine_audio_segments(
                audio_segments=audio_segments,
                output_path=settings.temp_dir / f"combined_{video_id}.wav"
            )
            print(f"✓ Audio combined: {combined_audio}")
            
            # Step 7: Assemble final video
            print("\n[7/8] Assembling final dubbed video...")
            if output_path is None:
                output_path = settings.output_dir / f"{video_path.stem}_dubbed_{target_language}.mp4"
            
            final_video = self.video_builder.replace_audio_track(
                video_path=video_path,
                audio_path=combined_audio,
                output_path=output_path
            )
            print(f"✓ Final video created: {final_video}")
            
            # Step 8: Store results in database and RAG
            print("\n[8/8] Storing results in database and RAG...")
            video_metadata_dict = {
                'source_url': video_source if self.video_processor.is_youtube_url(video_source) else None,
                'local_path': str(video_path),
                'duration': video_metadata.get('duration'),
                'output_path': str(final_video)
            }
            
            self.storage.store_dubbing_result(
                video_id=video_id,
                segments=translated_segments,
                source_language=source_language,
                target_language=target_language,
                video_metadata=video_metadata_dict
            )
            print(f"✓ Results stored. Video ID: {video_id}")
            
            print(f"\n✓✓✓ Dubbing complete! Output: {final_video}")
            return final_video
            
        except Exception as e:
            print(f"\n✗ Error during dubbing: {str(e)}", file=sys.stderr)
            raise
    
    def _get_language_name(self, language_code: str) -> str:
        """Convert language code to full name."""
        language_map = {
            'en': 'English',
            'es': 'Spanish',
            'fr': 'French',
            'de': 'German',
            'it': 'Italian',
            'pt': 'Portuguese',
            'ru': 'Russian',
            'ja': 'Japanese',
            'ko': 'Korean',
            'zh': 'Chinese',
            'hi': 'Hindi',
            'ar': 'Arabic',
            'nl': 'Dutch',
            'pl': 'Polish',
            'tr': 'Turkish',
            'sv': 'Swedish',
            'da': 'Danish',
            'no': 'Norwegian',
            'fi': 'Finnish',
            'cs': 'Czech',
            'hu': 'Hungarian',
            'ro': 'Romanian',
            'el': 'Greek',
            'th': 'Thai',
            'vi': 'Vietnamese',
            'id': 'Indonesian',
            'ms': 'Malay',
            'he': 'Hebrew',
            'uk': 'Ukrainian',
            'ca': 'Catalan',
            'bg': 'Bulgarian',
            'hr': 'Croatian',
            'sk': 'Slovak',
            'sl': 'Slovenian',
            'sr': 'Serbian',
            'et': 'Estonian',
            'lv': 'Latvian',
            'lt': 'Lithuanian',
            'ga': 'Irish',
            'mt': 'Maltese',
            'is': 'Icelandic',
            'mk': 'Macedonian',
            'sq': 'Albanian',
            'be': 'Belarusian',
            'bs': 'Bosnian',
            'cy': 'Welsh',
            'eu': 'Basque',
            'gl': 'Galician',
            'lb': 'Luxembourgish',
            'mt': 'Maltese',
            'mk': 'Macedonian',
            'sq': 'Albanian',
        }
        return language_map.get(language_code.lower(), language_code.capitalize())


def main():
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        description="AI Dubbing System with RAG - Dub videos to different languages"
    )
    parser.add_argument(
        "video_source",
        type=str,
        help="YouTube URL or path to local video file"
    )
    parser.add_argument(
        "target_language",
        type=str,
        help="Target language code (e.g., 'es', 'fr', 'de')"
    )
    parser.add_argument(
        "--source-language",
        type=str,
        default=None,
        help="Source language code (auto-detect if not specified)"
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output path for dubbed video (default: output/<video_name>_dubbed_<lang>.mp4)"
    )
    
    args = parser.parse_args()
    
    # Validate target language
    valid_languages = [
        'en', 'es', 'fr', 'de', 'it', 'pt', 'ru', 'ja', 'ko', 'zh',
        'hi', 'ar', 'nl', 'pl', 'tr', 'sv', 'da', 'no', 'fi', 'cs',
        'hu', 'ro', 'el', 'th', 'vi', 'id', 'ms', 'he', 'uk', 'ca'
    ]
    
    if args.target_language.lower() not in valid_languages:
        print(f"Warning: {args.target_language} may not be fully supported. Continuing anyway...")
    
    # Initialize and run
    dubber = AIDubber()
    
    try:
        output_path = Path(args.output) if args.output else None
        result = dubber.dub_video(
            video_source=args.video_source,
            target_language=args.target_language,
            source_language=args.source_language,
            output_path=output_path
        )
        print(f"\nSuccess! Dubbed video saved to: {result}")
        sys.exit(0)
    except KeyboardInterrupt:
        print("\n\nProcess interrupted by user.")
        sys.exit(1)
    except Exception as e:
        print(f"\nError: {str(e)}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
