
## Installation Requirements


"""bash
pip install faster-whisper pyaudio louis-python nltk spacy num2words
python -m spacy download en_core_web_sm
"""

import os
import wave
import pyaudio
import threading
import time
from pathlib import Path
from typing import Optional, Tuple, List, Dict, Any
import re
import logging
from dataclasses import dataclass
from enum import Enum

# Core libraries
import faster_whisper
import louis
import nltk
import spacy
from num2words import num2words

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class BrailleGrade(Enum):
    GRADE_1 = "grade1"
    GRADE_2 = "grade2"

class BrailleTable(Enum):
    UEB = "en-ueb-g2.ctb"
    NEMETH = "nemeth.ctb"
    GRADE_1 = "en-ueb-g1.ctb"

@dataclass
class TokenInfo:
    text: str
    confidence: float
    explanation: str
    needs_review: bool = False

@dataclass
class BrailleConfig:
    language: str = "en"
    grade: BrailleGrade = BrailleGrade.GRADE_2
    table: BrailleTable = BrailleTable.UEB
    page_width: int = 40
    lines_per_page: int = 25
    custom_words: Dict[str, str] = None
    confidence_threshold: float = 0.7

class SpeechToBraille:
    def __init__(self, config: BrailleConfig = None):
        self.config = config or BrailleConfig()
        self.whisper_model = None
        self.nlp = None
        self.is_recording = False
        self.audio_frames = []
        
        # Initialize components
        self._initialize_whisper()
        self._initialize_nlp()
        
    def _initialize_whisper(self):
        """Initialize Faster Whisper model"""
        try:
            self.whisper_model = faster_whisper.WhisperModel("base", device="cpu")
            logger.info("Whisper model initialized successfully")
        except Exception as e:
            logger.error(f"Failed to initialize Whisper model: {e}")
            raise
    
    def _initialize_nlp(self):
        """Initialize spaCy NLP model"""
        try:
            self.nlp = spacy.load("en_core_web_sm")
            logger.info("spaCy model initialized successfully")
        except Exception as e:
            logger.error(f"Failed to initialize spaCy model: {e}")
            raise

    # STEP 1: SPEECH TO TEXT
    def record_audio(self, duration: int = 10, sample_rate: int = 16000) -> str:
        """Record audio from microphone"""
        chunk = 1024
        format = pyaudio.paInt16
        channels = 1
        
        audio = pyaudio.PyAudio()
        
        try:
            stream = audio.open(
                format=format,
                channels=channels,
                rate=sample_rate,
                input=True,
                frames_per_buffer=chunk
            )
            
            print(f"Recording for {duration} seconds...")
            frames = []
            
            for _ in range(0, int(sample_rate / chunk * duration)):
                data = stream.read(chunk)
                frames.append(data)
            
            print("Recording finished")
            
            # Save to temporary file
            temp_file = "temp_audio.wav"
            wf = wave.open(temp_file, 'wb')
            wf.setnchannels(channels)
            wf.setsampwidth(audio.get_sample_size(format))
            wf.setframerate(sample_rate)
            wf.writeframes(b''.join(frames))
            wf.close()
            
            stream.stop_stream()
            stream.close()
            
            return temp_file
            
        except Exception as e:
            logger.error(f"Error recording audio: {e}")
            raise
        finally:
            audio.terminate()
    
    def transcribe_audio(self, audio_path: str) -> Tuple[str, float]:
        """Convert audio to text using Faster Whisper"""
        try:
            segments, info = self.whisper_model.transcribe(
                audio_path,
                beam_size=5,
                language=self.config.language
            )
            
            full_text = ""
            total_confidence = 0
            segment_count = 0
            
            for segment in segments:
                full_text += segment.text + " "
                # Faster Whisper doesn't provide confidence scores directly
                # Using a placeholder confidence calculation
                total_confidence += 0.8  # Default confidence
                segment_count += 1
            
            avg_confidence = total_confidence / segment_count if segment_count > 0 else 0
            
            return full_text.strip(), avg_confidence
            
        except Exception as e:
            logger.error(f"Error transcribing audio: {e}")
            raise

    # STEP 2: PUNCTUATION & NORMALIZATION
    def normalize_text(self, text: str) -> List[TokenInfo]:
        """Normalize text with punctuation, expand numbers/dates, tokenize"""
        try:
            # Process with spaCy
            doc = self.nlp(text)
            tokens = []
            
            for token in doc:
                normalized_token = self._normalize_token(token)
                confidence = self._calculate_token_confidence(token)
                explanation = self._generate_explanation(token, normalized_token)
                
                token_info = TokenInfo(
                    text=normalized_token,
                    confidence=confidence,
                    explanation=explanation,
                    needs_review=confidence < self.config.confidence_threshold
                )
                
                tokens.append(token_info)
            
            # Apply sentence segmentation and punctuation restoration
            tokens = self._restore_punctuation(tokens, doc)
            
            return tokens
            
        except Exception as e:
            logger.error(f"Error normalizing text: {e}")
            raise
    
    def _normalize_token(self, token) -> str:
        """Normalize individual token (numbers, dates, etc.)"""
        text = token.text
        
        # Handle numbers
        if token.like_num:
            try:
                if '.' in text:
                    # Decimal number
                    parts = text.split('.')
                    return f"{num2words(int(parts[0]))} point {' '.join([num2words(int(d)) for d in parts[1]])}"
                else:
                    # Integer
                    return num2words(int(text))
            except:
                return text
        
        # Handle dates (basic pattern)
        date_pattern = r'\d{1,2}[/-]\d{1,2}[/-]\d{2,4}'
        if re.match(date_pattern, text):
            return self._expand_date(text)
        
        # Handle custom words
        if self.config.custom_words and text.lower() in self.config.custom_words:
            return self.config.custom_words[text.lower()]
        
        return text
    
    def _expand_date(self, date_str: str) -> str:
        """Expand date string to full format"""
        # Simple date expansion - can be enhanced
        date_str = date_str.replace('/', ' ').replace('-', ' ')
        parts = date_str.split()
        
        if len(parts) == 3:
            month, day, year = parts
            try:
                months = ['January', 'February', 'March', 'April', 'May', 'June',
                         'July', 'August', 'September', 'October', 'November', 'December']
                month_name = months[int(month) - 1]
                return f"{month_name} {num2words(int(day))}, {year}"
            except:
                return date_str
        
        return date_str
    
    def _calculate_token_confidence(self, token) -> float:
        """Calculate confidence score for token"""
        confidence = 0.8  # Base confidence
        
        # Adjust based on token properties
        if token.is_alpha:
            confidence += 0.1
        if token.is_stop:
            confidence += 0.05
        if len(token.text) > 1:
            confidence += 0.05
        
        return min(confidence, 1.0)
    
    def _generate_explanation(self, original_token, normalized_text) -> str:
        """Generate explanation for normalization decision"""
        if original_token.text != normalized_text:
            if original_token.like_num:
                return f"Number '{original_token.text}' expanded to '{normalized_text}'"
            else:
                return f"Text '{original_token.text}' normalized to '{normalized_text}'"
        return "No normalization applied"
    
    def _restore_punctuation(self, tokens: List[TokenInfo], doc) -> List[TokenInfo]:
        """Restore and normalize punctuation"""
        # Add sentence boundaries and proper punctuation
        processed_tokens = []
        
        for i, (token_info, spacy_token) in enumerate(zip(tokens, doc)):
            processed_tokens.append(token_info)
            
            # Add punctuation if missing at sentence end
            if spacy_token.is_sent_end and not spacy_token.text.endswith(('.', '!', '?')):
                punct_token = TokenInfo(
                    text=".",
                    confidence=0.9,
                    explanation="Added sentence-ending punctuation"
                )
                processed_tokens.append(punct_token)
        
        return processed_tokens
    
    def _determine_braille_grade(self, tokens: List[TokenInfo]) -> BrailleGrade:
        """Determine whether to use Grade 1 or Grade 2 Braille"""
        # Simple heuristic - can be enhanced with ML model
        complex_tokens = sum(1 for token in tokens if token.needs_review)
        total_tokens = len(tokens)
        
        if total_tokens == 0:
            return BrailleGrade.GRADE_1
        
        complexity_ratio = complex_tokens / total_tokens
        
        if complexity_ratio > 0.3:  # High complexity
            return BrailleGrade.GRADE_1
        else:
            return BrailleGrade.GRADE_2

    # STEP 3: BRAILLE TRANSLATION
    def translate_to_braille(self, tokens: List[TokenInfo]) -> Dict[str, Any]:
        """Translate normalized text to Braille using Liblouis"""
        try:
            # Determine appropriate grade
            determined_grade = self._determine_braille_grade(tokens)
            
            # Select appropriate table
            if determined_grade == BrailleGrade.GRADE_1:
                table = BrailleTable.GRADE_1.value
            else:
                table = self.config.table.value
            
            # Combine tokens into text
            text = " ".join([token.text for token in tokens])
            
            # Translate to Braille
            braille_text = louis.translateString([table], text)
            
            # Apply layout constraints
            formatted_braille = self._format_braille_layout(braille_text)
            
            # Validate translation
            validation_results = self._validate_braille_translation(
                text, braille_text, tokens
            )
            
            return {
                'original_text': text,
                'braille_text': braille_text,
                'formatted_braille': formatted_braille,
                'grade_used': determined_grade.value,
                'table_used': table,
                'validation': validation_results,
                'tokens': tokens
            }
            
        except Exception as e:
            logger.error(f"Error translating to Braille: {e}")
            raise
    
    def _format_braille_layout(self, braille_text: str) -> List[str]:
        """Format Braille text according to layout constraints"""
        lines = []
        words = braille_text.split(' ')
        current_line = ""
        
        for word in words:
            # Check if adding word would exceed page width
            if len(current_line + " " + word) > self.config.page_width:
                if current_line:
                    lines.append(current_line.strip())
                    current_line = word
                else:
                    # Word is longer than page width, split it
                    lines.append(word[:self.config.page_width])
                    current_line = word[self.config.page_width:]
            else:
                if current_line:
                    current_line += " " + word
                else:
                    current_line = word
        
        if current_line:
            lines.append(current_line.strip())
        
        return lines
    
    def _validate_braille_translation(self, original_text: str, braille_text: str, 
                                    tokens: List[TokenInfo]) -> Dict[str, Any]:
        """Validate Braille translation and flag issues"""
        issues = []
        needs_manual_review = False
        
        # Check for ambiguous contractions
        if self._has_ambiguous_contractions(braille_text):
            issues.append("Potential ambiguous contractions detected")
            needs_manual_review = True
        
        # Check for long numbers
        long_numbers = [token for token in tokens if 
                       token.text.replace(' ', '').isdigit() and len(token.text) > 10]
        if long_numbers:
            issues.append(f"Long numbers detected: {len(long_numbers)}")
            needs_manual_review = True
        
        # Check for low confidence tokens
        low_confidence_tokens = [token for token in tokens if token.needs_review]
        if low_confidence_tokens:
            issues.append(f"Low confidence tokens: {len(low_confidence_tokens)}")
            needs_manual_review = True
        
        # Check for mathematical expressions (basic detection)
        if self._contains_math_expressions(original_text):
            issues.append("Mathematical expressions detected - consider Nemeth code")
            needs_manual_review = True
        
        return {
            'issues': issues,
            'needs_manual_review': needs_manual_review,
            'confidence_score': sum(token.confidence for token in tokens) / len(tokens) if tokens else 0,
            'low_confidence_tokens': low_confidence_tokens
        }
    
    def _has_ambiguous_contractions(self, braille_text: str) -> bool:
        """Check for potentially ambiguous Braille contractions"""
        # This is a simplified check - real implementation would be more sophisticated
        ambiguous_patterns = ['⠮⠮', '⠯⠯', '⠷⠷']  # Example patterns
        return any(pattern in braille_text for pattern in ambiguous_patterns)
    
    def _contains_math_expressions(self, text: str) -> bool:
        """Detect mathematical expressions in text"""
        math_indicators = ['+', '-', '×', '÷', '=', '∫', '∑', '√', '^', 'sin', 'cos', 'tan']
        return any(indicator in text for indicator in math_indicators)
    
    # MAIN PROCESSING PIPELINE
    # MAIN PROCESSING PIPELINE
    def process_audio_file(self, audio_path: str) -> Dict[str, Any]:
        """Complete pipeline: audio file to Braille"""
        logger.info(f"Processing audio file: {audio_path}")
        
        # Step 1: Speech to Text
        text, confidence = self.transcribe_audio(audio_path)
        logger.info(f"Transcribed text: {text}")
        
        # Step 2: Normalize and process text
        tokens = self.normalize_text(text)
        logger.info(f"Normalized into {len(tokens)} tokens")
        
        # Step 3: Translate to Braille
        braille_result = self.translate_to_braille(tokens)
        logger.info("Braille translation completed")
        
        # Compile final result
        result = {
            'input_audio': audio_path,
            'transcription': {
                'text': text,
                'confidence': confidence
            },
            'normalization': {
                'tokens': tokens,
                'token_count': len(tokens),
                'needs_review_count': sum(1 for t in tokens if t.needs_review)
            },
            'braille_translation': braille_result,
            'processing_metadata': {
                'config_used': self.config,
                'timestamp': time.time(),
                'pipeline_version': '1.0'
            }
        }
        
        return result
    
    def process_live_audio(self, duration: int = 10) -> Dict[str, Any]:
        """Complete pipeline: live audio recording to Braille"""
        logger.info(f"Starting live audio recording for {duration} seconds")
        
        # Record audio
        temp_audio_file = self.record_audio(duration)
        
        try:
            # Process the recorded audio
            result = self.process_audio_file(temp_audio_file)
            result['input_type'] = 'live_recording'
            return result
        finally:
            # Clean up temporary file
            if os.path.exists(temp_audio_file):
                os.remove(temp_audio_file)
    
    def process_text_directly(self, text: str) -> Dict[str, Any]:
        """Process text directly to Braille (skip speech-to-text)"""
        logger.info(f"Processing text directly: {text[:50]}...")
        
        # Step 2: Normalize and process text
        tokens = self.normalize_text(text)
        logger.info(f"Normalized into {len(tokens)} tokens")
        
        # Step 3: Translate to Braille
        braille_result = self.translate_to_braille(tokens)
        logger.info("Braille translation completed")
        
        # Compile final result
        result = {
            'input_text': text,
            'transcription': {
                'text': text,
                'confidence': 1.0  # Perfect confidence for direct text input
            },
            'normalization': {
                'tokens': tokens,
                'token_count': len(tokens),
                'needs_review_count': sum(1 for t in tokens if t.needs_review)
            },
            'braille_translation': braille_result,
            'processing_metadata': {
                'config_used': self.config,
                'timestamp': time.time(),
                'pipeline_version': '1.0'
            }
        }
        
        return result

# UTILITY FUNCTIONS AND HELPERS
class BrailleDisplayFormatter:
    """Helper class for formatting Braille output for different displays"""
    
    @staticmethod
    def format_for_console(braille_lines: List[str]) -> str:
        """Format Braille for console display"""
        formatted = "=" * 50 + "
"
        formatted += "BRAILLE OUTPUT
"
        formatted += "=" * 50 + "
"
        
        for i, line in enumerate(braille_lines, 1):
            formatted += f"Line {i:2d}: {line}
"
        
        formatted += "=" * 50 + "
"
        return formatted
    
    @staticmethod
    def format_for_embosser(braille_lines: List[str], page_settings: Dict) -> str:
        """Format Braille for embosser output"""
        formatted = ""
        lines_per_page = page_settings.get('lines_per_page', 25)
        
        for i, line in enumerate(braille_lines):
            if i > 0 and i % lines_per_page == 0:
                formatted += "\f"  # Form feed for new page
            formatted += line + "
"
        
        return formatted
    
    @staticmethod
    def save_to_brf(braille_lines: List[str], filename: str):
        """Save Braille to BRF (Braille Ready Format) file"""
        with open(filename, 'w', encoding='utf-8') as f:
            for line in braille_lines:
                f.write(line + '
')

class BrailleValidator:
    """Advanced validation for Braille translations"""
    
    @staticmethod
    def validate_ueb_compliance(braille_text: str) -> Dict[str, Any]:
        """Validate UEB (Unified English Braille) compliance"""
        issues = []
        
        # Check for invalid character combinations
        invalid_patterns = [
            ('⠀⠀⠀', 'Too many consecutive spaces'),
            ('⠰⠰', 'Duplicate emphasis indicators'),
        ]
        
        for pattern, description in invalid_patterns:
            if pattern in braille_text:
                issues.append(f"UEB Issue: {description}")
        
        return {
            'is_compliant': len(issues) == 0,
            'issues': issues
        }
    
    @staticmethod
    def check_contraction_validity(original_text: str, braille_text: str) -> List[str]:
        """Check if contractions are used appropriately"""
        warnings = []
        
        # This would contain sophisticated contraction validation logic
        # For now, we'll do basic checks
        
        if len(braille_text) > len(original_text) * 0.8:
            warnings.append("Contractions may not be optimally applied")
        
        return warnings

# EXAMPLE USAGE AND DEMO
def demo_speech_to_braille():
    """Demonstration of the Speech to Braille system"""
    
    print("=== Speech to Braille Conversion Demo ===
")
    
    # Initialize with custom configuration
    config = BrailleConfig(
        language="en",
        grade=BrailleGrade.GRADE_2,
        table=BrailleTable.UEB,
        page_width=40,
        confidence_threshold=0.7,
        custom_words={"AI": "artificial intelligence", "ML": "machine learning"}
    )
    
    converter = SpeechToBraille(config)
    
    # Demo 1: Process text directly
    print("Demo 1: Direct text processing")
    sample_text = "Hello world! Today is 12/25/2023. The temperature is 72.5 degrees."
    result = converter.process_text_directly(sample_text)
    
    print(f"Original text: {result['input_text']}")
    print(f"Braille: {result['braille_translation']['braille_text']}")
    print(f"Grade used: {result['braille_translation']['grade_used']}")
    print(f"Validation issues: {result['braille_translation']['validation']['issues']}")
    
    # Format and display
    formatter = BrailleDisplayFormatter()
    console_output = formatter.format_for_console(
        result['braille_translation']['formatted_braille']
    )
    print(console_output)
    
    # Demo 2: Process audio file (if available)
    print("
Demo 2: Audio file processing")
    audio_file = "sample_audio.wav"  # You would need to provide this
    
    if os.path.exists(audio_file):
        try:
            audio_result = converter.process_audio_file(audio_file)
            print(f"Transcribed: {audio_result['transcription']['text']}")
            print(f"Braille: {audio_result['braille_translation']['braille_text']}")
        except Exception as e:
            print(f"Audio processing failed: {e}")
    else:
        print("Sample audio file not found - skipping audio demo")
    
    # Demo 3: Live recording (commented out for safety)
    print("
Demo 3: Live recording")
    print("Uncomment the following lines to test live recording:")
    print("# live_result = converter.process_live_audio(duration=5)")
    print("# print(f\"Live transcription: {live_result['transcription']['text']}\")")
    
    # Demo 4: Advanced validation
    print("
Demo 4: Advanced validation")
    validator = BrailleValidator()
    
    braille_output = result['braille_translation']['braille_text']
    ueb_validation = validator.validate_ueb_compliance(braille_output)
    contraction_warnings = validator.check_contraction_validity(sample_text, braille_output)
    
    print(f"UEB Compliant: {ueb_validation['is_compliant']}")
    print(f"UEB Issues: {ueb_validation['issues']}")
    print(f"Contraction Warnings: {contraction_warnings}")
    
    # Demo 5: Save output
    print("
Demo 5: Saving output")
    try:
        formatter.save_to_brf(
            result['braille_translation']['formatted_braille'],
            "output.brf"
        )
        print("Braille output saved to output.brf")
    except Exception as e:
        print(f"Failed to save BRF file: {e}")

# ADVANCED FEATURES
class AdaptiveBrailleConverter(SpeechToBraille):
    """Enhanced converter with adaptive learning capabilities"""
    
    def __init__(self, config: BrailleConfig = None):
        super().__init__(config)
        self.user_corrections = {}
        self.usage_statistics = {}
    
    def learn_from_correction(self, original: str, corrected: str, context: str = ""):
        """Learn from user corrections to improve future translations"""
        self.user_corrections[original] = {
            'corrected': corrected,
            'context': context,
            'timestamp': time.time()
        }
        logger.info(f"Learned correction: '{original}' -> '{corrected}'")
    
    def get_personalized_translation(self, text: str) -> Dict[str, Any]:
        """Get translation with personalized corrections applied"""
        # Apply learned corrections before processing
        for original, correction_data in self.user_corrections.items():
            if original in text:
                text = text.replace(original, correction_data['corrected'])
        
        return self.process_text_directly(text)
    
    def export_learning_data(self, filename: str):
        """Export learned corrections for backup/sharing"""
        import json
        with open(filename, 'w') as f:
            json.dump({
                'corrections': self.user_corrections,
                'statistics': self.usage_statistics
            }, f, indent=2)
    
    def import_learning_data(self, filename: str):
        """Import previously learned corrections"""
        import json
        try:
            with open(filename, 'r') as f:
                data = json.load(f)
                self.user_corrections.update(data.get('corrections', {}))
                self.usage_statistics.update(data.get('statistics', {}))
            logger.info(f"Imported learning data from {filename}")
        except Exception as e:
            logger.error(f"Failed to import learning data: {e}")

# MAIN EXECUTION
if __name__ == "__main__":
    try:
        demo_speech_to_braille()
    except KeyboardInterrupt:
        print("
Demo interrupted by user")
    except Exception as e:
        logger.error(f"Demo failed: {e}")
        print(f"Error running demo: {e}")