"""
brew install liblouis
pip install pylouis opencv-python scikit-image torch torchvision torchaudio
pip install **tensorflow** pillow numpy matplotlib nltk pyttsx3
pip install espeak-ng festival speechd TTS
pip install xml-python ssml-builder
python -m spacy download en_core_web_sm
"""

import os
import cv2
from nltk.corpus import stopwords
import louis
import re
import logging
from typing import List, Dict, Tuple, Optional, Any
from dataclasses import dataclass
from enum import Enum
import time
from pathlib import Path
import numpy as np

# NLP libraries
import nltk
from num2words import num2words
# TTS libraries
import pyttsx3
from detect_dots import _detect_dots_in_cell

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')
        
class BrailleInputType(Enum):
    ELECTRONIC_BRF = "brf"
    ELECTRONIC_BRL = "brl"
    SCANNED_IMAGE = "image"

class ProsodyType(Enum):
    PAUSE = "pause"
    EMPHASIS = "emphasis"
    PITCH_CHANGE = "pitch"
    RATE_CHANGE = "rate"
    VOLUME_CHANGE = "volume"

@dataclass
class BrailleCell:
    dots: List[int]  # List of dot positions (1-6)
    confidence: float
    position: Tuple[int, int]  # x, y coordinates for scanned images
    
@dataclass
class ProsodyAnnotation:
    type: ProsodyType
    strength: float  # 0.0 to 1.0
    position: int  # Character position in text
    duration: Optional[float] = None

@dataclass
class BrailleToSpeechConfig:
    input_type: BrailleInputType = BrailleInputType.ELECTRONIC_BRF
    braille_table: str = "unicode.dis,en-ueb-g1.ctb"
    confidence_threshold: float = 0.8
    ocr_model_path: Optional[str] = None
    tts_model: str = "tts_models/en/ljspeech/tacotron2-DDC"
    language: str = "en"
    prosody_enabled: bool = True
    output_format: str = "wav"
    sample_rate: int = 22050
    
class BrailleImagePreprocessor:
    """Preprocessor for scanned Braille images"""
    
    def __init__(self):
        self.target_dpi = 300
        
    def preprocess_image(self, image_path: str) -> np.ndarray:
        """Complete preprocessing pipeline for Braille images"""
        try:
            # Load image
            image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
            if image is None:
                 ValueError(f"Could not load image: {image_path}")
            
            # Apply preprocessing steps
            image = self._deskew_image(image)
            image = self._correct_illumination(image)
            image = self._denoise_image(image)
            image = self._normalize_image(image)
            
            return image
            
        except Exception as e:
            logger.error(f"Error preprocessing image: {e}")
            
    
    def _deskew_image(self, image: np.ndarray) -> np.ndarray:
        """Correct skew in scanned image"""
        # Find lines using Hough transform
        edges = cv2.Canny(image, 50, 150, apertureSize=3)
        lines = cv2.HoughLines(edges, 1, np.pi/180, threshold=100)
        
        if lines is not None:
            # Calculate average angle
            angles = []
            for rho, theta in lines[:10]:  # Use first 10 lines
                angle = theta * 180 / np.pi - 90
                angles.append(angle)
            
            if angles:
                avg_angle = np.mean(angles)
                
                # Rotate image to correct skew
                (h, w) = image.shape[:2]
                center = (w // 2, h // 2)
                rotation_matrix = cv2.getRotationMatrix2D(center, avg_angle, 1.0)
                image = cv2.warpAffine(image, rotation_matrix, (w, h), 
                                     flags=cv2.INTER_CUBIC, 
                                     borderMode=cv2.BORDER_REPLICATE)
        
        return image
    
    def _correct_illumination(self, image: np.ndarray) -> np.ndarray:
        """Correct uneven illumination"""
        # Create background model using morphological opening
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (20, 20))
        background = cv2.morphologyEx(image, cv2.MORPH_OPEN, kernel)
        
        # Subtract background
        corrected = cv2.subtract(image, background)
        
        # Normalize
        corrected = cv2.normalize(corrected, None, 0, 255, cv2.NORM_MINMAX)
        
        return corrected
    
    def _denoise_image(self, image: np.ndarray) -> np.ndarray:
        """Remove noise from image"""
        # Apply bilateral filter to reduce noise while preserving edges
        denoised = cv2.bilateralFilter(image, 9, 75, 75)
        
        # Apply morphological operations to clean up
        kernel = np.ones((2, 2), np.uint8)
        denoised = cv2.morphologyEx(denoised, cv2.MORPH_CLOSE, kernel)
        
        return denoised
    
    def _normalize_image(self, image: np.ndarray) -> np.ndarray:
        """Normalize image intensity"""
        # Apply CLAHE (Contrast Limited Adaptive Histogram Equalization)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        normalized = clahe.apply(image)
        
        return normalized

class BrailleCellExtractor:
    """Extract individual Braille cells from preprocessed image"""
    
    def __init__(self, cell_width=15, cell_height=25):
        self.cell_width = cell_width
        self.cell_height = cell_height
        
    def extract_cells(self, image: np.ndarray) -> List[Tuple[np.ndarray, Tuple[int, int]]]:
        """Extract individual Braille cells from image"""
        try:
            # Detect Braille cell grid
            cell_positions = self._detect_cell_grid(image)
            
            # Extract individual cells
            cells = []
            for x, y in cell_positions:
                cell_image = self._extract_single_cell(image, x, y)
                if cell_image is not None:
                    cells.append((cell_image, (x, y)))
            
            return cells
            
        except Exception as e:
            logger.error(f"Error extracting cells: {e}")
            
    
    def _detect_cell_grid(self, image: np.ndarray) -> List[Tuple[int, int]]:
        """Detect the grid of Braille cells"""
        # Threshold image
        _, binary = cv2.threshold(image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        # Find contours
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # Filter contours by size to find potential dots
        dot_contours = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if 10 < area < 100:  # Typical dot size range
                dot_contours.append(contour)
        
        # Group dots into cells
        cell_positions = self._group_dots_into_cells(dot_contours)
        
        return cell_positions
    
    def _group_dots_into_cells(self, dot_contours: List) -> List[Tuple[int, int]]:
        """Group detected dots into Braille cells"""
        if not dot_contours:
            return []
        
        # Get centroids of dots
        centroids = []
        for contour in dot_contours:
            M = cv2.moments(contour)
            if M["m00"] != 0:
                cx = int(M["m10"] / M["m00"])
                cy = int(M["m01"] / M["m00"])
                centroids.append((cx, cy))
        
        # Cluster centroids into cells
        cell_positions = []
        processed = set()
        
        for i, (x, y) in enumerate(centroids):
            if i in processed:
                continue
                
            # Find nearby dots that could form a cell
            cell_dots = [(x, y)]
            for j, (x2, y2) in enumerate(centroids):
                if j != i and j not in processed:
                    if abs(x - x2) < self.cell_width and abs(y - y2) < self.cell_height:
                        cell_dots.append((x2, y2))
                        processed.add(j)
            
            if len(cell_dots) >= 1:  # At least one dot to form a cell
                # Calculate cell center
                avg_x = sum(dot[0] for dot in cell_dots) // len(cell_dots)
                avg_y = sum(dot[1] for dot in cell_dots) // len(cell_dots)
                cell_positions.append((avg_x, avg_y))
            
            processed.add(i)
        
        return cell_positions
    
    def _extract_single_cell(self, image: np.ndarray, x: int, y: int) -> Optional[np.ndarray]:
        """Extract a single Braille cell from image"""
        try:
            # Define cell boundaries
            x1 = max(0, x - self.cell_width // 2)
            y1 = max(0, y - self.cell_height // 2)
            x2 = min(image.shape[1], x + self.cell_width // 2)
            y2 = min(image.shape[0], y + self.cell_height // 2)
            
            # Extract cell
            cell = image[y1:y2, x1:x2]
            
            # Resize to standard size
            if cell.size > 0:
                cell = cv2.resize(cell, (32, 32))
                return cell
            
            return None
            
        except Exception as e:
            logger.error(f"Error extracting single cell: {e}")
            return None

class BrailleOCR:
    """OCR system for converting scanned Braille to text"""
    
    def __init__(self, model_path: Optional[str] = None):
        self.preprocessor = BrailleImagePreprocessor()
        self.cell_extractor = BrailleCellExtractor()
        
    def process_scanned_image(self, image_path: str) -> List[BrailleCell]:
        """Process scanned Braille image and return detected cells"""
        try:
            # Detect dots in each cell
            braille_cells = []
            dots = _detect_dots_in_cell(image_path)
                
            braille_cell = BrailleCell(
                    dots=dots,
                    confidence=100,
                    position=0
            )
            braille_cells.append(braille_cell)
            
            return braille_cells
            
        except Exception as e:
            logger.error(f"Error processing scanned image: {e}")
     
    def verify_detection(self, detected_cells: List[BrailleCell], 
                        braille_table: str) -> List[BrailleCell]:
        """Verify detected cells using round-trip conversion"""
        verified_cells = []
        
        for cell in detected_cells:
            if cell.confidence < 0.7:  # Low confidence threshold
                # Perform round-trip verification
                verified_cell = self._round_trip_verify(cell, braille_table)
                verified_cells.append(verified_cell)
            else:
                verified_cells.append(cell)
        
        return verified_cells
    
    def _round_trip_verify(self, cell: BrailleCell, braille_table: str) -> BrailleCell:
        """Verify cell detection using round-trip conversion"""
        try:
            # Convert dots to Braille character
            dots_pattern = self._dots_to_pattern(cell.dots)
            
            # Try to translate to text and back
            try:
                # This is a simplified verification - in practice, you'd need
                # a more sophisticated approach
                text_char = louis.translateString([braille_table], dots_pattern)
                back_to_braille = louis.backTranslateString([braille_table], text_char)
                
                # Compare original and round-trip patterns
                if dots_pattern == back_to_braille:
                    # Verification successful, increase confidence
                    cell.confidence = min(cell.confidence + 0.2, 1.0)
                else:
                    # Verification failed, decrease confidence
                    cell.confidence = max(cell.confidence - 0.3, 0.0)
                    
            except Exception:
                # Translation failed, significantly decrease confidence
                cell.confidence = max(cell.confidence - 0.5, 0.0)
            
            return cell
            
        except Exception as e:
            logger.error(f"Error in round-trip verification: {e}")
            return cell
    
    def _dots_to_pattern(self, dots: List[int]) -> str:
        """Convert dot list to Braille Unicode pattern"""
        # Braille Unicode starts at U+2800
        base = 0x2800
        
        # Each dot position corresponds to a specific bit
        dot_values = {1: 0x01, 2: 0x02, 3: 0x04, 4: 0x08, 5: 0x10, 6: 0x20}
        
        pattern_value = base
        for dot in dots:
            if dot in dot_values:
                pattern_value += dot_values[dot]
        
        return chr(pattern_value)

class ElectronicBrailleReader:
    """Reader for electronic Braille formats (BRF, BRL)"""
    
    def __init__(self):
        pass
    
    def read_brf_file(self, file_path: str) -> str:
        """Read BRF (Braille Ready Format) file"""
        try:
            with open(file_path, 'r', encoding='utf-8') as file:
                braille_content = file.read()
            return braille_content
        except Exception as e:
            logger.error(f"Error reading BRF file: {e}")
    
    def read_brl_file(self, file_path: str) -> str:
        """Read BRL file"""
        try:
            with open(file_path, 'rb') as file:
                # BRL files might be in binary format
                content = file.read()
                # Convert to Unicode Braille if needed
                braille_content = content.decode('utf-8', errors='ignore')
            return braille_content
        except Exception as e:
            logger.error(f"Error reading BRL file: {e}")

class BrailleToTextConverter:
    """Main converter from Braille to text"""
    
    def __init__(self, config: BrailleToSpeechConfig):
        self.config = config
        self.electronic_reader = ElectronicBrailleReader()
        self.ocr_reader = BrailleOCR(config.ocr_model_path) if config.ocr_model_path else BrailleOCR()
        
    def convert_to_text(self, input_source: str) -> Dict[str, Any]:
        """Convert Braille input to text"""
        try:
            if self.config.input_type == BrailleInputType.ELECTRONIC_BRF:
                braille_content = self.electronic_reader.read_brf_file(input_source)
                return self._translate_electronic_braille(braille_content)
                
            elif self.config.input_type == BrailleInputType.ELECTRONIC_BRL:
                braille_content = self.electronic_reader.read_brl_file(input_source)
                return self._translate_electronic_braille(braille_content)
                
            elif self.config.input_type == BrailleInputType.SCANNED_IMAGE:
                return self._process_scanned_braille(input_source)
                
            else:
                 ValueError(f"Unsupported input type: {self.config.input_type}")
                
        except Exception as e:
            logger.error(f"Error converting Braille to text: {e}")
            
    
    def _translate_electronic_braille(self, braille_content: str) -> Dict[str, Any]:
        """Translate electronic Braille content to text"""
        try:
            # Use Liblouis to translate
            text = louis.backTranslateString([self.config.braille_table], braille_content)
            
            return {
                'text': text,
                'confidence': 1.0,  # High confidence for electronic Braille
                'method': 'electronic',
                'braille_content': braille_content,
                'issues': []
            }
            
        except Exception as e:
            logger.error(f"Error translating electronic Braille: {e}")
            return {
                'text': '',
                'confidence': 0.0,
                'method': 'electronic',
                'braille_content': braille_content,
                'issues': [str(e)]
            }
    
    def _process_scanned_braille(self, image_path: str) -> Dict[str, Any]:
        """Process scanned Braille image"""
        try:
            detected_cells = self.ocr_reader.process_scanned_image(image_path)
            
            # Verify detections
            verified_cells = self.ocr_reader.verify_detection(
                detected_cells, self.config.braille_table
            )
            
            # Convert cells to Braille text
            braille_text = ""
            total_confidence = 0
            low_confidence_cells = []
            
            for cell in verified_cells:
                braille_char = self.ocr_reader._dots_to_pattern(cell.dots)
                braille_text += braille_char
                total_confidence += cell.confidence
                
                if cell.confidence < self.config.confidence_threshold:
                    low_confidence_cells.append(cell)
            
            # Translate to text
            text = louis.translateString([self.config.braille_table], braille_text)
            
            avg_confidence = total_confidence / len(verified_cells) if verified_cells else 0
            
            issues = []
            if low_confidence_cells:
                issues.append(f"Low confidence cells detected: {len(low_confidence_cells)}") 
            
            return {
                'text': text,
                'confidence': avg_confidence,
                'method': 'ocr',
                'braille_content': braille_text,
                'detected_cells': verified_cells,
                'issues': issues
            }
            
        except Exception as e:
            logger.error(f"Error processing scanned Braille: {e}")
            return {
                'text': '',
                'confidence': 0.0,
                'method': 'ocr',
                'braille_content': '',
                'detected_cells': [],
                'issues': [str(e)]
            }

# STEP 2: NORMALIZATION & PROSODY MAPPING

class NONETextNormalizer:
    """Normalize text and add prosody annotations using NLTK instead of spaCy"""
    
    def __init__(self, language: str = "en"):
        self.language = language
        
        # Download required NLTK data (only if not already present)
        self._ensure_nltk_data()
        
        # Initialize NLTK components
        self.stop_words = set(stopwords.words('english'))
    
    def _ensure_nltk_data(self):
        """Download required NLTK data if not present"""
        required_data = [
            ('tokenizers/punkt', 'punkt'),
            ('taggers/averaged_perceptron_tagger', 'averaged_perceptron_tagger'),
            ('corpora/stopwords', 'stopwords')
        ]
        
        for path, name in required_data:
            try:
                nltk.data.find(path)
            except LookupError:
                print(f"Downloading NLTK data: {name}")
                nltk.download(name, quiet=True)
    
    def normalize_and_annotate(self, text: str) -> Dict[str, Any]:
        """Normalize text and add prosody annotations"""
        try:
            # Process with NLTK (replacing spaCy doc processing)
            sentences = sent_tokenize(text)
            words = word_tokenize(text)
            pos_tags = pos_tag(words)
            
            # Create a simple document-like structure
            nltk_doc = self._create_doc_structure(text, sentences, words, pos_tags)
            
            # Normalize text (equivalent to your original spaCy processing)
            normalized_text = self._normalize_text(nltk_doc)
            
            # Add prosody annotations
            prosody_annotations = self._generate_prosody_annotations(nltk_doc, normalized_text)
            
            # Generate SSML
            ssml_content = self._generate_ssml(normalized_text, prosody_annotations)
            
            return {
                'original_text': text,
                'normalized_text': normalized_text,
                'prosody_annotations': prosody_annotations,
                'ssml_content': ssml_content,
                'confidence_flags': self._generate_confidence_flags(nltk_doc)
            }
            
        except Exception as e:
            logger.error(f"Error normalizing text: {e}")
            
    
    def _create_doc_structure(self, text: str, sentences: List[str], words: List[str], pos_tags: List[tuple]):
        """Create a document-like structure to replace spaCy's doc object"""
        
        # Create token-like objects
        tokens = []
        char_idx = 0
        
        for word, pos in pos_tags:
            # Find the actual position of this word in the text
            word_start = text.find(word, char_idx)
            if word_start == -1:
                word_start = char_idx
            
            token = {
                'text': word,
                'pos_': pos,
                'is_alpha': word.isalpha(),
                'is_digit': word.isdigit(),
                'is_stop': word.lower() in self.stop_words,
                'like_num': self._is_like_num(word),
                'idx': word_start,
                'is_punct': word in '.,!?;:()[]{}"\'-',
                'is_oov': False  # NLTK doesn't have OOV detection, so default to False
            }
            
            tokens.append(token)
            char_idx = word_start + len(word)
        
        # Create sentence-like objects
        sent_objects = []
        char_start = 0
        
        for sent_text in sentences:
            sent_start = text.find(sent_text, char_start)
            if sent_start == -1:
                sent_start = char_start
            
            # Find tokens that belong to this sentence
            sent_tokens = [t for t in tokens if sent_start <= t['idx'] < sent_start + len(sent_text)]
            
            sent_obj = {
                'text': sent_text,
                'start_char': sent_start,
                'end_char': sent_start + len(sent_text),
                'tokens': sent_tokens
            }
            
            sent_objects.append(sent_obj)
            char_start = sent_start + len(sent_text)
        
        # Return document-like structure
        return {
            'text': text,
            'tokens': tokens,
            'sents': sent_objects
        }
    
    def _is_like_num(self, word: str) -> bool:
        """Check if word is number-like"""
        try:
            # Remove common number formatting
            clean_word = word.replace(',', '').replace('.', '').replace('-', '')
            float(clean_word)
            return True
        except ValueError:
            # Check for written numbers
            written_numbers = ['one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine', 'ten']
            return word.lower() in written_numbers
    
    def _normalize_text(self, doc) -> str:
        """Normalize text by expanding abbreviations, numbers, etc."""
        normalized_tokens = []
        
        for token in doc['tokens']:
            if token['like_num'] or token['is_digit']:
                # Expand numbers
                try:
                    if '.' in token['text']:
                        # Decimal number
                        parts = token['text'].split('.')
                        expanded = f"{num2words(int(parts[0]))} point {' '.join([num2words(int(d)) for d in parts[1]])}"
                    else:
                        # Integer
                        expanded = num2words(int(token['text']))
                    normalized_tokens.append(expanded)
                except:
                    normalized_tokens.append(token['text'])
            
            elif token['text'].isupper() and len(token['text']) > 1:
                # Expand abbreviations
                expanded = self._expand_abbreviation(token['text'])
                normalized_tokens.append(expanded)
            
            elif self._is_date(token['text']):
                # Expand dates
                expanded = self._expand_date(token['text'])
                normalized_tokens.append(expanded)
            
            else:
                normalized_tokens.append(token['text'])
        
        return ' '.join(normalized_tokens)
    
    def _generate_prosody_annotations(self, doc, normalized_text: str) -> List[ProsodyAnnotation]:
        """Generate prosody annotations for natural speech"""
        annotations = []
        
        for sent in doc['sents']:
            # Add pause at sentence end
            sent_end_pos = sent['end_char']
            annotations.append(ProsodyAnnotation(
                type=ProsodyType.PAUSE,
                strength=0.8,
                position=sent_end_pos,
                duration=0.5
            ))
            
            # Add emphasis for important words
            for token in sent['tokens']:
                # Check if it's a noun or verb (important words)
                if token['pos_'].startswith('NN') or token['pos_'].startswith('VB'):
                    if len(token['text']) > 4:
                        annotations.append(ProsodyAnnotation(
                            type=ProsodyType.EMPHASIS,
                            strength=0.6,
                            position=token['idx']
                        ))
                
                # Add pauses for commas and other punctuation
                if token['text'] in [',', ';', ':']:
                    annotations.append(ProsodyAnnotation(
                        type=ProsodyType.PAUSE,
                        strength=0.4,
                        position=token['idx'],
                        duration=0.2
                    ))
        
        return annotations
    
    def _generate_confidence_flags(self, doc) -> List[Dict[str, Any]]:
        """Generate confidence flags for tokens that might need review"""
        flags = []
        
        for token in doc['tokens']:
            confidence = 1.0
            issues = []
            
            # Check for potential issues
            if token['is_oov']:  # Out of vocabulary
                confidence -= 0.3
                issues.append("Out of vocabulary word")
            
            if not token['is_alpha'] and not token['is_punct']:
                confidence -= 0.2
                issues.append("Non-standard character")
            
            if len(token['text']) > 15:  # Very long words
                confidence -= 0.1
                issues.append("Unusually long word")
            
            if confidence < 0.8:
                flags.append({
                    'token': token['text'],
                    'position': token['idx'],
                    'confidence': confidence,
                    'issues': issues
                })
        
        return flags
    
    # Keep your existing helper methods unchanged
    def _expand_abbreviation(self, abbrev: str) -> str:
        """Expand common abbreviations"""
        abbreviations = {
            'USA': 'United States of America',
            'UK': 'United Kingdom',
            'Dr': 'Doctor',
            'Mr': 'Mister',
            'Mrs': 'Missus',
            'Ms': 'Miss',
            'Prof': 'Professor',
            'Inc': 'Incorporated',
            'Ltd': 'Limited',
            'Corp': 'Corporation',
            'Ave': 'Avenue',
            'St': 'Street',
            'Rd': 'Road',
            'Blvd': 'Boulevard'
        }
        
        return abbreviations.get(abbrev, abbrev)
    
    def _is_date(self, text: str) -> bool:
        """Check if text represents a date"""
        date_patterns = [
            r'\d{1,2}[/-]\d{1,2}[/-]\d{2,4}',
            r'\d{4}[/-]\d{1,2}[/-]\d{1,2}',
            r'(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\s+\d{1,2},?\s+\d{4}'
        ]
        
        for pattern in date_patterns:
            if re.match(pattern, text, re.IGNORECASE):
                return True
        return False
    
    def _expand_date(self, date_str: str) -> str:
        """Expand date to spoken form"""
        # Simple date expansion - can be enhanced
        months = {
            'Jan': 'January', 'Feb': 'February', 'Mar': 'March',
            'Apr': 'April', 'May': 'May', 'Jun': 'June',
            'Jul': 'July', 'Aug': 'August', 'Sep': 'September',
            'Oct': 'October', 'Nov': 'November', 'Dec': 'December'
        }
        
        for abbrev, full in months.items():
            date_str = date_str.replace(abbrev, full)
        
        return date_str
    
    def _generate_ssml(self, text: str, annotations: List[ProsodyAnnotation]) -> str:
        """Generate SSML markup from text and prosody annotations"""
        ssml = ['<speak>']
        
        # Sort annotations by position
        sorted_annotations = sorted(annotations, key=lambda x: x.position)
        
        last_pos = 0
        text_parts = []
        
        for annotation in sorted_annotations:
            # Add text before annotation
            if annotation.position > last_pos:
                text_parts.append(text[last_pos:annotation.position])
            
            # Add SSML markup based on annotation type
            if annotation.type == ProsodyType.PAUSE:
                if annotation.duration:
                    text_parts.append(f'<break time="{annotation.duration}s"/>')
                else:
                    strength_map = {0.2: "weak", 0.4: "medium", 0.8: "strong"}
                    strength = strength_map.get(annotation.strength, "medium")
                    text_parts.append(f'<break strength="{strength}"/>')
            
            elif annotation.type == ProsodyType.EMPHASIS:
                # Handle emphasis by wrapping the next word
                next_word_end = text.find(' ', annotation.position)
                if next_word_end == -1:
                    next_word_end = len(text)
                
                word = text[annotation.position:next_word_end]
                level_map = {0.4: "moderate", 0.6: "strong", 0.8: "strong"}
                level = level_map.get(annotation.strength, "moderate")
                text_parts.append(f'<emphasis level="{level}">{word}</emphasis>')
                last_pos = next_word_end
                continue
            
            last_pos = annotation.position
        
        # Add remaining text
        if last_pos < len(text):
            text_parts.append(text[last_pos:])
        
        ssml.extend(text_parts)
        ssml.append('</speak>')
        
        return ''.join(ssml)

class TextNormalizer:
    """Simple text normalizer that doesn't require NLTK downloads"""
    
    def __init__(self, language: str = "en"):
        self.language = language
        self.stop_words = {
            'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 
            'for', 'of', 'with', 'by', 'from', 'up', 'about', 'into', 
            'through', 'during', 'before', 'after', 'above', 'below', 
            'between', 'among', 'through', 'during', 'before', 'after'
        }
    
    def normalize_and_annotate(self, text: str) -> Dict[str, Any]:
        """Normalize text using simple regex-based processing"""
        try:
            # Simple sentence splitting
            sentences = self._simple_sent_split(text)
            
            # Simple word tokenization
            words = self._simple_word_tokenize(text)
            
            # Simple POS tagging
            pos_tags = self._simple_pos_tag(words)
            
            # Create document structure
            doc = self._create_simple_doc(text, sentences, words, pos_tags)
            
            # Normalize text
            normalized_text = self._normalize_text(doc)
            
            # Generate prosody
            prosody_annotations = self._generate_simple_prosody(doc,normalized_text)
            
            # Generate SSML
            ssml_content = self._generate_ssml(normalized_text, prosody_annotations)
            
            return {
                'original_text': text,
                'normalized_text': normalized_text,
                'prosody_annotations': prosody_annotations,
                'ssml_content': ssml_content,
                'confidence_flags': []
            }
            
        except Exception as e:
            print(f"Error in simple text processing: {e}")
            return {
                'original_text': text,
                'normalized_text': text,
                'prosody_annotations': [],
                'ssml_content': f'<speak>{text}</speak>',
                'confidence_flags': []
            }
    
    def _create_simple_doc(self, text: str, sentences: List[str], words: List[str], pos_tags: List[tuple]):
        """Create a document-like structure to replace spaCy's doc object"""
        
        # Create token-like objects
        tokens = []
        char_idx = 0
        
        for word, pos in pos_tags:
            # Find the actual position of this word in the text
            word_start = text.find(word, char_idx)
            if word_start == -1:
                word_start = char_idx
            
            token = {
                'text': word,
                'pos_': pos,
                'is_alpha': word.isalpha(),
                'is_digit': word.isdigit(),
                'is_stop': word.lower() in self.stop_words,
                'like_num': self._is_like_num(word),
                'idx': word_start,
                'is_punct': word in '.,!?;:()[]{}"\'-',
                'is_oov': False  # NLTK doesn't have OOV detection, so default to False
            }
            
            tokens.append(token)
            char_idx = word_start + len(word)
        
        # Create sentence-like objects
        sent_objects = []
        char_start = 0
        
        for sent_text in sentences:
            sent_start = text.find(sent_text, char_start)
            if sent_start == -1:
                sent_start = char_start
            
            # Find tokens that belong to this sentence
            sent_tokens = [t for t in tokens if sent_start <= t['idx'] < sent_start + len(sent_text)]
            
            sent_obj = {
                'text': sent_text,
                'start_char': sent_start,
                'end_char': sent_start + len(sent_text),
                'tokens': sent_tokens
            }
            
            sent_objects.append(sent_obj)
            char_start = sent_start + len(sent_text)
        
        # Return document-like structure
        return {
            'text': text,
            'tokens': tokens,
            'sents': sent_objects
        }
    
    def _simple_sent_split(self, text: str) -> List[str]:
        """Simple sentence splitting"""
        sentences = re.split(r'[.!?]+', text)
        return [s.strip() for s in sentences if s.strip()]
    
    def _simple_word_tokenize(self, text: str) -> List[str]:
        """Simple word tokenization"""
        return re.findall(r'\b\w+\b|[^\w\s]', text)
    
    def _simple_pos_tag(self, words: List[str]) -> List[tuple]:
        """Simple POS tagging"""
        pos_tags = []
        for word in words:
            if word.isdigit():
                pos = 'CD'
            elif word.isalpha():
                if word.lower() in self.stop_words:
                    pos = 'DT'
                else:
                    pos = 'NN'
            else:
                pos = 'PUNCT'
            pos_tags.append((word, pos))
        return pos_tags
    
    def _is_like_num(self, word: str) -> bool:
        """Check if word is number-like"""
        try:
            # Remove common number formatting
            clean_word = word.replace(',', '').replace('.', '').replace('-', '')
            float(clean_word)
            return True
        except ValueError:
            # Check for written numbers
            written_numbers = ['one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine', 'ten']
            return word.lower() in written_numbers
    
    def _normalize_text(self, doc) -> str:
        """Normalize text by expanding abbreviations, numbers, etc."""
        normalized_tokens = []
        
        for token in doc['tokens']:
            if token['like_num'] or token['is_digit']:
                # Expand numbers
                try:
                    if '.' in token['text']:
                        # Decimal number
                        parts = token['text'].split('.')
                        expanded = f"{num2words(int(parts[0]))} point {' '.join([num2words(int(d)) for d in parts[1]])}"
                    else:
                        # Integer
                        expanded = num2words(int(token['text']))
                    normalized_tokens.append(expanded)
                except:
                    normalized_tokens.append(token['text'])
            
            elif token['text'].isupper() and len(token['text']) > 1:
                # Expand abbreviations
                expanded = self._expand_abbreviation(token['text'])
                normalized_tokens.append(expanded)
            
            elif self._is_date(token['text']):
                # Expand dates
                expanded = self._expand_date(token['text'])
                normalized_tokens.append(expanded)
            
            else:
                normalized_tokens.append(token['text'])
        
        return ' '.join(normalized_tokens)
    
    def _generate_simple_prosody(self, doc, normalized_text: str) -> List[ProsodyAnnotation]:
        """Generate prosody annotations for natural speech"""
        annotations = []
        
        for sent in doc['sents']:
            # Add pause at sentence end
            sent_end_pos = sent['end_char']
            annotations.append(ProsodyAnnotation(
                type=ProsodyType.PAUSE,
                strength=0.8,
                position=sent_end_pos,
                duration=0.5
            ))
            
            # Add emphasis for important words
            for token in sent['tokens']:
                # Check if it's a noun or verb (important words)
                if token['pos_'].startswith('NN') or token['pos_'].startswith('VB'):
                    if len(token['text']) > 4:
                        annotations.append(ProsodyAnnotation(
                            type=ProsodyType.EMPHASIS,
                            strength=0.6,
                            position=token['idx']
                        ))
                
                # Add pauses for commas and other punctuation
                if token['text'] in [',', ';', ':']:
                    annotations.append(ProsodyAnnotation(
                        type=ProsodyType.PAUSE,
                        strength=0.4,
                        position=token['idx'],
                        duration=0.2
                    ))
        
        return annotations
    
    def _generate_confidence_flags(self, doc) -> List[Dict[str, Any]]:
        """Generate confidence flags for tokens that might need review"""
        flags = []
        
        for token in doc['tokens']:
            confidence = 1.0
            issues = []
            
            # Check for potential issues
            if token['is_oov']:  # Out of vocabulary
                confidence -= 0.3
                issues.append("Out of vocabulary word")
            
            if not token['is_alpha'] and not token['is_punct']:
                confidence -= 0.2
                issues.append("Non-standard character")
            
            if len(token['text']) > 15:  # Very long words
                confidence -= 0.1
                issues.append("Unusually long word")
            
            if confidence < 0.8:
                flags.append({
                    'token': token['text'],
                    'position': token['idx'],
                    'confidence': confidence,
                    'issues': issues
                })
        
        return flags
    
    # Keep your existing helper methods unchanged
    def _expand_abbreviation(self, abbrev: str) -> str:
        """Expand common abbreviations"""
        abbreviations = {
            'USA': 'United States of America',
            'UK': 'United Kingdom',
            'Dr': 'Doctor',
            'Mr': 'Mister',
            'Mrs': 'Missus',
            'Ms': 'Miss',
            'Prof': 'Professor',
            'Inc': 'Incorporated',
            'Ltd': 'Limited',
            'Corp': 'Corporation',
            'Ave': 'Avenue',
            'St': 'Street',
            'Rd': 'Road',
            'Blvd': 'Boulevard'
        }
        
        return abbreviations.get(abbrev, abbrev)
    
    def _is_date(self, text: str) -> bool:
        """Check if text represents a date"""
        date_patterns = [
            r'\d{1,2}[/-]\d{1,2}[/-]\d{2,4}',
            r'\d{4}[/-]\d{1,2}[/-]\d{1,2}',
            r'(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\s+\d{1,2},?\s+\d{4}'
        ]
        
        for pattern in date_patterns:
            if re.match(pattern, text, re.IGNORECASE):
                return True
        return False
    
    def _expand_date(self, date_str: str) -> str:
        """Expand date to spoken form"""
        # Simple date expansion - can be enhanced
        months = {
            'Jan': 'January', 'Feb': 'February', 'Mar': 'March',
            'Apr': 'April', 'May': 'May', 'Jun': 'June',
            'Jul': 'July', 'Aug': 'August', 'Sep': 'September',
            'Oct': 'October', 'Nov': 'November', 'Dec': 'December'
        }
        
        for abbrev, full in months.items():
            date_str = date_str.replace(abbrev, full)
        
        return date_str
    
    def _generate_ssml(self, text: str, annotations: List[ProsodyAnnotation]) -> str:
        """Generate SSML markup from text and prosody annotations"""
        ssml = ['<speak>']
        
        # Sort annotations by position
        sorted_annotations = sorted(annotations, key=lambda x: x.position)
        
        last_pos = 0
        text_parts = []
        
        for annotation in sorted_annotations:
            # Add text before annotation
            if annotation.position > last_pos:
                text_parts.append(text[last_pos:annotation.position])
            
            # Add SSML markup based on annotation type
            if annotation.type == ProsodyType.PAUSE:
                if annotation.duration:
                    text_parts.append(f'<break time="{annotation.duration}s"/>')
                else:
                    strength_map = {0.2: "weak", 0.4: "medium", 0.8: "strong"}
                    strength = strength_map.get(annotation.strength, "medium")
                    text_parts.append(f'<break strength="{strength}"/>')
            
            elif annotation.type == ProsodyType.EMPHASIS:
                # Handle emphasis by wrapping the next word
                next_word_end = text.find(' ', annotation.position)
                if next_word_end == -1:
                    next_word_end = len(text)
                
                word = text[annotation.position:next_word_end]
                level_map = {0.4: "moderate", 0.6: "strong", 0.8: "strong"}
                level = level_map.get(annotation.strength, "moderate")
                text_parts.append(f'<emphasis level="{level}">{word}</emphasis>')
                last_pos = next_word_end
                continue
            
            last_pos = annotation.position
        
        # Add remaining text
        if last_pos < len(text):
            text_parts.append(text[last_pos:])
        
        ssml.extend(text_parts)
        ssml.append('</speak>')
        
        return ''.join(ssml)


class FastSpeech2TTS:
    """Text-to-Speech using pyttsx3 (system TTS) instead of Coqui TTS"""
    
    def __init__(self, model_name: str = "system_tts"):
        self.model_name = model_name
        self.tts = None
        self._initialize_tts()
    
    def _initialize_tts(self):
        """Initialize TTS engine"""
        try:
            self.tts = pyttsx3.init()
            
            self.tts.setProperty('rate', 100)    
            
            logger.info("pyttsx3 TTS engine initialized successfully")
            
        except Exception as e:
            logger.error(f"Failed to initialize TTS engine: {e}")
            
    
    def synthesize_speech(self, text: str, output_path: str, 
                         ssml_enabled: bool = True) -> Dict[str, Any]:
        """Convert text to speech"""
        try:
            return self._synthesize_with_pyttsx3(text, output_path, ssml_enabled)
                
        except Exception as e:
            logger.error(f"Error synthesizing speech: {e}")
            
    
    def _synthesize_with_pyttsx3(self, text: str, output_path: str, 
                                ssml_enabled: bool) -> Dict[str, Any]:
        """Synthesize speech using pyttsx3"""
        try:
            # Clean SSML tags if present
            if ssml_enabled:
                clean_text = self._clean_ssml(text)
            else:
                clean_text = text
            
            self.tts.save_to_file(clean_text, output_path)
            logger.info(f"Saved successfully at {output_path}")
            # Get basic audio info (estimate)
            duration = len(clean_text) / 10  # Rough estimate: 10 chars per second
            
            return {
                'output_file': output_path,
                'duration': duration,
                'sample_rate': 22050,  # Default estimate
                'method': 'pyttsx3',
                'success': True
            }
            
        except Exception as e:
            logger.error(f"Error with pyttsx3: {e}")
            
    
    def _clean_ssml(self, text: str) -> str:
        """Remove SSML tags for engines that don't support them"""
        import re
        # Remove SSML tags but keep the content
        clean_text = re.sub(r'<[^>]+>', '', text)
        clean_text = re.sub(r'[^a-zA-Z0-9\s.?]', '', clean_text)
        clean_text = re.sub(r'\s+', ' ', clean_text)
        logger.info(f"Final text for speech: {clean_text.strip()}")
        return clean_text.strip()
    
# MAIN BRAILLE TO SPEECH PIPELINE

class BrailleToSpeechConverter:
    """Main pipeline for converting Braille to Speech"""
    
    def __init__(self, config: BrailleToSpeechConfig = None):
        self.config = config or BrailleToSpeechConfig()
        
        # Initialize components
        self.braille_converter = BrailleToTextConverter(self.config)
        self.text_normalizer = TextNormalizer(self.config.language)
        self.tts_engine = FastSpeech2TTS(self.config.tts_model)
        
    def convert_braille_to_speech(self, input_source: str, 
                                output_path: str) -> Dict[str, Any]:
        """Complete pipeline: Braille input to speech output"""
        logger.info(f"Starting Braille to Speech conversion: {input_source}")
        
        try:
            # Step 1: Convert Braille to Text
            logger.info("Step 1: Converting Braille to text...")
            text_result = self.braille_converter.convert_to_text(input_source)
            
            if not text_result['text']:
                 ValueError("No text extracted from Braille input")
            
            logger.info(f"Extracted text: {text_result['text'][:100]}...")
            
            # Step 2: Normalize text and add prosody
            logger.info("Step 2: Normalizing text and adding prosody...")
            normalized_result = self.text_normalizer.normalize_and_annotate(
                text_result['text']
            )
            logger.info(f"SSML content = {normalized_result['ssml_content']}")
            logger.info(f"Normalized text = {normalized_result['normalized_text']}")
            logger.info(f"Prosody enabled = {self.config.prosody_enabled}")
            # Step 3: Convert to speech
            logger.info("Step 3: Converting to speech...")
            speech_result = self.tts_engine.synthesize_speech(
                normalized_result['ssml_content'] if self.config.prosody_enabled 
                else normalized_result['normalized_text'],
                output_path,
                ssml_enabled=self.config.prosody_enabled
            )
            
            # Compile final result
            final_result = {
                'input_source': input_source,
                'braille_conversion': text_result,
                'text_normalization': normalized_result,
                'speech_synthesis': speech_result,
                'pipeline_metadata': {
                    'config': self.config,
                    'timestamp': time.time(),
                    'success': True
                }
            }
            
            logger.info("Braille to Speech conversion completed successfully")
            return final_result
            
        except Exception as e:
            logger.error(f"Error in Braille to Speech conversion: {e}")
            return {
                'input_source': input_source,
                'error': str(e),
                'pipeline_metadata': {
                    'config': self.config,
                    'timestamp': time.time(),
                    'success': False
                }
            }
    
    def convert_electronic_braille(self, braille_file: str, 
                                 output_audio: str) -> Dict[str, Any]:
        """Convert electronic Braille file to speech"""
        # Determine file type
        if braille_file.endswith('.brf'):
            self.config.input_type = BrailleInputType.ELECTRONIC_BRF
        elif braille_file.endswith('.brl'):
            self.config.input_type = BrailleInputType.ELECTRONIC_BRL
        else:
             ValueError("Unsupported electronic Braille format")
        
        return self.convert_braille_to_speech(braille_file, output_audio)
    
    def convert_scanned_braille(self, image_path: str, 
                              output_audio: str) -> Dict[str, Any]:
        """Convert scanned Braille image to speech"""
        self.config.input_type = BrailleInputType.SCANNED_IMAGE
        return self.convert_braille_to_speech(image_path, output_audio)
    
    def batch_convert(self, input_files: List[str], 
                     output_directory: str) -> List[Dict[str, Any]]:
        """Convert multiple Braille files to speech"""
        results = []
        
        for i, input_file in enumerate(input_files):
            try:
                # Generate output filename
                input_path = Path(input_file)
                output_file = Path(output_directory) / f"{input_path.stem}_speech.wav"
                
                # Convert
                result = self.convert_braille_to_speech(str(input_file), str(output_file))
                results.append(result)
                
                logger.info(f"Converted {i+1}/{len(input_files)}: {input_file}")
                
            except Exception as e:
                logger.error(f"Failed to convert {input_file}: {e}")
                results.append({
                    'input_source': input_file,
                    'error': str(e),
                    'success': False
                })
        
        return results

# UTILITY CLASSES AND FUNCTIONS

class BrailleAudioPlayer:
    """Utility class for playing generated audio"""
    
    @staticmethod
    def play_audio(audio_path: str):
        """Play audio file"""
        try:
            import pygame
            pygame.mixer.init()
            pygame.mixer.music.load(audio_path)
            pygame.mixer.music.play()
            
            # Wait for playback to finish
            while pygame.mixer.music.get_busy():
                time.sleep(0.1)
                
        except ImportError:
            logger.warning("pygame not available, cannot play audio")
        except Exception as e:
            logger.error(f"Error playing audio: {e}")

class BrailleValidationTools:
    """Tools for validating Braille conversion quality"""
    
    @staticmethod
    def validate_braille_text_conversion(braille_text: str, 
                                       converted_text: str,
                                       table: str) -> Dict[str, Any]:
        """Validate the quality of Braille to text conversion"""
        try:
            # Round-trip conversion
            back_to_braille = louis.backTranslateString([table], converted_text)
            
            # Calculate similarity
            similarity = BrailleValidationTools._calculate_similarity(
                braille_text, back_to_braille
            )
            
            return {
                'similarity_score': similarity,
                'is_valid': similarity > 0.8,
                'original_braille': braille_text,
                'round_trip_braille': back_to_braille,
                'converted_text': converted_text
            }
            
        except Exception as e:
            return {
                'similarity_score': 0.0,
                'is_valid': False,
                'error': str(e)
            }
    
    @staticmethod
    def _calculate_similarity(str1: str, str2: str) -> float:
        """Calculate similarity between two strings"""
        if not str1 and not str2:
            return 1.0
        if not str1 or not str2:
            return 0.0
        
        # Simple character-level similarity
        matches = sum(c1 == c2 for c1, c2 in zip(str1, str2))
        max_len = max(len(str1), len(str2))
        
        return matches / max_len if max_len > 0 else 0.0

# DEMO AND EXAMPLE USAGE

def demo_braille_to_speech():
    """Demonstration of the Braille to Speech system"""
    
    print("=== Braille to Speech Conversion Demo ===")
    
    # Initialize with custom configuration
    config = BrailleToSpeechConfig(
        input_type=BrailleInputType.ELECTRONIC_BRF,
        braille_table="unicode.dis,en-ueb-g1.ctb",
        confidence_threshold=0.8,
        tts_model="tts_models/en/ljspeech/tacotron2-DDC",
        prosody_enabled=True,
        output_format="wav"
    )
    
    converter = BrailleToSpeechConverter(config)
    
    # Demo 1: Create sample Braille text for testing
    print("Demo 1: Converting sample Braille text to speech")
    sample_text = "Hello world! This is a test of the Braille to speech system."
    
    # Convert text to Braille first (for demonstration)
    try:
        sample_braille = louis.translateString([config.braille_table], sample_text)
        print(f"Sample text: {sample_text}")
        print(f"Braille representation: {sample_braille}")
        
        # Save sample Braille to file
        sample_brf_file = "sample_demo.brf"
        with open(sample_brf_file, 'w', encoding='utf-8') as f:
            f.write(sample_braille)
        
        # Convert back to speech
        output_audio = "demo_output_1.wav"
        result = converter.convert_electronic_braille(sample_brf_file, output_audio)
        
        """ if result['pipeline_metadata']['success']:
            print(f"✓ Conversion successful!")
            print(f"Original Braille: {result['braille_conversion']['braille_content'][:50]}...")
            print(f"Extracted text: {result['braille_conversion']['text']}")
            print(f"Normalized text: {result['text_normalization']['normalized_text']}")
            print(f"Prosody annotations: {len(result['text_normalization']['prosody_annotations'])} annotations")
            print(f"Audio saved to: {result['speech_synthesis']['output_file']}")
            print(f"Audio duration: {result['speech_synthesis']['duration']:.2f} seconds")
            
        else:
            print(f"✗ Conversion failed: {result.get('error', 'Unknown error')}") """
        
        # Clean up
        if os.path.exists(sample_brf_file):
            os.remove(sample_brf_file)
            
    except Exception as e:
        print(f"Demo 1 failed: {e}")
    
    print("="*50 + "")

    # Demo 2: Test with different text types
    print("Demo 2: Testing with numbers, dates, and abbreviations")
    complex_text = "Dr. Smith was born on 12/25/1985. He has 25.5 years of experience. Contact him at USA Inc."
    
    try:
        # Convert to Braille
        complex_braille = louis.translateString([config.braille_table], complex_text)
        
        print(f"Copmplex text: {complex_text}")
        print(f"Copmplex Braille representation: {complex_braille}")

        # Save to file
        complex_brf_file = "complex_demo.brf"
        with open(complex_brf_file, 'w', encoding='utf-8') as f:
            f.write(complex_braille)

        # Convert to speech
        complex_output = "demo_output2.wav"
        result = converter.convert_electronic_braille(complex_brf_file, complex_output)
        
        """ if result['pipeline_metadata']['success']:
            print(f"✓ Conversion successful!")
            print(f"Original Braille: {result['braille_conversion']['braille_content'][:50]}...")
            print(f"Extracted text: {result['braille_conversion']['text']}")
            print(f"Normalized text: {result['text_normalization']['normalized_text']}")
            print(f"Prosody annotations: {len(result['text_normalization']['prosody_annotations'])} annotations")
            print(f"Audio saved to: {result['speech_synthesis']['output_file']}")
            print(f"Audio duration: {result['speech_synthesis']['duration']:.2f} seconds")
            
            
            # Show some prosody annotations
            for i, annotation in enumerate(result['text_normalization']['prosody_annotations'][:3]):
                print(f"  Annotation {i+1}: {annotation.type.value} at position {annotation.position}")
            
            print(f"SSML content preview: {result['text_normalization']['ssml_content'][:100]}...") """
            
        # Clean up
        if os.path.exists(complex_brf_file):
            os.remove(complex_brf_file)
            
    except Exception as e:
        print(f"Demo 2 failed: {e}")
    
    converter.tts_engine.tts.runAndWait()
    
    if result['pipeline_metadata']['success']:
        return
    
    print("="*50 + " ")
    # Demo 3: Test validation tools
    print("Demo 3: Testing validation tools")
    
    try:
        validation_text = "This is a validation test."
        validation_braille = louis.translateString([config.braille_table], validation_text)
        
        # Test validation
        validation_result = BrailleValidationTools.validate_braille_text_conversion(
            validation_braille, validation_text, config.braille_table
        )
        
        print(f"Validation test:")
        print(f"Original text: {validation_text}")
        print(f"Braille: {validation_braille}")
        print(f"Similarity score: {validation_result['similarity_score']:.3f}")
        print(f"Is valid: {validation_result['is_valid']}")
        
    except Exception as e:
        print(f"Demo 3 failed: {e}")
    
    print("="*50 + " ")
    
    # Demo 4: Test scanned image processing (simulated)
    print("Demo 4: Scanned image processing simulation")
    print("Note: This demo simulates scanned image processing without actual image files")
    
    try:
        # Create a simple synthetic Braille pattern for demonstration
        print("Simulating Braille cell detection...")
        
        # Create sample Braille cells
        sample_cells = [
            BrailleCell(dots=[1, 2], confidence=0.95, position=(10, 20)),
            BrailleCell(dots=[1, 4, 5], confidence=0.88, position=(25, 20)),
            BrailleCell(dots=[1, 2, 4], confidence=0.92, position=(40, 20)),
        ]
        
        print(f"Detected {len(sample_cells)} Braille cells:")
        for i, cell in enumerate(sample_cells):
            print(f"  Cell {i+1}: dots {cell.dots}, confidence {cell.confidence:.2f}")
        
        # Convert cells to Braille text
        braille_chars = []
        for cell in sample_cells:
            # Convert dots to Unicode Braille pattern
            base = 0x2800
            dot_values = {1: 0x01, 2: 0x02, 3: 0x04, 4: 0x08, 5: 0x10, 6: 0x20}
            pattern_value = base
            for dot in cell.dots:
                if dot in dot_values:
                    pattern_value += dot_values[dot]
            braille_chars.append(chr(pattern_value))
        
        simulated_braille = ''.join(braille_chars)
        print(f"Reconstructed Braille: {simulated_braille}")
        
        # Translate to text
        translated_text = louis.translateString([config.braille_table], simulated_braille)
        print(f"Translated text: '{translated_text}'")
        
    except Exception as e:
        print(f"Demo 4 failed: {e}")
    
    print("=" + "="*50 + "")
    
    # Demo 5: Batch processing simulation
    print("Demo 5: Batch processing demonstration")
    
    try:
        # Create multiple sample files
        batch_texts = [
            "First document for batch processing.",
            "Second document with numbers: 123 and 45.67.",
            "Third document with date: January 1st, 2024."
        ]
        
        batch_files = []
        output_dir = "batch_output"
        os.makedirs(output_dir, exist_ok=True)
        
        # Create sample BRF files
        for i, text in enumerate(batch_texts):
            filename = f"batch_sample_{i+1}.brf"
            braille_content = louis.translateString([config.braille_table], text)
            
            with open(filename, 'w', encoding='utf-8') as f:
                f.write(braille_content)
            
            batch_files.append(filename)
        
        print(f"Created {len(batch_files)} sample files for batch processing")
        
        # Process batch
        batch_results = converter.batch_convert(batch_files, output_dir)
        
        print("Batch processing results:")
        for i, result in enumerate(batch_results):
            if result.get('pipeline_metadata', {}).get('success', False):
                print(f"File {i+1}: ✓ Success")
                print(f"Text: {result['braille_conversion']['text']}")
                print(f"Audio: {result['speech_synthesis']['output_file']}")
            else:
                print(f"File {i+1}: ✗ Failed - {result.get('error', 'Unknown error')}")
        
        # Clean up batch files
        for filename in batch_files:
            if os.path.exists(filename):
                os.remove(filename)
        
    except Exception as e:
        print(f"Demo 5 failed: {e}")
    
    print("=" + "="*50 + "")
    print("Demo completed! Check the generated audio files.")
    print("Note: Some features may require additional setup (TTS models, audio libraries, etc.)")


if __name__ == "__main__":
    demo_braille_to_speech()
             