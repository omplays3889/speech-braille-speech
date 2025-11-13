
import os
from nltk.corpus import stopwords
import logging
import csv
# NLP libraries
import nltk
from num2words import num2words
import sys

from detect_dots import _detect_dots_in_cell

current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(os.path.dirname(current_dir))
sys.path.insert(0, project_root)

from BrailleToSpeech import BrailleInputType, BrailleToSpeechConfig, BrailleToSpeechConverter, BrailleToTextConverter

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

CSV_FILE = 'scanned_braille_results.csv'

config = BrailleToSpeechConfig(
        input_type=BrailleInputType.SCANNED_IMAGE,
        braille_table="en-us-g2.ctb",
        confidence_threshold=0.8,
        tts_model="tts_models/en/ljspeech/tacotron2-DDC",
        prosody_enabled=True,
        output_format="wav"
        )
converter = BrailleToTextConverter(config)

def append_to_csv(fileName, text):
    with open(CSV_FILE, 'a', newline='', encoding='utf-8') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow([fileName, text])

def createText(filePath: str, fileName: str):
        print(f"convertiing file:{filePath}")
        result = converter._process_scanned_braille(filePath)
        if result['text']:
            print(f"Results :{result['text']}")
            append_to_csv(fileName, result['text'])

def _testData():
    folder = '/Users/INY5133/Desktop/OM/Projects/archive/BrailleDataset/BrailleDataset'  # change this to your folder path
    file_counter = 1
    for filename in os.listdir(folder):
        file_path = os.path.join(folder, filename)
        if os.path.isfile(file_path):
            createText(file_path, filename)
            file_counter = file_counter + 1

def _test():
    result = converter._process_scanned_braille("/Users/INY5133/Desktop/OM/Projects/archive/BrailleDataset/BrailleDataset/z1.JPG0dim.jpg")
    print(result)

if __name__ == "__main__":
    _testData()            

    