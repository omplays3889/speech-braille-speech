import csv
import os
import sys
import louis
import time

current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(os.path.dirname(current_dir))  # 2 levels up
sys.path.insert(0, project_root)

from BrailleToSpeech import BrailleInputType, BrailleToSpeechConfig, BrailleToSpeechConverter

config = BrailleToSpeechConfig(
        input_type=BrailleInputType.ELECTRONIC_BRF,
        braille_table="unicode.dis,en-ueb-g1.ctb",
        confidence_threshold=0.8,
        tts_model="tts_models/en/ljspeech/tacotron2-DDC",
        prosody_enabled=True,
        output_format="wav"
        )
converter = BrailleToSpeechConverter(config)

def createAudios(filePath: str , braille_content: str):
        sample_brf_file = "sample_demo.brf"
        with open(sample_brf_file, 'w', encoding='utf-8') as f:
            f.write(braille_content)
        
        # Convert back to speech
        output_audio = filePath+".wav"
        print(filePath)
        print(braille_content)
        result = converter.convert_electronic_braille(sample_brf_file, output_audio)
        if result['pipeline_metadata']['success']:
            print(f"✓ Conversion successful!")
            return True
        else:
             False   

def prepareTestData():
    csv_file = "/Users/INY5133/Desktop/OM/Projects/speechbraille3D-performanceCheck/cv-valid-test-braille.csv"
    output_file = "/Users/INY5133/Desktop/OM/Projects/speechbraille3D-performanceCheck/cv-valid-test-data-output.csv"
    with open(csv_file, mode="r", newline="", encoding="utf-8") as infile, \
         open(output_file, mode="w", newline="", encoding="utf-8") as outfile:
        start = time.time()
        reader = csv.reader(infile)
        writer = csv.writer(outfile)
        rowCounter = 1
        for row in reader:
                if rowCounter == 1:
                     rowCounter = rowCounter+1
                     continue
                actualText = row[1]
                try:
                    filePath = "/Users/INY5133/Desktop/OM/Projects/speechbraille3D-performanceCheck/cv-valid-test-braille2/"+row[0]
                    success = createAudios(filePath, row[1])
                    #new_row = [brailleText, actualText]
                    #writer.writerow(new_row)
                    rowCounter = rowCounter+1
                    if rowCounter > 1002:
                        break
                    print(rowCounter)
                except Exception as e:
                    print(f"Error transcribing {rowCounter}: {e}")
                    writer.writerow(row)

        print("Waiting for audios files")
        converter.tts_engine.tts.runAndWait()
        end = time.time()
        duration_ms = round((end - start) * 1000, 2)
        print(f"duration in milli seconds: {duration_ms}")
if __name__ == "__main__":
    prepareTestData()