import numpy as np
import sounddevice as sd
import soundfile as sf
import tempfile
import threading
import queue
from faster_whisper import WhisperModel
import time
import os
import sys
import csv
import time

model_size = "base"
model = WhisperModel(model_size, device="cpu")

def main():
    csv_file = "/Users/INY5133/Desktop/OM/Projects/speechbraille3D-performanceCheck/cv-valid-test-braille.csv"
    output_file = "/Users/INY5133/Desktop/OM/Projects/speechbraille3D-performanceCheck/performance-test-for-braille.csv"
    with open(csv_file, mode="r", newline="", encoding="utf-8") as infile, \
         open(output_file, mode="w", newline="", encoding="utf-8") as outfile:
        
        reader = csv.reader(infile)
        writer = csv.writer(outfile)
        rowCounter = 1
        for row in reader:
            if rowCounter == 1:
                rowCounter = rowCounter +1
                continue
            audio_path = "/Users/INY5133/Desktop/OM/Projects/speechbraille3D-performanceCheck/cv-valid-test-braille/"+row[0]+".wav"
            try:
                    start = time.time()
                    segments, info = model.transcribe(audio_path)
                    finaltext = ""
                    for segment in segments:
                        finaltext = finaltext + segment.text
                    end = time.time()
                    duration_ms = round((end - start) * 1000, 2)
                    row.append(finaltext)
                    #row.append(duration_ms)
                    writer.writerow(row)
                    rowCounter = rowCounter+1
                    if rowCounter % 100 == 0:
                        print(rowCounter)
                        
            except Exception as e:
                    print(f"Error transcribing {audio_path}: {e}")
                    writer.writerow(row)


if __name__ == "__main__":
    main()            

