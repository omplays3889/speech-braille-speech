from google.cloud import speech
import time
import os
import sys
import csv


def transcribe_audio(audio_file: str):
    """Transcribes speech from an audio file using Google Cloud Speech-to-Text."""
    client = speech.SpeechClient()

    # Load audio file
    with open(audio_file, "rb") as f:
        content = f.read()

    # Configure recognition
    audio = speech.RecognitionAudio(content=content)
    config = speech.RecognitionConfig(
        encoding=speech.RecognitionConfig.AudioEncoding.MP3,  # 👈 important
        sample_rate_hertz=16000,  # adjust to your file’s actual rate
        language_code="en-US"
    )

    # Perform transcription
    response = client.recognize(config=config, audio=audio)

    # Final results
    final_text = ""

    for result in response.results:
        final_text += result.alternatives[0].transcript + " "

    final_text = final_text.strip()

    return final_text

def main():
    csv_file = "/Users/INY5133/Desktop/OM/Projects/speechbraille3D/cv-valid-test.csv"
    output_file = "/Users/INY5133/Desktop/OM/Projects/speechbraille3D/cv-valid-test-ouput-google.csv"
    with open(csv_file, mode="r", newline="", encoding="utf-8") as infile, \
         open(output_file, mode="w", newline="", encoding="utf-8") as outfile:
        
        reader = csv.reader(infile)
        writer = csv.writer(outfile)
        rowCounter = 1
        for row in reader:
            if len(row) > 6 and row[5] and row[6]:
                audio_path = "/Users/INY5133/Desktop/OM/Projects/speechbraille3D/"+row[0]
                try:
                    start = time.time()
                    finaltext = transcribe_audio(audio_path)
                
                    end = time.time()
                    duration_ms = round((end - start) * 1000, 2)
                    row.append(duration_ms)
                    writer.writerow(row)
                    rowCounter = rowCounter+1
                    print(rowCounter)
                except Exception as e:
                    print(f"Error transcribing {audio_path}: {e}")
                    writer.writerow(row)
            if rowCounter > 1003:
                break        


if __name__ == "__main__":
    main()            