from vosk import Model, KaldiRecognizer
import json
import csv
import subprocess
import time

# -----------------------------
# Configuration
# -----------------------------
MODEL_PATH = "vosk-model-small-en-us-0.15"
SAMPLE_RATE = 16000
CHANNELS = 1

# -----------------------------
# Load Vosk model
# -----------------------------
print("[INFO] Loading Vosk model...")
model = Model(MODEL_PATH)
rec = KaldiRecognizer(model, SAMPLE_RATE)
print("[INFO] Model loaded.")

def transcribe_audio(mp3_file):
    # Decode MP3 -> PCM in one shot
    process = subprocess.Popen(
        ["ffmpeg", "-loglevel", "quiet", "-i", mp3_file,
         "-ar", "16000", "-ac", "1", "-f", "s16le", "-"],
        stdout=subprocess.PIPE
    )

    # Read the entire audio at once
    data = process.stdout.read()
    
    # Feed all audio to Vosk in one go
    rec.AcceptWaveform(data)
    
    # Get final result
    final_result = json.loads(rec.FinalResult())
    return final_result.get("text", "")

def main():
    csv_file = "/Users/INY5133/Desktop/OM/Projects/speechbraille3D/cv-valid-test.csv"
    output_file = "/Users/INY5133/Desktop/OM/Projects/speechbraille3D/cv-valid-test-ouput-vosk.csv"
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
                    if rowCounter % 100 == 0:
                        print(rowCounter)
                except Exception as e:
                    print(f"Error transcribing {audio_path}: {e}")
                    writer.writerow(row)
            
            if rowCounter > 1003:
                break        


if __name__ == "__main__":
    main()            