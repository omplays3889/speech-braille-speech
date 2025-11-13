import csv
import re

def normalize(sentence: str) -> list[str]:
    """Remove special characters, lowercase, and split into words."""
    # keep only letters, numbers, and spaces
    cleaned = re.sub(r'[^a-zA-Z0-9\s]', '', sentence)
    return cleaned.lower().split()

def compare_words(csv_file, output_file):
    with open(csv_file, mode="r", newline="", encoding="utf-8") as infile, \
         open(output_file, mode="w", newline="", encoding="utf-8") as outfile:
        
        reader = csv.reader(infile)
        writer = csv.writer(outfile)

        for row in reader:
            if len(row) == 4:  # make sure col1 and col8 exist
                #print(row[1])
                #print(row[8])
                #print(len(row))
                
                words1 = normalize(row[2])
                words2 = normalize(row[3])
                
                max_len = max(len(words1), len(words2))
                mismatches = 0;
                for i in range(max_len):
                    # compare word by word up to the longer length
                    wordA = words1[i] if i < len(words1) else None
                    wordB = words2[i] if i < len(words2) else None
                    if wordA != wordB :
                        mismatches += 1

                # put mismatch count into column 8 (index 7)
                row.append(str(mismatches))
                row.append(str(max_len))
            writer.writerow(row)

if __name__ == "__main__":
    compare_words("/Users/INY5133/Desktop/OM/Projects/speechbraille3D-performanceCheck/performance-test-for-braille.csv", "compare-braille.csv")