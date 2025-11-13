import pandas as pd

def process_csv_with_conditions(input_file, output_file):
    """
    Process CSV with conditional logic based on text content
    """
    # Read CSV
    df = pd.read_csv(input_file)
    
    # Get first two column names
    col1 = df.columns[0]
    col2 = df.columns[1]
    
    # Initialize new columns with empty strings
    df['dim_text'] = ''
    df['dim_col2'] = ''
    df['dim_match'] = 0
    df['rot_text'] = ''
    df['rot_col2'] = ''
    df['rot_match'] = 0
    df['whs_text'] = ''
    df['whs_col2'] = ''
    df['whs_match'] = 0
    
    # Process each row
    for idx, row in df.iterrows():
        text_col1 = str(row[col1]).lower()
        text_col2 = str(row[col2])
        
        # Helper function to check match
        def get_match(text1, text2):
            if text1 and text2:
                return 1 if text1[0].lower() == text2[0].lower() else 0
            return 0
        
        # Check for "dim"
        if 'dim' in text_col1:
            df.at[idx, 'dim_text'] = row[col1]
            df.at[idx, 'dim_col2'] = text_col2
            df.at[idx, 'dim_match'] = get_match(row[col1], text_col2)
        
        # Check for "rot"
        if 'rot' in text_col1:
            df.at[idx, 'rot_text'] = row[col1]
            df.at[idx, 'rot_col2'] = text_col2
            df.at[idx, 'rot_match'] = get_match(row[col1], text_col2)
        
        # Check for "whs"
        if 'whs' in text_col1:
            df.at[idx, 'whs_text'] = row[col1]
            df.at[idx, 'whs_col2'] = text_col2
            df.at[idx, 'whs_match'] = get_match(row[col1], text_col2)
    
    # Save to output file
    df.to_csv(output_file, index=False)
    
    # Print statistics
    dim_count = (df['dim_text'] != '').sum()
    rot_count = (df['rot_text'] != '').sum()
    whs_count = (df['whs_text'] != '').sum()
    
    print(f"Processing complete!")
    print(f"Total rows: {len(df)}")
    print(f"Rows with 'dim': {dim_count}")
    print(f"Rows with 'rot': {rot_count}")
    print(f"Rows with 'whs': {whs_count}")
    print(f"Output saved to: {output_file}")

# Usage
if __name__ == "__main__":
    process_csv_with_conditions("scanned_braille_results.csv", "scanned_braille_results_updated.csv")