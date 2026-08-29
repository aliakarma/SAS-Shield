import pandas as pd
import os

def load_and_summarize():
    # Locate data file relative to this script
    script_dir = os.path.dirname(os.path.abspath(__file__))
    csv_path = os.path.join(script_dir, "..", "data", "qualitative_synthesis_coding_sheets.csv")
    
    if not os.path.exists(csv_path):
        print(f"Error: Could not find CSV at {csv_path}")
        return
        
    # Load dataset
    df = pd.read_csv(csv_path)
    print(f"Successfully loaded literature database with {len(df)} papers.\n")
    
    # Print summary statistics
    print("--- Distribution by SSDP Loop Stage ---")
    print(df["SSDP Loop Stage"].value_counts())
    print("\n--- Distribution by V&V Method Category ---")
    print(df["V&V Method Category"].value_counts())
    print("\n--- Distribution by SCI Applicability ---")
    print(df["SCI Applicability"].value_counts())
    
    # Print first 5 rows
    print("\n--- First 5 Entries ---")
    print(df[["Key", "Author(s)", "Year", "SSDP Loop Stage"]].head())

if __name__ == '__main__':
    load_and_summarize()