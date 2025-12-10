import pandas as pd
import glob
import os

# Folder containing your CSV files
folder_path = "./files"  # adjust if your folder is elsewhere

# Find all CSV files in the folder
csv_files = glob.glob(os.path.join(folder_path, "*.csv"))

# Create a folder to save cleaned files
cleaned_folder = os.path.join(folder_path, "cleaned")
os.makedirs(cleaned_folder, exist_ok=True)

# Loop over each CSV file
for file in csv_files:
    print(f"Processing {file} ...")
    
    # Load CSV with encoding to avoid Unicode errors
    try:
        df = pd.read_csv(file, encoding='latin1')  # or 'ISO-8859-1', 'cp1252'
    except Exception as e:
        print(f"Failed to read {file}: {e}")
        continue
    
    # -----------------------------
    # Clean missing values
    # -----------------------------
    df = df.dropna(subset=['title', 'views'])  # drop rows missing critical info
    
    numeric_cols = df.select_dtypes(include=['int64', 'float64']).columns
    df[numeric_cols] = df[numeric_cols].fillna(0)
    
    text_cols = df.select_dtypes(include=['object']).columns
    df[text_cols] = df[text_cols].fillna('Unknown')
    
    # -----------------------------
    # Remove duplicates
    # -----------------------------
    df = df.drop_duplicates(subset=['video_id'])  # assuming video_id is unique
    
    # -----------------------------
    # Fix data types
    # -----------------------------
    df[numeric_cols] = df[numeric_cols].apply(pd.to_numeric, errors='coerce').fillna(0)
    
    if 'publish_time' in df.columns:
        df['publish_time'] = pd.to_datetime(df['publish_time'], errors='coerce')
        df['publish_time'] = df['publish_time'].dt.tz_localize(None)
    
    # -----------------------------
    # Save cleaned Excel file
    # -----------------------------
    base_name = os.path.basename(file)
    cleaned_name = os.path.join(cleaned_folder, base_name.replace(".csv", "_cleaned.xlsx"))
    df.to_excel(cleaned_name, index=False)
    
    print(f"Saved cleaned file as {cleaned_name}\n")

print("All CSV files in 'files' folder have been cleaned!")
