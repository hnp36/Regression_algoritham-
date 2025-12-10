import pandas as pd
import glob
import os
from datetime import datetime

# Folder containing your CSV files
folder_path = "./files"  # adjust if your folder is elsewhere

# Find all CSV files in the folder
csv_files = glob.glob(os.path.join(folder_path, "*.csv"))

# Create folders to save cleaned files and reports
cleaned_folder = os.path.join(folder_path, "cleaned")
reports_folder = os.path.join(folder_path, "reports")
os.makedirs(cleaned_folder, exist_ok=True)
os.makedirs(reports_folder, exist_ok=True)

# Store summary statistics for all files
all_files_summary = []

# Loop over each CSV file
for file in csv_files:
    print(f"Processing {file} ...")
    
    # Load CSV with encoding to avoid Unicode errors
    try:
        df_original = pd.read_csv(file, encoding='latin1')  # or 'ISO-8859-1', 'cp1252'
    except Exception as e:
        print(f"Failed to read {file}: {e}")
        continue
    
    # Store original record count
    original_record_count = len(df_original)
    
    # -----------------------------
    # Clean missing values
    # -----------------------------
    df = df_original.dropna(subset=['title', 'views'])  # drop rows missing critical info
    
    numeric_cols = df.select_dtypes(include=['int64', 'float64']).columns
    df[numeric_cols] = df[numeric_cols].fillna(0)
    
    text_cols = df.select_dtypes(include=['object']).columns
    df[text_cols] = df[text_cols].fillna('Unknown')
    
    # -----------------------------
    # Remove duplicates
    # -----------------------------
    before_dedup = len(df)
    df = df.drop_duplicates(subset=['video_id'])  # assuming video_id is unique
    duplicates_removed = before_dedup - len(df)
    
    # -----------------------------
    # Fix data types
    # -----------------------------
    df[numeric_cols] = df[numeric_cols].apply(pd.to_numeric, errors='coerce').fillna(0)
    
    if 'publish_time' in df.columns:
        df['publish_time'] = pd.to_datetime(df['publish_time'], errors='coerce')
        df['publish_time'] = df['publish_time'].dt.tz_localize(None)
    
    # -----------------------------
    # Generate Dataset Statistics
    # -----------------------------
    base_name = os.path.basename(file).replace(".csv", "")
    
    # Basic information
    stats = {
        'File Name': base_name,
        'Original Record Count': original_record_count,
        'Cleaned Record Count': len(df),
        'Records Removed': original_record_count - len(df),
        'Duplicates Removed': duplicates_removed,
        'Total Features': len(df.columns),
        'Numeric Features': len(numeric_cols),
        'Text Features': len(text_cols)
    }
    
    # Create detailed report
    report_lines = []
    report_lines.append("=" * 80)
    report_lines.append(f"DATASET ANALYSIS REPORT: {base_name}")
    report_lines.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    report_lines.append("=" * 80)
    report_lines.append("")
    
    # 1. Basic Information
    report_lines.append("1. BASIC INFORMATION")
    report_lines.append("-" * 80)
    report_lines.append(f"Original Record Count:    {original_record_count:,}")
    report_lines.append(f"Cleaned Record Count:     {len(df):,}")
    report_lines.append(f"Records Removed:          {original_record_count - len(df):,}")
    report_lines.append(f"Duplicates Removed:       {duplicates_removed:,}")
    report_lines.append(f"Total Features (Columns): {len(df.columns)}")
    report_lines.append("")
    
    # 2. Feature Information
    report_lines.append("2. FEATURE INFORMATION")
    report_lines.append("-" * 80)
    report_lines.append(f"Numeric Features ({len(numeric_cols)}): {', '.join(numeric_cols)}")
    report_lines.append(f"Text Features ({len(text_cols)}):    {', '.join(text_cols)}")
    report_lines.append("")
    
    # 3. Missing Values Analysis
    report_lines.append("3. MISSING VALUES (After Cleaning)")
    report_lines.append("-" * 80)
    missing_values = df.isnull().sum()
    if missing_values.sum() > 0:
        for col in missing_values[missing_values > 0].index:
            pct = (missing_values[col] / len(df)) * 100
            report_lines.append(f"{col}: {missing_values[col]:,} ({pct:.2f}%)")
    else:
        report_lines.append("No missing values found!")
    report_lines.append("")
    
    # 4. Numeric Features Statistics
    if len(numeric_cols) > 0:
        report_lines.append("4. NUMERIC FEATURES STATISTICS")
        report_lines.append("-" * 80)
        
        for col in numeric_cols:
            report_lines.append(f"\n{col}:")
            report_lines.append(f"  Mean:              {df[col].mean():.2f}")
            report_lines.append(f"  Standard Deviation: {df[col].std():.2f}")
            report_lines.append(f"  Median:            {df[col].median():.2f}")
            report_lines.append(f"  Min:               {df[col].min():.2f}")
            report_lines.append(f"  Max:               {df[col].max():.2f}")
            report_lines.append(f"  25th Percentile:   {df[col].quantile(0.25):.2f}")
            report_lines.append(f"  75th Percentile:   {df[col].quantile(0.75):.2f}")
        
        report_lines.append("")
    
    # 5. Text Features Statistics
    if len(text_cols) > 0:
        report_lines.append("5. TEXT FEATURES STATISTICS")
        report_lines.append("-" * 80)
        
        for col in text_cols:
            unique_count = df[col].nunique()
            most_common = df[col].value_counts().head(5)
            
            report_lines.append(f"\n{col}:")
            report_lines.append(f"  Unique Values: {unique_count:,}")
            report_lines.append(f"  Most Common Values:")
            for idx, (value, count) in enumerate(most_common.items(), 1):
                pct = (count / len(df)) * 100
                # Truncate long values
                display_value = str(value)[:50] + "..." if len(str(value)) > 50 else str(value)
                report_lines.append(f"    {idx}. '{display_value}': {count:,} ({pct:.2f}%)")
        
        report_lines.append("")
    
    # 6. Data Quality Summary
    report_lines.append("6. DATA QUALITY SUMMARY")
    report_lines.append("-" * 80)
    completeness = ((df.notna().sum().sum()) / (len(df) * len(df.columns))) * 100
    report_lines.append(f"Data Completeness: {completeness:.2f}%")
    report_lines.append(f"Data Quality Score: {'Excellent' if completeness > 95 else 'Good' if completeness > 85 else 'Fair' if completeness > 75 else 'Poor'}")
    report_lines.append("")
    
    report_lines.append("=" * 80)
    report_lines.append("END OF REPORT")
    report_lines.append("=" * 80)
    
    # Save text report
    report_file = os.path.join(reports_folder, f"{base_name}_analysis_report.txt")
    with open(report_file, 'w', encoding='utf-8') as f:
        f.write('\n'.join(report_lines))
    
    print(f"Analysis report saved: {report_file}")
    
    # Save summary statistics to Excel
    summary_df = pd.DataFrame([stats])
    
    # Add detailed statistics for numeric columns
    if len(numeric_cols) > 0:
        numeric_stats = df[numeric_cols].describe().T
        numeric_stats['feature_name'] = numeric_stats.index
        numeric_stats = numeric_stats.reset_index(drop=True)
        
        stats_file = os.path.join(reports_folder, f"{base_name}_numeric_statistics.xlsx")
        numeric_stats.to_excel(stats_file, index=False)
        print(f"Numeric statistics saved: {stats_file}")
    
    # -----------------------------
    # Save cleaned Excel file
    # -----------------------------
    cleaned_name = os.path.join(cleaned_folder, f"{base_name}_cleaned.xlsx")
    df.to_excel(cleaned_name, index=False)
    
    print(f"Saved cleaned file as {cleaned_name}\n")
    
    # Add to overall summary
    all_files_summary.append(stats)

# -----------------------------
# Create Overall Summary Report
# -----------------------------
if all_files_summary:
    overall_summary_df = pd.DataFrame(all_files_summary)
    overall_summary_file = os.path.join(reports_folder, "00_OVERALL_SUMMARY.xlsx")
    overall_summary_df.to_excel(overall_summary_file, index=False)
    print(f"\n{'='*80}")
    print(f"OVERALL SUMMARY saved: {overall_summary_file}")
    print(f"{'='*80}")

print("\n✓ All CSV files in 'files' folder have been cleaned and analyzed!")
print(f"✓ Cleaned files saved in: {cleaned_folder}")
print(f"✓ Analysis reports saved in: {reports_folder}")