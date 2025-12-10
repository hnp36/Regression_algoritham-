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
cleaned_dataframes = []  # Store all cleaned dataframes for merging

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
    
    # Add source file column to track origin
    base_name = os.path.basename(file).replace(".csv", "")
    df['source_file'] = base_name
    
    # Store cleaned dataframe for merging
    cleaned_dataframes.append(df)
    
    # -----------------------------
    # Generate Dataset Statistics
    # -----------------------------
    
    # Basic information
    stats = {
        'File Name': base_name,
        'Original Record Count': original_record_count,
        'Cleaned Record Count': len(df),
        'Records Removed': original_record_count - len(df),
        'Duplicates Removed': duplicates_removed,
        'Total Features': len(df.columns) - 1,  # Exclude source_file column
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
    report_lines.append(f"Total Features (Columns): {len(df.columns) - 1}")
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
# MERGE ALL CLEANED FILES
# -----------------------------
print("\n" + "=" * 80)
print("MERGING ALL CLEANED FILES...")
print("=" * 80)

if cleaned_dataframes:
    # Merge all cleaned dataframes
    merged_df = pd.concat(cleaned_dataframes, ignore_index=True)
    
    # Remove duplicates across all files (global deduplication)
    before_global_dedup = len(merged_df)
    merged_df = merged_df.drop_duplicates(subset=['video_id'], keep='first')
    global_duplicates_removed = before_global_dedup - len(merged_df)
    
    print(f"Total records after merging: {before_global_dedup:,}")
    print(f"Records after global deduplication: {len(merged_df):,}")
    print(f"Global duplicates removed: {global_duplicates_removed:,}")
    
    # Save merged file
    merged_file = os.path.join(cleaned_folder, "MERGED_ALL_FILES_cleaned.xlsx")
    merged_df.to_excel(merged_file, index=False)
    print(f"\nMerged file saved: {merged_file}")
    
    # -----------------------------
    # Generate Comprehensive Statistics for Merged Data
    # -----------------------------
    print("\nGenerating comprehensive statistics for merged data...")
    
    # Get column types
    merged_numeric_cols = merged_df.select_dtypes(include=['int64', 'float64']).columns
    merged_text_cols = merged_df.select_dtypes(include=['object']).columns
    # Exclude source_file from text columns for some analyses
    merged_text_cols_no_source = [col for col in merged_text_cols if col != 'source_file']
    
    # Create Excel writer for multi-sheet workbook
    stats_excel_file = os.path.join(reports_folder, "MERGED_COMPREHENSIVE_STATISTICS.xlsx")
    
    with pd.ExcelWriter(stats_excel_file, engine='openpyxl') as writer:
        
        # ===== SHEET 1: Overview Summary =====
        overview_data = {
            'Metric': [
                'Total Records',
                'Total Features',
                'Numeric Features',
                'Text Features',
                'Source Files',
                'Global Duplicates Removed',
                'Date Range Start',
                'Date Range End',
                'Data Completeness %'
            ],
            'Value': [
                len(merged_df),
                len(merged_df.columns) - 1,  # Exclude source_file
                len(merged_numeric_cols),
                len(merged_text_cols_no_source),
                merged_df['source_file'].nunique(),
                global_duplicates_removed,
                merged_df['publish_time'].min() if 'publish_time' in merged_df.columns else 'N/A',
                merged_df['publish_time'].max() if 'publish_time' in merged_df.columns else 'N/A',
                f"{((merged_df.notna().sum().sum()) / (len(merged_df) * len(merged_df.columns))) * 100:.2f}"
            ]
        }
        overview_df = pd.DataFrame(overview_data)
        overview_df.to_excel(writer, sheet_name='Overview', index=False)
        
        # ===== SHEET 2: Records by Source File =====
        source_summary = merged_df.groupby('source_file').agg({
            'video_id': 'count'
        }).reset_index()
        source_summary.columns = ['Source File', 'Record Count']
        source_summary = source_summary.sort_values('Record Count', ascending=False)
        source_summary.to_excel(writer, sheet_name='Records by Source', index=False)
        
        # ===== SHEET 3: Numeric Features Statistics =====
        if len(merged_numeric_cols) > 0:
            numeric_stats = merged_df[merged_numeric_cols].describe().T
            numeric_stats['Feature Name'] = numeric_stats.index
            numeric_stats['Variance'] = merged_df[merged_numeric_cols].var()
            numeric_stats['Skewness'] = merged_df[merged_numeric_cols].skew()
            numeric_stats['Kurtosis'] = merged_df[merged_numeric_cols].kurtosis()
            
            # Reorder columns
            cols = ['Feature Name', 'count', 'mean', 'std', 'min', '25%', '50%', '75%', 'max', 'Variance', 'Skewness', 'Kurtosis']
            numeric_stats = numeric_stats[cols]
            numeric_stats.columns = ['Feature Name', 'Count', 'Mean', 'Std Dev', 'Min', '25th Percentile', 
                                     'Median', '75th Percentile', 'Max', 'Variance', 'Skewness', 'Kurtosis']
            numeric_stats.to_excel(writer, sheet_name='Numeric Statistics', index=False)
        
        # ===== SHEET 4: Text Features Summary =====
        if len(merged_text_cols_no_source) > 0:
            text_stats_data = []
            for col in merged_text_cols_no_source:
                text_stats_data.append({
                    'Feature Name': col,
                    'Unique Values': merged_df[col].nunique(),
                    'Most Common Value': merged_df[col].mode()[0] if len(merged_df[col].mode()) > 0 else 'N/A',
                    'Most Common Count': merged_df[col].value_counts().iloc[0] if len(merged_df[col]) > 0 else 0,
                    'Missing Values': merged_df[col].isnull().sum(),
                    'Missing %': f"{(merged_df[col].isnull().sum() / len(merged_df)) * 100:.2f}"
                })
            text_stats_df = pd.DataFrame(text_stats_data)
            text_stats_df.to_excel(writer, sheet_name='Text Features Summary', index=False)
        
        # ===== SHEET 5: Missing Values Analysis =====
        missing_data = []
        for col in merged_df.columns:
            missing_count = merged_df[col].isnull().sum()
            if missing_count > 0:
                missing_data.append({
                    'Feature Name': col,
                    'Missing Count': missing_count,
                    'Missing Percentage': f"{(missing_count / len(merged_df)) * 100:.2f}",
                    'Data Type': str(merged_df[col].dtype)
                })
        
        if missing_data:
            missing_df = pd.DataFrame(missing_data)
            missing_df = missing_df.sort_values('Missing Count', ascending=False)
            missing_df.to_excel(writer, sheet_name='Missing Values', index=False)
        else:
            no_missing_df = pd.DataFrame({'Message': ['No missing values found in the dataset!']})
            no_missing_df.to_excel(writer, sheet_name='Missing Values', index=False)
        
        # ===== SHEET 6: Top Values for Key Text Features =====
        key_text_features = ['title', 'channel_title', 'category_id'] if all(col in merged_df.columns for col in ['title', 'channel_title', 'category_id']) else merged_text_cols_no_source[:3]
        
        top_values_data = []
        for col in key_text_features:
            if col in merged_df.columns:
                top_10 = merged_df[col].value_counts().head(10)
                for idx, (value, count) in enumerate(top_10.items(), 1):
                    top_values_data.append({
                        'Feature': col,
                        'Rank': idx,
                        'Value': str(value)[:100],  # Truncate long values
                        'Count': count,
                        'Percentage': f"{(count / len(merged_df)) * 100:.2f}"
                    })
        
        if top_values_data:
            top_values_df = pd.DataFrame(top_values_data)
            top_values_df.to_excel(writer, sheet_name='Top Values', index=False)
        
        # ===== SHEET 7: Correlation Matrix (if numeric columns exist) =====
        if len(merged_numeric_cols) > 1:
            correlation_matrix = merged_df[merged_numeric_cols].corr()
            correlation_matrix.to_excel(writer, sheet_name='Correlation Matrix')
        
        # ===== SHEET 8: Feature List =====
        feature_list_data = []
        for col in merged_df.columns:
            if col != 'source_file':
                feature_list_data.append({
                    'Feature Name': col,
                    'Data Type': str(merged_df[col].dtype),
                    'Non-Null Count': merged_df[col].notna().sum(),
                    'Null Count': merged_df[col].isnull().sum(),
                    'Unique Values': merged_df[col].nunique(),
                    'Memory Usage (KB)': f"{merged_df[col].memory_usage(deep=True) / 1024:.2f}"
                })
        
        feature_list_df = pd.DataFrame(feature_list_data)
        feature_list_df.to_excel(writer, sheet_name='Feature List', index=False)
    
    print(f"Comprehensive statistics saved: {stats_excel_file}")
    
    # Generate detailed text report for merged data
    merged_report_lines = []
    merged_report_lines.append("=" * 80)
    merged_report_lines.append("COMPREHENSIVE ANALYSIS REPORT: MERGED DATASET")
    merged_report_lines.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    merged_report_lines.append("=" * 80)
    merged_report_lines.append("")
    
    merged_report_lines.append("1. DATASET OVERVIEW")
    merged_report_lines.append("-" * 80)
    merged_report_lines.append(f"Total Records:              {len(merged_df):,}")
    merged_report_lines.append(f"Total Features:             {len(merged_df.columns) - 1}")
    merged_report_lines.append(f"Numeric Features:           {len(merged_numeric_cols)}")
    merged_report_lines.append(f"Text Features:              {len(merged_text_cols_no_source)}")
    merged_report_lines.append(f"Source Files Merged:        {merged_df['source_file'].nunique()}")
    merged_report_lines.append(f"Global Duplicates Removed:  {global_duplicates_removed:,}")
    merged_report_lines.append("")
    
    merged_report_lines.append("2. RECORDS BY SOURCE FILE")
    merged_report_lines.append("-" * 80)
    for source, count in source_summary.values:
        pct = (count / len(merged_df)) * 100
        merged_report_lines.append(f"{source}: {count:,} records ({pct:.2f}%)")
    merged_report_lines.append("")
    
    merged_report_lines.append("3. NUMERIC FEATURES SUMMARY")
    merged_report_lines.append("-" * 80)
    for col in merged_numeric_cols:
        merged_report_lines.append(f"\n{col}:")
        merged_report_lines.append(f"  Count:              {merged_df[col].notna().sum():,}")
        merged_report_lines.append(f"  Mean:               {merged_df[col].mean():.2f}")
        merged_report_lines.append(f"  Standard Deviation: {merged_df[col].std():.2f}")
        merged_report_lines.append(f"  Median:             {merged_df[col].median():.2f}")
        merged_report_lines.append(f"  Min:                {merged_df[col].min():.2f}")
        merged_report_lines.append(f"  Max:                {merged_df[col].max():.2f}")
        merged_report_lines.append(f"  Range:              {merged_df[col].max() - merged_df[col].min():.2f}")
    merged_report_lines.append("")
    
    merged_report_lines.append("4. DATA QUALITY ASSESSMENT")
    merged_report_lines.append("-" * 80)
    completeness = ((merged_df.notna().sum().sum()) / (len(merged_df) * len(merged_df.columns))) * 100
    merged_report_lines.append(f"Overall Completeness:  {completeness:.2f}%")
    merged_report_lines.append(f"Quality Rating:        {'Excellent' if completeness > 95 else 'Good' if completeness > 85 else 'Fair' if completeness > 75 else 'Poor'}")
    merged_report_lines.append("")
    
    merged_report_lines.append("=" * 80)
    merged_report_lines.append("END OF REPORT")
    merged_report_lines.append("=" * 80)
    
    # Save merged data text report
    merged_report_file = os.path.join(reports_folder, "MERGED_ANALYSIS_REPORT.txt")
    with open(merged_report_file, 'w', encoding='utf-8') as f:
        f.write('\n'.join(merged_report_lines))
    
    print(f"Merged data analysis report saved: {merged_report_file}")

# -----------------------------
# Create Overall Summary Report
# -----------------------------
if all_files_summary:
    overall_summary_df = pd.DataFrame(all_files_summary)
    overall_summary_file = os.path.join(reports_folder, "00_INDIVIDUAL_FILES_SUMMARY.xlsx")
    overall_summary_df.to_excel(overall_summary_file, index=False)
    print(f"\nIndividual files summary saved: {overall_summary_file}")

print("\n" + "=" * 80)
print("✓ ALL PROCESSING COMPLETE!")
print("=" * 80)
print(f"✓ Cleaned files saved in:        {cleaned_folder}")
print(f"✓ Analysis reports saved in:     {reports_folder}")
print(f"✓ Merged data file:               MERGED_ALL_FILES_cleaned.xlsx")
print(f"✓ Comprehensive statistics:       MERGED_COMPREHENSIVE_STATISTICS.xlsx")
print("=" * 80)