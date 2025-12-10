import pandas as pd

# Load CSV
df = pd.read_csv("CAvideos.csv")

# Clean missing values
df = df.dropna(subset=['title', 'views'])
numeric_cols = df.select_dtypes(include=['int64', 'float64']).columns
df[numeric_cols] = df[numeric_cols].fillna(0)
text_cols = df.select_dtypes(include=['object']).columns
df[text_cols] = df[text_cols].fillna('Unknown')

# Remove duplicates
df = df.drop_duplicates()

# Fix data types
df['views'] = pd.to_numeric(df['views'], errors='coerce').fillna(0).astype(int)

# Convert publish_time to datetime and remove timezone
if 'publish_time' in df.columns:
    df['publish_time'] = pd.to_datetime(df['publish_time'], errors='coerce')
    df['publish_time'] = df['publish_time'].dt.tz_localize(None)

# Save to Excel
df.to_excel("CAvideos_cleaned.xlsx", index=False)

print("Data cleaning complete. Saved as 'CAvideos_cleaned.xlsx'")
