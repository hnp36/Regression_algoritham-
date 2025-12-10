import pandas as pd
import glob
import os
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score, classification_report, mean_squared_error, r2_score
import matplotlib.pyplot as plt
import numpy as np

# -----------------------------
# Step 1: Load all cleaned CSVs
# -----------------------------
folder_path = "./files/cleaned"
csv_files = glob.glob(os.path.join(folder_path, "*.xlsx"))

df_list = []
for file in csv_files:
    try:
        temp_df = pd.read_excel(file)
        # Extract country from filename (e.g., "US_youtube_trending.xlsx" -> "US")
        country = os.path.basename(file).split('_')[0]
        temp_df['country'] = country
        df_list.append(temp_df)
        print(f"Loaded {file}: {len(temp_df)} records from {country}")
    except Exception as e:
        print(f"Failed to load {file}: {e}")

df = pd.concat(df_list, ignore_index=True)
print(f"\nTotal records loaded: {len(df)}")
print(f"Countries in dataset: {df['country'].unique()}")
print(df.head())

# -----------------------------
# Step 2: Feature Engineering
# -----------------------------
# Create engagement metrics
df['engagement_rate'] = (df['likes'] + df['dislikes'] + df['comment_count']) / df['views']
df['like_ratio'] = df['likes'] / (df['likes'] + df['dislikes'] + 1)  # +1 to avoid division by zero
df['comment_ratio'] = df['comment_count'] / df['views']

# Convert publish_time to datetime if it exists
if 'publish_time' in df.columns:
    df['publish_time'] = pd.to_datetime(df['publish_time'], errors='coerce')
    df['publish_hour'] = df['publish_time'].dt.hour
    df['publish_day_of_week'] = df['publish_time'].dt.dayofweek

# Handle missing values
numeric_cols = ['views', 'likes', 'dislikes', 'comment_count', 'engagement_rate', 
                'like_ratio', 'comment_ratio']
df[numeric_cols] = df[numeric_cols].fillna(0)

# -----------------------------
# Step 3: Create Target Variables
# -----------------------------
# Option 1: Classification - Use view threshold for trending
# Define "high trending" as top 25% of views within each country
df['trending_score'] = df.groupby('country')['views'].rank(pct=True)
df['is_high_trending'] = (df['trending_score'] >= 0.75).astype(int)

# Option 2: Regression - Predict view count or trending score
df['log_views'] = np.log1p(df['views'])  # Log transform for better distribution

print(f"\nHigh trending videos: {df['is_high_trending'].sum()} ({df['is_high_trending'].mean()*100:.2f}%)")

# -----------------------------
# Step 4: Encode Categorical Features
# -----------------------------
label_encoders = {}
categorical_cols = ['channel_title', 'category_id', 'country']

for col in categorical_cols:
    if col in df.columns:
        le = LabelEncoder()
        df[f'{col}_encoded'] = le.fit_transform(df[col].astype(str))
        label_encoders[col] = le

# -----------------------------
# Step 5: Prepare Features
# -----------------------------
feature_cols = [
    'category_id_encoded',
    'country_encoded',
    'likes',
    'dislikes',
    'comment_count',
    'engagement_rate',
    'like_ratio',
    'comment_ratio'
]

# Add time features if available
if 'publish_hour' in df.columns:
    feature_cols.extend(['publish_hour', 'publish_day_of_week'])

# Remove rows with NaN in features or target
df_clean = df[feature_cols + ['is_high_trending', 'log_views']].dropna()
print(f"\nRecords after cleaning: {len(df_clean)}")

X = df_clean[feature_cols]
y_class = df_clean['is_high_trending']
y_reg = df_clean['log_views']

# Train/test split
X_train, X_test, y_train_class, y_test_class = train_test_split(
    X, y_class, test_size=0.2, random_state=42, stratify=y_class
)
_, _, y_train_reg, y_test_reg = train_test_split(
    X, y_reg, test_size=0.2, random_state=42
)

# -----------------------------
# Step 6: Random Forest Classifier
# -----------------------------
print("\n" + "="*60)
print("CLASSIFICATION: Predicting High Trending Videos")
print("="*60)

rf_clf = RandomForestClassifier(
    n_estimators=200,
    max_depth=15,
    min_samples_split=10,
    min_samples_leaf=5,
    random_state=42,
    n_jobs=-1
)

rf_clf.fit(X_train, y_train_class)
y_pred_class = rf_clf.predict(X_test)

print(f"\nClassifier Accuracy: {accuracy_score(y_test_class, y_pred_class):.4f}")
print("\nClassification Report:")
print(classification_report(y_test_class, y_pred_class))


from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

# -----------------------------
# CONFUSION MATRIX
# -----------------------------
cm = confusion_matrix(y_test_class, y_pred_class)

disp = ConfusionMatrixDisplay(confusion_matrix=cm)
disp.plot(cmap="Blues")
plt.title("Confusion Matrix - Random Forest Classifier")
plt.savefig("confusion_matrix.png", dpi=300, bbox_inches='tight')
plt.show()


# Cross-validation score
cv_scores = cross_val_score(rf_clf, X, y_class, cv=5, scoring='accuracy')
print(f"\nCross-Validation Accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std()*2:.4f})")

# -----------------------------
# Step 7: Random Forest Regressor
# -----------------------------
print("\n" + "="*60)
print("REGRESSION: Predicting View Count (Log Scale)")
print("="*60)

rf_reg = RandomForestRegressor(
    n_estimators=200,
    max_depth=15,
    min_samples_split=10,
    min_samples_leaf=5,
    random_state=42,
    n_jobs=-1
)

rf_reg.fit(X_train, y_train_reg)
y_pred_reg = rf_reg.predict(X_test)

print(f"\nRegressor R² Score: {r2_score(y_test_reg, y_pred_reg):.4f}")
print(f"RMSE: {np.sqrt(mean_squared_error(y_test_reg, y_pred_reg)):.4f}")

# -----------------------------
# Step 8: Feature Importance Analysis
# -----------------------------
# Create feature importance dataframe
importance_clf = pd.DataFrame({
    'Feature': feature_cols,
    'Importance_Classifier': rf_clf.feature_importances_,
    'Importance_Regressor': rf_reg.feature_importances_
}).sort_values('Importance_Classifier', ascending=False)

print("\n" + "="*60)
print("FEATURE IMPORTANCE RANKING")
print("="*60)
print(importance_clf.to_string(index=False))

# Save to CSV
importance_clf.to_csv('feature_importance.csv', index=False)
print("\nFeature importance saved to feature_importance.csv")

# -----------------------------
# Step 9: Visualizations
# -----------------------------
# 1. Feature Importance Comparison
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# Classifier importance
axes[0].barh(importance_clf['Feature'], importance_clf['Importance_Classifier'], color='skyblue')
axes[0].set_xlabel('Importance Score', fontsize=12)
axes[0].set_ylabel('Feature', fontsize=12)
axes[0].set_title('Feature Importance - Classification\n(Predicting High Trending)', fontsize=14, fontweight='bold')
axes[0].invert_yaxis()

# Regressor importance
axes[1].barh(importance_clf['Feature'], importance_clf['Importance_Regressor'], color='lightcoral')
axes[1].set_xlabel('Importance Score', fontsize=12)
axes[1].set_ylabel('Feature', fontsize=12)
axes[1].set_title('Feature Importance - Regression\n(Predicting View Count)', fontsize=14, fontweight='bold')
axes[1].invert_yaxis()

plt.tight_layout()
plt.savefig("feature_importance_comparison.png", dpi=300, bbox_inches='tight')
print("Feature importance comparison saved as feature_importance_comparison.png")
plt.close()

# 2. Top Features Only
top_n = 8
top_features = importance_clf.head(top_n)

fig, ax = plt.subplots(figsize=(10, 6))
x = np.arange(len(top_features))
width = 0.35

bars1 = ax.bar(x - width/2, top_features['Importance_Classifier'], width, 
               label='Classifier', color='skyblue', edgecolor='black')
bars2 = ax.bar(x + width/2, top_features['Importance_Regressor'], width, 
               label='Regressor', color='lightcoral', edgecolor='black')

ax.set_xlabel('Features', fontsize=12, fontweight='bold')
ax.set_ylabel('Importance Score', fontsize=12, fontweight='bold')
ax.set_title(f'Top {top_n} Features for Predicting YouTube Trending Videos', 
             fontsize=14, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(top_features['Feature'], rotation=45, ha='right')
ax.legend(fontsize=11)
ax.grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig("top_features.png", dpi=300, bbox_inches='tight')
print("Top features chart saved as top_features.png")
plt.close()

# 3. Cross-country analysis
if 'country_encoded' in feature_cols:
    country_importance_idx = feature_cols.index('country_encoded')
    country_importance = rf_clf.feature_importances_[country_importance_idx]
    print(f"\nCountry feature importance: {country_importance:.4f}")
    print("This indicates how much the country itself affects trending probability")

print("\n" + "="*60)
print("ANALYSIS COMPLETE")
print("="*60)
print("\nKey Insights:")
print(f"1. Most important feature for classification: {importance_clf.iloc[0]['Feature']}")
print(f"2. Most important feature for regression: {importance_clf.iloc[importance_clf['Importance_Regressor'].argmax()]['Feature']}")
print(f"3. Model can predict high trending videos with {accuracy_score(y_test_class, y_pred_class)*100:.2f}% accuracy")
print(f"4. Model explains {r2_score(y_test_reg, y_pred_reg)*100:.2f}% of variance in view counts")