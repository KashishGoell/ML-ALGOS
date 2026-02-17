import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler

# ==============================
# 1. LOAD DATASET
# ==============================

df = pd.read_csv("taxi_tripdata.csv", low_memory=False)

print("Initial Shape:", df.shape)
print("\nMissing Values Before Cleaning:\n", df.isnull().sum())


# ==============================
# 2. DATA CLEANING
# ==============================

# Drop completely empty column
if 'ehail_fee' in df.columns:
    df.drop(columns=['ehail_fee'], inplace=True)

# Convert datetime columns
df['lpep_pickup_datetime'] = pd.to_datetime(df['lpep_pickup_datetime'])
df['lpep_dropoff_datetime'] = pd.to_datetime(df['lpep_dropoff_datetime'])

# Create trip duration (minutes)
df['trip_duration'] = (
    df['lpep_dropoff_datetime'] - df['lpep_pickup_datetime']
).dt.total_seconds() / 60

# Remove unrealistic trip durations
df = df[(df['trip_duration'] > 0) & (df['trip_duration'] <= 180)]

# Fill missing passenger_count with median
if 'passenger_count' in df.columns:
    df['passenger_count'].fillna(df['passenger_count'].median(), inplace=True)

# Drop remaining rows with missing critical values
df.dropna(subset=['trip_distance', 'fare_amount'], inplace=True)


# ==============================
# 3. FEATURE ENGINEERING
# ==============================

# Extract useful time-based features
df['pickup_hour'] = df['lpep_pickup_datetime'].dt.hour
df['pickup_day'] = df['lpep_pickup_datetime'].dt.dayofweek

# Drop original datetime columns (optional for ML)
df.drop(columns=['lpep_pickup_datetime', 'lpep_dropoff_datetime'], inplace=True)


# ==============================
# 4. ENCODE CATEGORICAL FEATURES
# ==============================

categorical_cols = ['store_and_fwd_flag', 'payment_type', 'trip_type']

label_encoder = LabelEncoder()

for col in categorical_cols:
    if col in df.columns:
        df[col] = df[col].astype(str)   # Convert to string
        df[col] = label_encoder.fit_transform(df[col])


# ==============================
# 5. FEATURE SCALING
# ==============================

scaler = StandardScaler()

numerical_cols = ['trip_distance', 'fare_amount', 'trip_duration', 'passenger_count']

for col in numerical_cols:
    if col in df.columns:
        df[col] = scaler.fit_transform(df[[col]])


# ==============================
# 6. FINAL OUTPUT
# ==============================

print("\nShape After Cleaning & Preprocessing:", df.shape)
print("\nSample Processed Data:\n", df.head())

# Save final processed dataset
df.to_csv("nyc_taxi_processed.csv", index=False)

print("\n✅ Preprocessing Complete. File saved as nyc_taxi_processed.csv")
