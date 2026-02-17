import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score

print("\n==============================================")
print("      COMPLETE REGRESSION ANALYSIS")
print("==============================================\n")

# ============================================================
# FUNCTION TO RUN ALL REGRESSION TYPES
# ============================================================

def run_regressions(X_simple, X_multiple, y, dataset_name):
    print(f"\n===== {dataset_name} =====\n")

    # ---------------- SIMPLE LINEAR ----------------
    X_train, X_test, y_train, y_test = train_test_split(
        X_simple, y, test_size=0.2, random_state=42
    )

    model_simple = LinearRegression()
    model_simple.fit(X_train, y_train)
    y_pred_simple = model_simple.predict(X_test)

    print("Simple Linear R2:", r2_score(y_test, y_pred_simple))

    # ---------------- MULTIPLE LINEAR ----------------
    X_train, X_test, y_train, y_test = train_test_split(
        X_multiple, y, test_size=0.2, random_state=42
    )

    model_multiple = LinearRegression()
    model_multiple.fit(X_train, y_train)
    y_pred_multiple = model_multiple.predict(X_test)

    print("Multiple Linear R2:", r2_score(y_test, y_pred_multiple))

    # ---------------- POLYNOMIAL (Simple Non-Linear) ----------------
    poly = PolynomialFeatures(degree=2)

    X_poly_simple = poly.fit_transform(X_simple)

    X_train, X_test, y_train, y_test = train_test_split(
        X_poly_simple, y, test_size=0.2, random_state=42
    )

    model_poly_simple = LinearRegression()
    model_poly_simple.fit(X_train, y_train)
    y_pred_poly_simple = model_poly_simple.predict(X_test)

    print("Polynomial (Simple Non-Linear) R2:", r2_score(y_test, y_pred_poly_simple))

    # ---------------- MULTIPLE NON-LINEAR ----------------
    X_poly_multiple = poly.fit_transform(X_multiple)

    X_train, X_test, y_train, y_test = train_test_split(
        X_poly_multiple, y, test_size=0.2, random_state=42
    )

    model_poly_multiple = LinearRegression()
    model_poly_multiple.fit(X_train, y_train)
    y_pred_poly_multiple = model_poly_multiple.predict(X_test)

    print("Multiple Non-Linear R2:", r2_score(y_test, y_pred_poly_multiple))

    print("\n----------------------------------------------\n")


# ============================================================
# ================== AMES HOUSING ============================
# ============================================================

ames = pd.read_csv("train.csv")

ames_features = ['GrLivArea', 'OverallQual', 'GarageArea', 'TotalBsmtSF']
ames = ames[ames_features + ['SalePrice']].dropna()

X_simple_ames = ames[['GrLivArea']]
X_multiple_ames = ames[ames_features]
y_ames = ames['SalePrice']

run_regressions(X_simple_ames, X_multiple_ames, y_ames, "AMES HOUSING DATASET")


# ============================================================
# ================== NYC TAXI ================================
# ============================================================

nyc = pd.read_csv("taxi_tripdata.csv", low_memory=False)

# Convert datetime
nyc['lpep_pickup_datetime'] = pd.to_datetime(nyc['lpep_pickup_datetime'])
nyc['lpep_dropoff_datetime'] = pd.to_datetime(nyc['lpep_dropoff_datetime'])

# Create trip duration
nyc['trip_duration'] = (
    nyc['lpep_dropoff_datetime'] - nyc['lpep_pickup_datetime']
).dt.total_seconds() / 60

# Remove unrealistic values
nyc = nyc[(nyc['trip_duration'] > 0) & (nyc['trip_duration'] <= 180)]

# Drop null fares
nyc = nyc.dropna(subset=['fare_amount', 'trip_distance'])

# Create hour feature
nyc['pickup_hour'] = nyc['lpep_pickup_datetime'].dt.hour

# Fill passenger_count if missing
if 'passenger_count' in nyc.columns:
    nyc['passenger_count'].fillna(nyc['passenger_count'].median(), inplace=True)

nyc_features = ['trip_distance', 'passenger_count', 'pickup_hour']

X_simple_nyc = nyc[['trip_distance']]
X_multiple_nyc = nyc[nyc_features]
y_nyc = nyc['fare_amount']

run_regressions(X_simple_nyc, X_multiple_nyc, y_nyc, "NYC TAXI DATASET")

print("==============================================")
print("        REGRESSION ANALYSIS COMPLETE")
print("==============================================\n")
