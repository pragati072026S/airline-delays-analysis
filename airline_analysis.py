import pandas as pd

df = pd.read_csv("data/airlines_delay.csv")
print(df.head())

print(df.info())
print(df.describe())
print(df.isnull().sum())

import matplotlib.pyplot as plt

df['Airline'].value_counts().plot(kind='bar', figsize=(10,5))
plt.title("Number of Flights per Airline")
plt.xlabel("Airline")
plt.ylabel("Count")
plt.savefig("images/flights_per_airline.png")
plt.show()


# Calculate delay counts and rates
airline_delay_stats = df.groupby("Airline")["Class"].agg(
    total_flights="count",
    delayed_flights="sum"
)

# Calculate delay rate
airline_delay_stats["delay_rate"] = (
    airline_delay_stats["delayed_flights"] / airline_delay_stats["total_flights"]
)

print(airline_delay_stats.sort_values("delay_rate", ascending=False))


# --- VISUALIZE DELAY RATE BY AIRLINE ---

plt.figure(figsize=(12,6))
airline_delay_stats["delay_rate"].sort_values(ascending=False).plot(kind="bar", color="tomato")

plt.title("Delay Rate by Airline")
plt.ylabel("Delay Rate (%)")
plt.xlabel("Airline")
plt.tight_layout()
plt.savefig("images/delay_rate_by_airline.png")
plt.show()

# --- VISUALIZE TOTAL VS DELAYED FLIGHTS ---

airline_delay_stats[["total_flights", "delayed_flights"]].plot(
    kind="bar",
    figsize=(12,6)
)

plt.title("Total Flights vs Delayed Flights by Airline")
plt.ylabel("Number of Flights")
plt.xlabel("Airline")
plt.tight_layout()
plt.savefig("images/total_vs_delayed_by_airline.png")
plt.show()


# --- ANALYZE DELAY DEPARTURE AIRPORT (AirportFrom) ---

airport_from_stats = df.groupby("AirportFrom")["Class"].agg(
    total_flights="count",
    delayed_flights="sum"
)

airport_from_stats["delay_rate"] = (
    airport_from_stats["delayed_flights"] / airport_from_stats["total_flights"]
)

print(airport_from_stats.sort_values("delay_rate", ascending=False).head(20))


# --- PLOT TOP 20 DELAY DEPARTURE AIRPORTS ---

top_airports = airport_from_stats["delay_rate"].sort_values(ascending=False).head(20)

plt.figure(figsize=(12,6))
top_airports.plot(kind="bar", color="purple")

plt.title("Top 20 Most Delay Departure Airports")
plt.ylabel("Delay Rate (%)")
plt.xlabel("Airport")
plt.tight_layout()
plt.savefig("images/top_delay_departure_airports.png")
plt.show()


# --- ANALYZE DELAYS DESTINATION AIRPORT (AirportTo) ---

airport_to_stats = df.groupby("AirportTo")["Class"].agg(
    total_flights="count",
    delayed_flights="sum"
)

airport_to_stats["delay_rate"] = (
    airport_to_stats["delayed_flights"] / airport_to_stats["total_flights"]
)

print(airport_to_stats.sort_values("delay_rate", ascending=False).head(20))

# --- VISUALIZE TOP 20 DELAY-PRONE DESTINATION AIRPORTS ---

top_dest_airports = airport_to_stats["delay_rate"].sort_values(ascending=False).head(20)

plt.figure(figsize=(12,6))
top_dest_airports.plot(kind="bar", color="teal")

plt.title("Top 20 Most Delay Destination Airports")
plt.ylabel("Delay Rate (%)")
plt.xlabel("Airport")
plt.tight_layout()
plt.savefig("images/top_delays_destination_airports.png")
plt.show()

#machine learning model
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


## --- PREPARE FEATURES AND TARGET ---
#  - converts strings into numbers
#  - creates x and y/input and output
#  - data is ready for ML

df_model = df.copy()

# Encode categorical columns
label_cols = ["Airline", "AirportFrom", "AirportTo"]
encoder = LabelEncoder()

for col in label_cols:
    df_model[col] = encoder.fit_transform(df_model[col])

# Features (X) and target (y)
X = df_model.drop("Class", axis=1)
y = df_model["Class"]


## --- TRAIN/TEST SPLIT ---
#  - 80% trains the data  |  20% tests the data

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


# --- LOGISTIC REGRESSION MODEL ---

log_model = LogisticRegression(max_iter=1000)
log_model.fit(X_train, y_train)


# --- EVALUATION ---

y_pred = log_model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))


# --- RANDOM FOREST MODEL ---

rf_model = RandomForestClassifier(
    n_estimators=200,
    max_depth=None,
    random_state=42
)

rf_model.fit(X_train, y_train)

y_pred_rf = rf_model.predict(X_test)

print("Random Forest Accuracy:", accuracy_score(y_test, y_pred_rf))
print("\nRandom Forest Report:\n", classification_report(y_test, y_pred_rf))


import numpy as np

importances = rf_model.feature_importances_
feature_names = X.columns

sorted_idx = np.argsort(importances)[::-1]

print("\nFeature Importance Ranking:")
for idx in sorted_idx:
    print(f"{feature_names[idx]}: {importances[idx]:.4f}")
    
    # --- VISUALIZE FEATURE IMPORTANCE ---

plt.figure(figsize=(10,6))

# Sort importances and names together
sorted_importances = importances[sorted_idx]
sorted_features = feature_names[sorted_idx]

plt.barh(sorted_features, sorted_importances, color="skyblue")
plt.xlabel("Importance Score")
plt.title("Feature Importance (Random Forest)")
plt.gca().invert_yaxis()  # Highest importance at top
plt.tight_layout()
plt.savefig("images/feature_importance.png")
plt.show()


