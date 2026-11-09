import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score

# 1. Load the synthetic logistics dataset
df = pd.read_csv('synthetic_logistics_delay_triage (1).csv')

# 2. Select relevant features and target label
features = [
    'transport_mode', 'region', 'distance_km', 'cargo_weight_kg', 
    'weather', 'origin_congestion', 'dest_congestion', 
    'carrier_reliability', 'scheduled_hours', 'delay_risk_score'
]
X = df[features]
y = df['delay_label']

# 3. Preprocess categorical columns using One-Hot Encoding
X_encoded = pd.get_dummies(X, columns=['transport_mode', 'region', 'weather'], drop_first=True)

# 4. Split data into training (80%) and testing (20%) sets
X_train, X_test, y_train, y_test = train_test_split(
    X_encoded, y, test_size=0.2, random_state=42, stratify=y
)

# 5. Train the Machine Learning Model (Random Forest Classifier)
model = RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced')
model.fit(X_train, y_train)

# 6. Evaluate model performance
y_pred = model.predict(X_test)
print(f"Model Accuracy: {accuracy_score(y_test, y_pred) * 100:.2f}%\n")
print("Classification Report:")
print(classification_report(y_test, y_pred))