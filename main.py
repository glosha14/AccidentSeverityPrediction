import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib

# ----------------------------
# Step 1: Load dataset
# ----------------------------
df = pd.read_csv("US_Accidents_March23.csv", nrows=50000)

print(" Dataset loaded successfully!")
print("Number of rows:", len(df))
print("Columns available:\n", df.columns)
print("\nPreview:\n", df.head())

# ----------------------------
# Step 2: Data preprocessing
# ----------------------------
print("\nPreprocessing and training the model...")

# Drop unnecessary columns
cols_to_drop = ['ID', 'Source', 'Start_Time', 'End_Time', 'Description', 'Street', 'Zipcode',
                'Country', 'Weather_Timestamp', 'Civil_Twilight', 'Nautical_Twilight', 'Astronomical_Twilight']
df = df.drop(columns=cols_to_drop, errors='ignore')

# Drop rows with missing target (Severity)
df = df.dropna(subset=['Severity'])

# Fill numeric missing values with mean
df = df.fillna(df.mean(numeric_only=True))

# Convert categorical columns to numeric
df = pd.get_dummies(df, drop_first=True)

# Split features and target
X = df.drop('Severity', axis=1)
y = df['Severity']

# ----------------------------
# Step 3: Model training
# ----------------------------
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

# ----------------------------
# Step 4: Evaluation
# ----------------------------
accuracy = accuracy_score(y_test, y_pred)
print(f"\nModel Accuracy: {accuracy * 100:.2f}%")

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
print("\nConfusion Matrix:")
print(cm)

# Visualization
plt.figure(figsize=(6, 4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=sorted(y.unique()),
            yticklabels=sorted(y.unique()))
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix - Accident Severity")
plt.tight_layout()
plt.show()

# ----------------------------
# Step 5: Save model
# ----------------------------
joblib.dump(model, "accident_severity_model.pkl")
print("\nModel saved successfully as 'accident_severity_model.pkl'")
