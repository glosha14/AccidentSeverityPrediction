import joblib
import pandas as pd

# Load model
model = joblib.load('accident_severity_model.pkl')

# Load the same dataset but only the first 100 rows to avoid overload
df = pd.read_csv('US_Accidents_March23.csv').dropna().head(100)

# Pick one row to test
sample = df.sample(1, random_state=42)

# Drop the target column
sample_features = sample.drop('Severity', axis=1)

# Encode only this one row
X = pd.get_dummies(sample_features)

# Align columns with model’s training features
model_features = model.feature_names_in_
X = X.reindex(columns=model_features, fill_value=0)

# Predict
prediction = model.predict(X)

print("Predicted severity:", prediction[0])
print("Actual severity:", sample['Severity'].values[0])