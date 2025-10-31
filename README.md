# Accident Severity Prediction
This project predicts the severity of road accidents based on weather, time, and location data using a **Random Forest Classifier**.



##  Dataset
The dataset used is **US_Accidents_March23.csv** (sourced from Kaggle).  
It contains accident data with features like temperature, humidity, visibility, and weather conditions.



##  Features
- Data loading and cleaning
- Feature selection and encoding
- Model training using Random Forest
- Model evaluation (accuracy, classification report, confusion matrix)
- Model saving with `pickle`



##  Model Performance
- **Accuracy:** ~89%
- **Algorithm:** RandomForestClassifier
- **Classes predicted:** Severity levels 1–4
- The model performs best on severity levels **2 and 3**, which dominate the dataset.



##  How to Run

1. Clone this repository or download the project folder.
2. Make sure Python 3.10+ is installed.
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
