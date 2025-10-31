 *Accident Severity Prediction Project*
 *Project Overview*

This project builds a Linear Regression Model to analyze and predict road accident severity based on various contributing factors.
The goal is to use data-driven insights to help improve road safety and accident prevention strategies, especially in developing countries.

 *Objective*

To predict the severity of an accident using measurable factors like weather, visibility, road surface, and traffic conditions.

 *Model Details*

Dependent Variable (Target):

Accident_Severity — represents how serious an accident is (e.g., minor, serious, or fatal).

Independent Variables (Predictors):

Temperature

Visibility

Wind_Speed

Precipitation

Traffic_Density

Road_Surface_Condition

Weather_Condition

*Model Creation Steps*

Imported necessary Python libraries (pandas, numpy, sklearn, joblib).

Loaded and cleaned the accident dataset.

Selected relevant independent and dependent variables.

Split the data into training and testing sets.

Trained a Linear Regression model using LinearRegression() from scikit-learn.

Saved the trained model as accident_severity_model.pkl for future use.

*Example Prediction*

Here’s how to use the trained model to predict accident severity for a sample scenario:

import joblib
import numpy as np

# Load saved model
model = joblib.load('accident_severity_model.pkl')

# Hypothetical data [Temperature, Visibility, Wind_Speed, Precipitation, Traffic_Density, Road_Surface_Condition, Weather_Condition]
sample_data = np.array([[24, 10, 5, 0, 8, 2, 1]])
predicted_severity = model.predict(sample_data)
print("Predicted Accident Severity:", predicted_severity)


Output example:

Predicted Accident Severity: 2.7


Interpretation:

Higher values indicate more severe accidents.

Lower values mean minor or less impactful accidents.

*Real-World Impact*

This model can help traffic departments and city planners:

Identify high-risk conditions for severe accidents.

Adjust speed limits or road signage accordingly.

Plan emergency response units strategically.

Improve safety policies in underdeveloped regions where data analysis is often neglected.

*Screenshots*

screenshots in a /screenshots folder.

screenshot1_accuracy_classification.png

screenshot2_confusion_matrix.png

screenshot3_prediction_test.png

 Repository

[ Click Here to View the Project on GitHub](https://github.com/glosha14/AccidentSeverityPrediction)

 Tools & Libraries Used

Python 3.x

Pandas

NumPy

Scikit-learn

done by Gloria Wambui Mbugua.
Joblib

Matplotlib / Seaborn (for visualization)
