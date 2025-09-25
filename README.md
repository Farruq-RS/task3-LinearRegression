#  Linear Regression – Housing Price Prediction

## Objective
Implement and understand simple & multiple linear regression using a housing price dataset.

## Tools Used
- Python
- Pandas
- Scikit-learn
- Matplotlib / Seaborn

## Dataset
- Housing Price Prediction Dataset: https://www.kaggle.com/datasets/harishkumardatalab/housing-price-prediction
- Original Dataset: Housing_Price.csv
- Cleaned Dataset: cleaned_HousingP.csv

##  Steps Performed
- Loaded and cleaned the dataset
- Preprocessed categorical data using one-hot encoding
- Split data into training and testing sets
- Trained a Linear Regression model
- Evaluated the model using MAE, MSE, R²
- Visualized actual vs predicted prices
- Interpreted coefficients of features
- Saved the cleaned dataset to a new CSV file

## Model Evaluation Metrics
- **MAE**: ~970,043
- **MSE**: ~1.75e+12
- **R² Score**: ~0.65

## Visualization
Scatter plot of actual vs predicted prices helps visualize model performance. Ideally, points should lie near a diagonal line.
![ScatterPlot](scatterplot.png)

## How to Run
1. Clone the repo or download ZIP
2. Ensure `Housing_Price.csv` is in the same folder
3. Run `python linear_regression.py`
