import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

#Loading dataset
data = pd.read_csv('Housing_Price.csv')

#Displaying the first few rows
print("First 5 rows of the dataset:")
print(data.head())

#Check for missing values
print("\nMissing values in each column:")
print(data.isnull().sum())

#Convert categorical columns to numeric using one-hot encoding 
data = pd.get_dummies(data, drop_first=True, dtype=int)

#Split data into Train and Test Sets
X = data.drop('price', axis=1) #features
y = data['price'] #target 
#Split into 80% train and 20% test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


#Initialize the model
model = LinearRegression()
#Train the model
model.fit(X_train, y_train)


#Predict prices on test data
y_pred = model.predict(X_test)

#Evaluate
mae = mean_absolute_error(y_test, y_pred) 
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred) 

print("\nModel Evaluation:")
print(f"Mean Absolute Error (MAE): {mae}")
print(f"Mean Squared Error (MSE): {mse}")
print(f"R² Score: {r2}")


#Scatter plot of actual vs predicted
plt.figure(figsize=(8,6)) #Plot size
sns.scatterplot(x=y_test, y=y_pred) #Scatter plot
plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")
plt.title("Actual vs Predicted Price")
plt.grid(True)
plt.tight_layout() #Adjust layout
plt.show()
#Coefficients
coefficients = pd.DataFrame(model.coef_, X.columns, columns=['Coefficient'])
print("\nModel Coefficients:")
print(coefficients) 
#A positive coefficient means as the feature increases, so does price.
#A negative coefficient means the feature decreases the price.

data.to_csv('cleaned_HousingP.csv', index=False)