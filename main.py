import pandas as pd
import numpy as np
import matplotlib.pyplot as plt 
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# Load data
df = pd.read_csv('data.csv')
lm = LinearRegression()

print(df.shape)
print(df.head())

# Rename columns properly
df.columns = ['S.no', 'YearsExperience', 'Salary']
print("\n", df.head())
print("\n", df.info())
print("\n", df.describe())

# Features & Target
x = df['YearsExperience'].values
y = df['Salary'].values

plt.scatter(x, y, color='blue', label='Scatter Plot')
plt.title('Relationship between Salary and YearsExperience')
plt.xlabel('YearsExperience')
plt.ylabel('Salary')
plt.legend(loc=4)
plt.show()

X = x.reshape(-1,1)
y = y.reshape(-1,1)

# Train/Test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.33, random_state=42)

# Fit model
lm.fit(X_train,y_train)
y_pred = lm.predict(X_test)

# Model parameters
a = lm.coef_
b = lm.intercept_
print("Estimated model slope, a:" , a)
print("Estimated model intercept, b:" , b) 

# Example prediction
print("Predicted Salary for 24 years experience:", lm.predict([[24]]))

# Evaluation
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
print("RMSE value: {:.4f}".format(rmse))
print("R2 Score value: {:.4f}".format(r2_score(y_test, y_pred)))

# Plot regression line
plt.scatter(X, y, color='blue', label='Scatter Plot')
plt.plot(X_test, y_pred, color='black', linewidth=3, label='Regression Line')
plt.title('Relationship between Salary and YearsExperience')
plt.xlabel('YearsExperience')
plt.ylabel('Salary')
plt.legend(loc=4)
plt.show()

# Residual plot
plt.scatter(lm.predict(X_train), lm.predict(X_train) - y_train, color='red', label='Train data')
plt.scatter(lm.predict(X_test), lm.predict(X_test) - y_test, color='blue', label='Test data')
plt.hlines(y=0, xmin=min(lm.predict(X)), xmax=max(lm.predict(X)), linewidth=3)
plt.title('Residual errors')
plt.legend(loc=4)
plt.show()

# Scores
print("Training set score: {:.4f}".format(lm.score(X_train,y_train)))
print("Test set score: {:.4f}".format(lm.score(X_test,y_test)))
