import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
#%matplotlib inline

# dataset of Co2 emisssion
url = "https://cf-courses-data.s3.us.cloud-object-storage.appdomain.cloud/IBMDeveloperSkillsNetwork-ML0101EN-SkillsNetwork/labs/Module%202/data/FuelConsumptionCo2.csv"
df = pd.read_csv(url)

print(df.sample(10))

print(df.describe())

cdf = df[['ENGINESIZE','CO2EMISSIONS' ]]
print(cdf.sample(10))

#viz = df[['CYLINDERS','ENGINESIZE','FUELCONSUMPTION_COMB','CO2EMISSIONS']]
#viz.hist()
#plt.show()

x = cdf['ENGINESIZE'].to_numpy()
y = cdf['CO2EMISSIONS'].to_numpy()

from sklearn.model_selection import train_test_split
X_train, X_test, Y_train, Y_test = train_test_split(x, y, test_size=0.2, random_state=42)

from sklearn import linear_model
regressor = linear_model.LinearRegression()
regressor.fit(X_train.reshape(-1, 1), Y_train)

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
y_pred = regressor.predict(X_test.reshape(-1,1)) 

print("Mean absolute error: %.2f" % mean_absolute_error(Y_test, y_pred))
print("Mean squared error: %.2f" % mean_squared_error(Y_test, y_pred))
print("Root mean squared error: %.2f" % np.sqrt(mean_squared_error(Y_test, y_pred)))
print("R2-score: %.2f" % r2_score(Y_test, y_pred))

