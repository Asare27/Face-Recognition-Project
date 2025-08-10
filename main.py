import pandas as pd
import seaborn as sn
import matplotlib.pyplot as plt  # Import matplotlib to plot graph
from sklearn.linear_model import LinearRegression
# Read the data in the program
teams = pd.read_csv("teams.csv")
print(teams)

# Printing only Columns needed for the project
teams = teams[["team", "country", "year",
               "athletes", "age", "prev_medals", "medals"]]
print(teams)


# Check for the Correlation between the medals column and other columns
print(teams.select_dtypes(include='number').corr()["medals"])

# Graph representation of the Correlation between the number of atheletes and the medals they can win
sn.lmplot(x="athletes", y="medals", data=teams, fit_reg=True, ci=None)

# This will display the plot window
plt.show()

# Check the correlation between the age and the medals the person can win
sn.lmplot(x='age', y='medals', data=teams, fit_reg=True, ci=None)
plt.show()

# Plot a histogram to check the medals
teams.plot.hist(y='medals')
plt.show()

# Clean the data of any missing values
teams[teams.isnull().any(axis=1)]
print(teams)

# Drop teams with null values
teams = teams.dropna()
print(teams)

# Split data into train and test data
train = teams[teams["year"] < 2012].copy()
test = teams[teams["year"] >= 2012].copy()

# Check the shape of our train data
print(train.shape)

# Check the shape of the test data
print(test.shape)


# Train the model

reg = LinearRegression()  # intialize our regression model

# define our predictors
predictors = ['athletes', 'prev_medals']
target = 'medals'

reg.fit(train[predictors], train['medals'])

predictions = reg.predict(test[predictors])
print(predictions)

test['prediction'] = predictions
print(test)

# replace the prediction with less than 0 mark with zero
test.loc[test["prediction"] < 0, "prediction"] = 0

test["prediction"] = test["prediction"].round()
print(test)
