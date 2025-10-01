#!/usr/bin/env python
# coding: utf-8

# In[74]:


# Import essential libraries and functions
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from scipy.signal import periodogram
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import adfuller
from sklearn.metrics import mean_absolute_error, mean_squared_error
import numpy as np


# In[3]:


# Load data frame
df = pd.read_csv("medical_data.csv")


# In[14]:


# Plot the line graph visualizing the realization of the time series
df.plot(x='Day', y='Revenue', kind='line')
plt.title("Realization of Time Series")
plt.xlabel("Time (in days)")
plt.ylabel("Revenue (in millions of dollars)")
plt.grid(True)
plt.show()


# In[15]:


# Evaluate the stationarity of the time series using rolling mean and variance
rolling_mean = df["Revenue"].rolling(window=12).mean()
rolling_std = df["Revenue"].rolling(window=12).std()

plt.plot(rolling_mean, label="Rolling Mean", color="red")
plt.plot(rolling_std, label="Rolling Std", color="black")
plt.legend()
plt.show()


# In[16]:


# Remove all duplicate rows from the data frame
df.drop_duplicates(inplace=True)


# In[17]:


# Remove all rows with NA or missing values from the data frame
df.dropna(inplace=True)


# In[18]:


# Split the data into training and testing set
# Important to note that for time series, we do not want to use future data to predict past data, etc.
# Thus, the split is the first 80% for training, and the last 20% for testing
split_point = int(len(df) * 0.8)

train_df = df.iloc[:split_point]
test_df = df.iloc[split_point:]


# In[48]:


# Plot the autocorrelation function of the time series
# This helps determine p, d, and q for the ARIMA model we will apply later
# Since the ACF tapers gradually, q = 0
plot_acf(train_df["Revenue"], lags=50)
plt.title("Autocorrelation Function (ACF)")
plt.show()


# In[49]:


# Plot the spectral density of the time series
freqs, power = periodogram(train_df["Revenue"])
plt.semilogy(freqs, power)
plt.title("Spectral Density of Time Series")
plt.xlabel("Frequency")
plt.ylabel("Power")
plt.show()


# In[50]:


# Plot the decomposed time series, i.e. the trend, seasonality, and residuals
decomposition = seasonal_decompose(train_df["Revenue"], model="additive", period=12)
fig = decomposition.plot()
fig.set_size_inches(12, 8)
plt.show()


# In[51]:


# Plot the partial autocorrelation function of the time series
# This helps determine p, d, and q for the ARIMA model we will apply later
# We find that since PACF cuts off sharply at ~1 and ACF tapers, then p = 1
plot_pacf(train_df["Revenue"], lags=50)
plt.title("Partial Autocorrelation Function (PACF)")
plt.show()


# In[52]:


# Use ADFuller test to determine d for the ARIMA model we will apply later
# Since p-value > .05, we apply differencing (d = 1) Could possibly be d = 2 if data is not stationary after still
result = adfuller(train_df["Revenue"].dropna())
print("ADF Statistic:", result[0])
print("p-value:", result[1])


# In[53]:


# Create ARIMA model that accounts for the trend in the data
# p, d, q = 1, 1, 0 as determined previously
model = ARIMA(train_df["Revenue"], order=(1,1,0))
fitted_model = model.fit()
print(fitted_model.summary())


# In[130]:


# Perform an out-of-sample forecast using the derived ARIMA model
# We will use the length of the testing set (147 days) + 90 days as the forecast length,
# as that will forecast the revenue for the entirety of the test set and about 3 months after,
# which allows us to compare how well the model does versus the actual future test values
future_steps = 90
forecast_steps = len(test_df) + future_steps
forecast = fitted_model.get_forecast(steps=forecast_steps)   # 237-step ahead forecast
forecast_mean = forecast.predicted_mean
forecast_ci = forecast.conf_int(alpha=.05)
forecast_df = forecast.summary_frame(alpha=0.05)  # 95% CI (alpha = 1 - CI)


# In[133]:


# Plot the results
plt.figure(figsize=(12,6))
plt.title("ARIMA Model Predictions and 3-Month Forecast vs Actual Test Values")
plt.plot(train_df["Day"], train_df["Revenue"], label="Train")
plt.plot(test_df["Day"], test_df["Revenue"], label="Test", color="orange")
plt.plot(forecast_mean, label="Forecast", color="green")
plt.fill_between(forecast_ci.index, forecast_ci.iloc[:, 0], forecast_ci.iloc[:, 1],
                 color='red', alpha=0.2, label='95% Prediction Interval')
plt.xlabel("Day")
plt.ylabel("Revenue (in millions of dollars)")
plt.legend()
plt.show()


# In[134]:


# Find the prediction intervals of the forecast
forecast_pi = forecast.conf_int() # Default is 95% confidence interval
print("95% Prediction Interval:")
print(forecast_pi)


# In[85]:


# Compare the predicted values with the actual test values, and evaluate the model
y_pred = forecast.predicted_mean

# Convert to aligned dataframe for easier comparison
results = pd.DataFrame({
    'actual': test_df['Revenue'],
    'forecast': y_pred
}, index=test_df.index)

# Error metrics
mae = mean_absolute_error(results['actual'], results['forecast'])
mse = mean_squared_error(results['actual'], results['forecast'])
rmse = np.sqrt(mse)
mape = np.mean(np.abs((results['actual'] - results['forecast']) / results['actual'])) * 100

print("MAE:", mae) # Mean absolute error
print("MSE:", mse) # Mean squared error
print("RMSE:", rmse) # Root mean squared error
print("MAPE:", mape, "%") # Mean absolute percentage error (actual percent error of the model)


# In[110]:


# Perform an in-sample forecast using an ARIMA model that is trained on the entirety of the data set this time
# Once again, we will use 147 (days) as the forecast length, as that will forecast the revenue for the entirety of the test set,
# which allows us to compare how well the model does versus the actual test values

# First, create ARIMA model that accounts for the trend in the data (trained on the entirety of the data set)
# p, d, q = 1, 1, 0 as determined previously
model_is = ARIMA(train_df["Revenue"], order=(1,1,0))
fitted_model_is = model_is.fit()
print(fitted_model_is.summary())


# In[111]:


# Get predictions for the test set period (in-sample prediction)
start_idx = len(train_df)
end_idx = len(train_df) + len(test_df) - 1
predictions = fitted_model_is.predict(start=start_idx, end=end_idx)


# In[112]:


# Get prediction intervals for the test period
predict_result = fitted_model_is.get_prediction(start=start_idx, end=end_idx)
predict_ci = predict_result.conf_int(alpha=0.05)  # 95% confidence interval


# In[121]:


# Plot the visualization of the forecast of the final model vs the test set
plt.figure(figsize=(14, 7))
# Plot in-sample predictions
plt.plot(test_df.index, predictions, 
         label='In-Sample Predictions', color='green', 
         linewidth=1.5, linestyle='--', alpha=0.7)
# Plot test data (actual values)
plt.plot(test_df['Day'], test_df['Revenue'], label="Test Data (Actual)", color='blue')
# Plot confidence interval (prediction cone)
plt.fill_between(test_df.index,
                 predict_ci.iloc[:, 0],
                 predict_ci.iloc[:, 1],
                 color='red', alpha=0.2, 
                 label='95% Prediction Interval')

plt.title("ARIMA Model: Predictions vs Actual Test Data")
plt.xlabel("Day")
plt.ylabel("Revenue (in millions of dollars)")
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()


# In[ ]:




