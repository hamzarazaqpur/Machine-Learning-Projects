#!/usr/bin/env python
# coding: utf-8

# In[45]:


# Import essential libraries and functions
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from scipy.signal import periodogram
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import adfuller
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np


# In[19]:


# Load data frame
df = pd.read_csv("medical_data.csv")


# In[20]:


# Plot the line graph visualizing the realization of the time series
df.plot(x='Day', y='Revenue', kind='line')
plt.title("Realization of Time Series")
plt.xlabel("Time (in days)")
plt.ylabel("Revenue (in millions of dollars)")
plt.grid(True)
plt.show()


# In[5]:


# Evaluate the stationarity of the time series using rolling mean and variance
rolling_mean = df["Revenue"].rolling(window=12).mean()
rolling_std = df["Revenue"].rolling(window=12).std()

plt.plot(rolling_mean, label="Rolling Mean", color="red")
plt.plot(rolling_std, label="Rolling Std", color="black")
plt.legend()
plt.show()


# In[21]:


# Remove all duplicate rows from the data frame
df.drop_duplicates(inplace=True)


# In[22]:


# Remove all rows with NA or missing values from the data frame
df.dropna(inplace=True)


# In[135]:


# Export the new data frame to a .csv file
df.to_csv('cleaned_medical_clean_task3.csv')


# In[8]:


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


# In[9]:


# Use ADFuller test to determine d for the ARIMA model we will apply later
# Since p-value > .05, we apply differencing (d = 1) Could possibly be d = 2 if data is not stationary after still
result = adfuller(train_df["Revenue"].dropna())
print("ADF Statistic:", result[0])
print("p-value:", result[1])


# In[23]:


# Create ARIMA model that accounts for the trend in the data
# p, d, q = 1, 1, 0 as determined previously
model = ARIMA(df["Revenue"], order=(1,1,0))
fitted_model = model.fit()
print(fitted_model.summary())


# In[26]:


# Perform an out-of-sample forecast using the derived ARIMA model
# We will use 90 days as the forecast length,
# as that will forecast the revenue for about 3 months after,
# which allows us to compare how well the model does versus the actual future test values
future_steps = 90
forecast = fitted_model.get_forecast(steps=future_steps)   # 90-step ahead forecast
forecast_mean = forecast.predicted_mean
forecast_ci = forecast.conf_int(alpha=.05)
forecast_df = forecast.summary_frame(alpha=0.05)  # 95% CI (alpha = 1 - CI)


# In[41]:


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


# In[32]:


# Find the prediction intervals of the forecast
forecast_pi = forecast.conf_int() # Default is 95% confidence interval
print("95% Prediction Interval:")
print(forecast_pi)


# In[49]:


# Display Model Mean Absolute Error
residuals = fitted_model.resid
mae = np.mean(np.abs(residuals))
print("Model Mean Absolute Error: ")
print(mae)

prediction = pd.DataFrame(fitted_model.predict(n_periods = 90),index=df.index)
prediction.columns = ['Revenue']

# Generate and display R2_Score Function Results
df['predicted_revenue'] = prediction
print("R2 Score Function Results: ")
print(r2_score(df['Revenue'], df['predicted_revenue']))
train_df['predicted_revenue'] = prediction
print(r2_score(train_df['Revenue'], train_df['predicted_revenue']))
test_df['predicted_revenue'] = prediction
print(r2_score(test_df['Revenue'], test_df['predicted_revenue']))


# In[28]:


# Perform an in-sample forecast using an ARIMA model that is trained on the entirety of the data set this time
# Once again, we will use 147 (days) as the forecast length, as that will forecast the revenue for the entirety of the test set,
# which allows us to compare how well the model does versus the actual test values

# First, create ARIMA model that accounts for the trend in the data (trained on the entirety of the data set)
# p, d, q = 1, 1, 0 as determined previously
model_is = ARIMA(df["Revenue"], order=(1,1,0))
fitted_model_is = model_is.fit()
print(fitted_model_is.summary())


# In[29]:


# Get predictions for the test set period (in-sample prediction)
start_idx = len(train_df)
end_idx = len(train_df) + len(test_df) - 1
predictions = fitted_model_is.predict(start=start_idx, end=end_idx)


# In[30]:


# Get prediction intervals for the test period
predict_result = fitted_model_is.get_prediction(start=start_idx, end=end_idx)
predict_ci = predict_result.conf_int(alpha=0.05)  # 95% confidence interval
mean_prediction = predict_result.predicted_mean


# In[31]:


# Plot the visualization of the forecast of the final model vs the test set
plt.figure(figsize=(14, 7))
# Plot in-sample predictions
plt.plot(mean_prediction.index, mean_prediction, 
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




