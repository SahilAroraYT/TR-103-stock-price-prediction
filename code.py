# --- Cell 1 ---
# Necessary libraries: pandas, prophet, plotly
import pandas as pd
import plotly.express as px
from prophet import Prophet

# --- Cell 2 ---
# Initializing Plotly
import plotly.io as pio
pio.renderers.deafult='colab'

# --- Cell 3 ---
stock_data_df= pd.read_csv('tesla_dataset.csv')

# --- Cell 4 ---
stock_data_df['Date'] = pd.to_datetime(stock_data_df['Date'])
start_date = '2020-01-01'
end_date = '2021-01-01'
filtered_data = stock_data_df[(stock_data_df['Date'] >= start_date) & (stock_data_df['Date'] <= end_date)]
print(filtered_data)

# --- Cell 5 ---
# Save the filtered data to a new CSV file (optional)
filtered_data.to_csv('filtered_stock_data_2020.csv', index=False)

# --- Cell 6 ---
stock_data_df=pd.read_csv('filtered_stock_data_2020.csv')

# --- Cell 7 ---
stock_data_df

# --- Cell 8 ---
stock_data_df['Date'].min()

# --- Cell 9 ---
stock_data_df['Date'].max()

# --- Cell 10 ---
stock_data_df.info()

# --- Cell 11 ---
stock_data_df.describe()

# --- Cell 12 ---
px.area(stock_data_df, x='Date', y='Close') # Here, 'Close' denotes the price of the stocks

# --- Cell 13 ---
px.line(stock_data_df, x='Date', y='Close')

# --- Cell 14 ---

# This is the daily transactional volumne of data
px.area(stock_data_df, x='Date', y='Volume')

# --- Cell 15 ---
px.bar(stock_data_df, y='Volume', color_discrete_sequence=['red'])

# --- Cell 16 ---
# To analyze statistical data ( We dont need to specify x axis everytime)
px.box(stock_data_df, y='Close')

# --- Cell 17 ---
stock_data_df

# --- Cell 18 ---
# Creating new df with date and price column (Close is the Price and it is y , whereas, x is date)
columns= ['Date', 'Close']
new_stock_data_df= pd.DataFrame(stock_data_df, columns=columns)
new_stock_data_df

# --- Cell 19 ---
# Renaming dataframe columns as per the requirement of Facebook Prophet model
prophet_df = new_stock_data_df.rename(columns={'Date': 'ds', 'Close':'y'})
prophet_df

# --- Cell 20 ---
# Initializing and fitting prophet model
model = Prophet()
model.fit(prophet_df)

# --- Cell 21 ---
# Here model will forecast for 1 month
future_data_prediction= model.make_future_dataframe(periods= 30)
forecast=model.predict(future_data_prediction)

# --- Cell 22 ---
forecast

# --- Cell 23 ---
px.line(forecast, x='ds', y='yhat')

# --- Cell 24 ---
# Forecast for 1 month
future_data_prediction = model.make_future_dataframe(periods=30)
forecast = model.predict(future_data_prediction)

import pandas as pd
import plotly.express as px

# Load datasets
stock_data = pd.read_csv('tesla_dataset.csv')
forecast_csv = pd.read_csv('TESLA_stock_forecast.csv')  # <- renamed variable!

# Convert date columns
stock_data['Date'] = pd.to_datetime(stock_data['Date'])
forecast_csv['ds'] = pd.to_datetime(forecast_csv['ds'])

# Filter stock data
stock_data.set_index('Date', inplace=True)
filtered_stock_data = stock_data.loc['2020-01-01':'2021-01-31'].reset_index()

# Label and rename for plotting
filtered_stock_data['Type'] = 'Actual'
forecast_csv['Type'] = 'Predicted'
filtered_stock_data = filtered_stock_data.rename(columns={'Date': 'ds', 'Close': 'y'})
forecast_csv = forecast_csv.rename(columns={'yhat': 'y'})  # your CSV might have yhat already

# Combine both for Plotly
combined_data = pd.concat([
    filtered_stock_data[['ds', 'y', 'Type']],
    forecast_csv[['ds', 'y', 'Type']]
])

fig = px.line(combined_data, x='ds', y='y', color='Type', title='Stock Price vs Forecast')
fig.update_layout(xaxis_title='Date', yaxis_title='Stock Price')
fig.show()


# --- Cell 25 ---
figure=model.plot(forecast,xlabel='ds', ylabel='y')
# Here black dots is the actual price of tesla and blue is the forecasted price

# --- Cell 26 ---
# Plotting weekly trend and overall trend
figure2=model.plot_components(forecast)

# --- Cell 27 ---
forecast.to_csv("TESLA_stock_forecast.csv")

