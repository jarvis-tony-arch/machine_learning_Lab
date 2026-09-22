import pandas as pd
import numpy as np
import time
import matplotlib.pyplot as plt

# Load IRCTC Stock Price sheet
data = pd.read_excel("Lab Session Data (1).xlsx", sheet_name="IRCTC Stock Price")

print(data.head())
print(data.columns)

price =data["Priice"]
mean_price  = np.mean(price)
variance_price = np.var(price)
print("Mean Price =", mean_price)
print("Variance =", variance_price)

def my_mean(arr):
    return sum(arr)/len(arr)
def my_variance(arr):
    mean = my_mean(arr)
    return sum((x - mean) ** 2 for x in arr) / len(arr)
print("\nUsing Own Functions")
print("Mean =", my_mean(price))
print("Variance =", my_variance(price))

import time
numpy_times = []
custom_times = []
for i in range(10):
    start = time.perf_counter()
    np.mean(price)
    np.var(price)
    numpy_times.append(time.perf_counter() - start)

    start = time.perf_counter()
    my_mean(price)
    my_variance(price)
    custom_times.append(time.perf_counter() - start)

print("\nAverage Time Taken by Numpy Functions =", np.mean(numpy_times))
print("Average Time Taken by Custom Functions =", np.mean(custom_times))
wednesday = data[data["Day"] == "wed"]
wed_mean = np.mean(wednesday["Price"])
print("\nWednesday Mean =", wed_mean)
print("Population Mean =", mean_price)
april = data[data["Month"] == "Apr"]

april_mean = np.mean(april["Price"])

print("\nApril Mean =", april_mean)
print("Population Mean =", mean_price)
loss = data[data["Chg%"] < 0]

prob_loss = len(loss) / len(data)

print("\nProbability of Loss =", prob_loss)
wed_profit = data[
    (data["Day"] == "Wed") &
    (data["Chg%"] > 0)
]

prob_profit_wed = len(wed_profit) / len(data)

print("\nProbability of Profit on Wednesday =", prob_profit_wed)
total_wed = len(wednesday)

conditional = len(wed_profit) / total_wed

print("\nConditional Probability =", conditional)
plt.figure(figsize=(8,5))

plt.scatter(data["Day"], data["Chg%"])

plt.title("Chg% vs Day")
plt.xlabel("Day")
plt.ylabel("Chg%")

plt.grid(True)

plt.show()