'''import pandas as pd
import numpy as np

# Load Excel file
data = pd.read_excel("Lab Session Data (1).xlsx", sheet_name="Purchase data")

# Feature matrix X
X = data[["Candies (#)", "Mangoes (Kg)", "Milk Packets (#)"]].values

# Output vector y
y = data["Payment (Rs)"].values

print("Feature Matrix (X):")
print(X)

print("\nOutput Vector (y):")
print(y)

print("\nDimensionality of vector space =", X.shape[1])

print("Number of vectors =", X.shape[0])

rank = np.linalg.matrix_rank(X)
print("Rank of Feature Matrix =", rank)


pseudo_inverse = np.linalg.pinv(X)

price = pseudo_inverse @ y

print("\nEstimated Cost of Products")

print(f"Candy Price       : Rs {price[0]:.2f}")
print(f"Mango Price       : Rs {price[1]:.2f}")
print(f"Milk Packet Price : Rs {price[2]:.2f}")'''

