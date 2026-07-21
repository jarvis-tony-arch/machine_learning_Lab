import pandas as pd
from sklearn.tree import DecisionTreeClassifier

data = pd.read_excel("Lab Session Data (1).xlsx",
                     sheet_name="Purchase data")

data["Class"] = data["Payment (Rs)"].apply(
    lambda x: "RICH" if x > 200 else "POOR"
)

print(data[["Payment (Rs)", "Class"]])

X = data[["Candies (#)", "Mangoes (Kg)", "Milk Packets (#)"]]

y = data["Class"]

model = DecisionTreeClassifier(random_state=42)

model.fit(X, y)

print("\nClassifier trained successfully!")

prediction = model.predict(X)

print("\nPredictions")

for i in range(len(prediction)):
    print(f"Customer {i+1}: {prediction[i]}")