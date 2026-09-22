"""
23CSE301 - Lab Session 05
AI-Assisted Implementation: k-Nearest Neighbors Classifier
Using: Iris Dataset (binary classification: Setosa vs Versicolor)
"""

# ============================================================
# IMPORTS
# ============================================================
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from collections import Counter
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import LabelEncoder


# ============================================================
# A1a. ENCODING MODULE
# ============================================================
def encode_categorical(df):
    """
    Encode categorical columns to numeric using LabelEncoder.
    Returns the encoded DataFrame and a dict of fitted encoders.
    """
    encoders = {}
    df_encoded = df.copy()
    for col in df_encoded.select_dtypes(include=['object', 'category']).columns:
        le = LabelEncoder()
        df_encoded[col] = le.fit_transform(df_encoded[col].astype(str))
        encoders[col] = le
    return df_encoded, encoders


# ============================================================
# A1b. DATA IMPUTATION MODULE
# ============================================================
def impute_missing(df, strategy='mean'):
    """
    Fill missing values using the selected central tendency.
    strategy: 'mean', 'median', or 'mode'
    """
    df_filled = df.copy()
    for col in df_filled.columns:
        if df_filled[col].isnull().any():
            if strategy == 'mean':
                fill_val = df_filled[col].mean()
            elif strategy == 'median':
                fill_val = df_filled[col].median()
            elif strategy == 'mode':
                fill_val = df_filled[col].mode()[0]
            else:
                raise ValueError("strategy must be 'mean', 'median', or 'mode'")
            df_filled[col] = df_filled[col].fillna(fill_val)
    return df_filled


# ============================================================
# A1c. DISTANCE CALCULATION MODULE
# ============================================================
def calculate_distance(x1, x2, metric='euclidean'):
    """
    Calculate distance between two points.
    metric: 'euclidean', 'manhattan', or 'minkowski' (p=3)
    """
    x1, x2 = np.array(x1, dtype=float), np.array(x2, dtype=float)
    if metric == 'euclidean':
        return np.sqrt(np.sum((x1 - x2) ** 2))
    elif metric == 'manhattan':
        return np.sum(np.abs(x1 - x2))
    elif metric == 'minkowski':
        return np.sum(np.abs(x1 - x2) ** 3) ** (1 / 3)
    else:
        raise ValueError("metric must be 'euclidean', 'manhattan', or 'minkowski'")


# ============================================================
# A1d. SORTING MODULE (3 algorithms)
# ============================================================
def bubble_sort(arr):
    """Bubble Sort: repeatedly swap adjacent elements if out of order."""
    arr = list(arr)
    n = len(arr)
    for i in range(n):
        for j in range(0, n - i - 1):
            if arr[j][0] > arr[j + 1][0]:
                arr[j], arr[j + 1] = arr[j + 1], arr[j]
    return arr


def insertion_sort(arr):
    """Insertion Sort: build sorted array one element at a time."""
    arr = list(arr)
    for i in range(1, len(arr)):
        key = arr[i]
        j = i - 1
        while j >= 0 and arr[j][0] > key[0]:
            arr[j + 1] = arr[j]
            j -= 1
        arr[j + 1] = key
    return arr


def merge_sort(arr):
    """Merge Sort: divide-and-conquer recursive sorting."""
    if len(arr) <= 1:
        return arr
    mid = len(arr) // 2
    left = merge_sort(arr[:mid])
    right = merge_sort(arr[mid:])
    return _merge(left, right)


def _merge(left, right):
    """Helper function to merge two sorted lists."""
    result = []
    i = j = 0
    while i < len(left) and j < len(right):
        if left[i][0] <= right[j][0]:
            result.append(left[i])
            i += 1
        else:
            result.append(right[j])
            j += 1
    result.extend(left[i:])
    result.extend(right[j:])
    return result


def sort_distances(distances, algorithm='merge'):
    """
    Sort list of (distance, label) tuples using selected algorithm.
    algorithm: 'bubble', 'insertion', or 'merge'
    """
    if algorithm == 'bubble':
        return bubble_sort(distances)
    elif algorithm == 'insertion':
        return insertion_sort(distances)
    elif algorithm == 'merge':
        return merge_sort(distances)
    else:
        raise ValueError("algorithm must be 'bubble', 'insertion', or 'merge'")


# ============================================================
# A1e. IDENTIFY NEIGHBORS MODULE
# ============================================================
def get_neighbors(X_train, y_train, test_point, k,
                  metric='euclidean', sort_algo='merge'):
    """
    Find k nearest neighbors of test_point.
    Tie-breaking: if distances are equal, sort by class label (ascending).
    Returns list of k (distance, label) tuples.
    """
    distances = []
    for i, train_point in enumerate(X_train):
        dist = calculate_distance(test_point, train_point, metric=metric)
        distances.append((dist, y_train[i]))

    # Primary sort by distance; secondary tie-break by label
    sorted_dist = sort_distances(distances, algorithm=sort_algo)

    # Stable secondary sort for tie-breaking on equal distances
    sorted_dist = sorted(sorted_dist, key=lambda x: (x[0], x[1]))

    return sorted_dist[:k]


# ============================================================
# A1f. CLASS EVALUATION AND ASSIGNMENT MODULE
# ============================================================
def assign_class(neighbors):
    """
    Majority voting to assign class label.
    Tie-breaking: choose the class with the smaller label (index).
    """
    votes = Counter(label for _, label in neighbors)
    max_votes = max(votes.values())
    # Collect all classes with max votes
    tied_classes = sorted(k for k, v in votes.items() if v == max_votes)
    return tied_classes[0]  # tie-break: smallest class label


# ============================================================
# A2. WEIGHTED kNN MODULE
# ============================================================
def assign_class_weighted(neighbors):
    """
    Weighted voting: weight = 1 / distance.
    For zero-distance neighbors, assign their class directly (exact match).
    Tie-breaking: smallest class label.
    """
    weight_sum = {}
    for dist, label in neighbors:
        if dist == 0:
            return label   # exact match: return immediately
        weight = 1.0 / dist
        weight_sum[label] = weight_sum.get(label, 0) + weight

    max_weight = max(weight_sum.values())
    tied_classes = sorted(k for k, v in weight_sum.items() if v == max_weight)
    return tied_classes[0]


# ============================================================
# A7. CUSTOM kNN CLASSIFIER CLASS (Fit / Predict / Score)
# ============================================================
class CustomKNN:
    """
    Custom k-Nearest Neighbors Classifier.
    Supports standard and weighted voting.
    Config parameters: k, metric, sort_algo, weighted
    """

    def __init__(self, k=3, metric='euclidean',
                 sort_algo='merge', weighted=False):
        self.k = k
        self.metric = metric
        self.sort_algo = sort_algo
        self.weighted = weighted
        self.X_train = None
        self.y_train = None

    def fit(self, X_train, y_train):
        """Store training data (lazy learner — no actual training step)."""
        self.X_train = np.array(X_train)
        self.y_train = np.array(y_train)

    def predict(self, X_test):
        """Predict class labels for all test points."""
        X_test = np.array(X_test)
        predictions = []
        for test_point in X_test:
            neighbors = get_neighbors(
                self.X_train, self.y_train, test_point,
                self.k, self.metric, self.sort_algo
            )
            if self.weighted:
                label = assign_class_weighted(neighbors)
            else:
                label = assign_class(neighbors)
            predictions.append(label)
        return np.array(predictions)

    def score(self, X_test, y_test):
        """Return accuracy: fraction of correctly predicted labels."""
        predictions = self.predict(X_test)
        correct = np.sum(predictions == np.array(y_test))
        return correct / len(y_test)


# ============================================================
# MAIN PROGRAM
# ============================================================
if __name__ == "__main__":

    # ----------------------------------------------------------
    # DATASET PREPARATION (Iris: binary — Setosa vs Versicolor)
    # ----------------------------------------------------------
    iris = load_iris()
    X_all = iris.data
    y_all = iris.target

    # Keep only first two classes (A3: binary classification)
    mask = y_all < 2
    X = X_all[mask]
    y = y_all[mask]

    print("Dataset shape:", X.shape)
    print("Class distribution:", Counter(y))

    # A3: Train-Test Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42
    )
    print(f"\nTrain size: {X_train.shape[0]}, Test size: {X_test.shape[0]}")

    # ----------------------------------------------------------
    # A4 & A5 & A6: sklearn KNeighborsClassifier (k=3)
    # ----------------------------------------------------------
    print("\n--- sklearn KNeighborsClassifier (k=3) ---")
    sk_neigh = KNeighborsClassifier(n_neighbors=3)
    sk_neigh.fit(X_train, y_train)

    sk_accuracy = sk_neigh.score(X_test, y_test)
    print(f"sklearn Accuracy: {sk_accuracy:.4f}")

    sk_predictions = sk_neigh.predict(X_test)
    print(f"sklearn Predictions: {sk_predictions}")

    # ----------------------------------------------------------
    # A7: Custom kNN (k=3)
    # ----------------------------------------------------------
    print("\n--- Custom KNN (k=3) ---")
    custom_knn = CustomKNN(k=3, metric='euclidean',
                           sort_algo='merge', weighted=False)
    custom_knn.fit(X_train, y_train)

    custom_accuracy = custom_knn.score(X_test, y_test)
    print(f"Custom kNN Accuracy: {custom_accuracy:.4f}")

    custom_predictions = custom_knn.predict(X_test)
    print(f"Custom Predictions: {custom_predictions}")

    # ----------------------------------------------------------
    # A8: Comparative Analysis — Accuracy vs k
    # ----------------------------------------------------------
    print("\n--- A8: Comparative Analysis (k = 1 to 15) ---")
    k_values = list(range(1, 16))
    sk_accuracies = []
    custom_accuracies = []

    for k in k_values:
        # sklearn
        sk_clf = KNeighborsClassifier(n_neighbors=k)
        sk_clf.fit(X_train, y_train)
        sk_accuracies.append(sk_clf.score(X_test, y_test))

        # Custom
        my_clf = CustomKNN(k=k, metric='euclidean',
                           sort_algo='merge', weighted=False)
        my_clf.fit(X_train, y_train)
        custom_accuracies.append(my_clf.score(X_test, y_test))

    print("k\tsklearn\t\tCustom")
    for k, sk, cu in zip(k_values, sk_accuracies, custom_accuracies):
        print(f"{k}\t{sk:.4f}\t\t{cu:.4f}")

    # ----------------------------------------------------------
    # A9: Weighted kNN Comparison
    # ----------------------------------------------------------
    print("\n--- A9: Weighted kNN Analysis (k = 1 to 15) ---")
    weighted_accuracies = []
    sk_weighted_accuracies = []

    for k in k_values:
        # sklearn weighted
        sk_w = KNeighborsClassifier(n_neighbors=k, weights='distance')
        sk_w.fit(X_train, y_train)
        sk_weighted_accuracies.append(sk_w.score(X_test, y_test))

        # Custom weighted
        my_w = CustomKNN(k=k, metric='euclidean',
                         sort_algo='merge', weighted=True)
        my_w.fit(X_train, y_train)
        weighted_accuracies.append(my_w.score(X_test, y_test))

    print("k\tsklearn(W)\tCustom(W)")
    for k, sk, cu in zip(k_values, sk_weighted_accuracies, weighted_accuracies):
        print(f"{k}\t{sk:.4f}\t\t{cu:.4f}")

    # ----------------------------------------------------------
    # PLOTTING: A8 + A9 Combined
    # ----------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Plot A8
    axes[0].plot(k_values, sk_accuracies, 'b-o', label='sklearn kNN')
    axes[0].plot(k_values, custom_accuracies, 'r--s', label='Custom kNN')
    axes[0].set_title('A8: Standard kNN — Accuracy vs k')
    axes[0].set_xlabel('k (Number of Neighbors)')
    axes[0].set_ylabel('Accuracy')
    axes[0].legend()
    axes[0].grid(True)
    axes[0].set_xticks(k_values)

    # Plot A9
    axes[1].plot(k_values, sk_weighted_accuracies, 'b-o', label='sklearn Weighted kNN')
    axes[1].plot(k_values, weighted_accuracies, 'g--^', label='Custom Weighted kNN')
    axes[1].plot(k_values, custom_accuracies, 'r:s', label='Custom Standard kNN', alpha=0.6)
    axes[1].set_title('A9: Weighted kNN vs Standard kNN')
    axes[1].set_xlabel('k (Number of Neighbors)')
    axes[1].set_ylabel('Accuracy')
    axes[1].legend()
    axes[1].grid(True)
    axes[1].set_xticks(k_values)

    plt.tight_layout()
    plt.savefig('knn_accuracy_comparison.png', dpi=150)
    plt.show()
    print("\nPlot saved.")

    # ----------------------------------------------------------
    # SORTING ALGORITHM DEMO (A1d)
    # ----------------------------------------------------------
    print("\n--- Sorting Algorithm Demo ---")
    sample_distances = [(3.2, 0), (1.1, 1), (2.5, 0),
                        (1.1, 0), (0.8, 1), (4.0, 1)]
    print("Original:", sample_distances)
    print("Bubble Sort:", bubble_sort(sample_distances))
    print("Insertion Sort:", insertion_sort(sample_distances))
    print("Merge Sort:", merge_sort(sample_distances))

    # ----------------------------------------------------------
    # IMPUTATION DEMO (A1b)
    # ----------------------------------------------------------
    print("\n--- Imputation Demo ---")
    df_demo = pd.DataFrame({
        'A': [1.0, np.nan, 3.0, 4.0],
        'B': [np.nan, 2.0, 3.0, np.nan]
    })
    print("Before imputation:\n", df_demo)
    print("After mean imputation:\n", impute_missing(df_demo, strategy='mean'))
    print("After median imputation:\n", impute_missing(df_demo, strategy='median'))
