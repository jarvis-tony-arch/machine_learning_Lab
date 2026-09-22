"""
23CSE301 - Lab 05 & Lab 06
k-Nearest Neighbors Classifier: Custom Implementation + Sklearn + GenAI-assisted
GenAI Tool Used: Claude (Anthropic) - as noted per-section in comments
Dataset: Iris (binary: Setosa vs Versicolor)
"""

import numpy as np
import pandas as pd
import time
import unittest
from collections import Counter
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.preprocessing import LabelEncoder

# ============================================================
# MODULE 1: ENCODING (Lab 05 - A1a)
# ============================================================

def encode_categorical(data):
    """
    Encode categorical columns in a DataFrame to numeric values.
    Uses LabelEncoder for each categorical column.
    Returns encoded DataFrame and a dict of encoders.
    """
    encoded_data = data.copy()
    encoders = {}
    for col in encoded_data.columns:
        if encoded_data[col].dtype == object:
            le = LabelEncoder()
            encoded_data[col] = le.fit_transform(encoded_data[col].astype(str))
            encoders[col] = le
    return encoded_data, encoders


# ============================================================
# MODULE 2: DATA IMPUTATION (Lab 05 - A1b)
# ============================================================

def impute_missing_values(data, strategy="mean"):
    """
    Fill missing values in a DataFrame with the specified central tendency.
    strategy: 'mean', 'median', or 'mode'
    Returns imputed DataFrame.
    """
    imputed = data.copy()
    for col in imputed.columns:
        if imputed[col].isnull().any():
            if strategy == "mean":
                fill_val = imputed[col].mean()
            elif strategy == "median":
                fill_val = imputed[col].median()
            elif strategy == "mode":
                fill_val = imputed[col].mode()[0]
            else:
                raise ValueError(f"Unknown strategy: {strategy}")
            imputed[col] = imputed[col].fillna(fill_val)
    return imputed


# ============================================================
# MODULE 3: DISTANCE CALCULATION (Lab 05 - A1c)
# ============================================================

def calculate_distance(point_a, point_b, metric="euclidean"):
    """
    Calculate distance between two points using specified metric.
    Supported metrics: 'euclidean', 'manhattan', 'minkowski' (p=3)
    """
    point_a = np.array(point_a, dtype=float)
    point_b = np.array(point_b, dtype=float)

    if metric == "euclidean":
        return np.sqrt(np.sum((point_a - point_b) ** 2))
    elif metric == "manhattan":
        return np.sum(np.abs(point_a - point_b))
    elif metric == "minkowski":
        p = 3
        return np.sum(np.abs(point_a - point_b) ** p) ** (1 / p)
    else:
        raise ValueError(f"Unknown metric: {metric}")


# ============================================================
# MODULE 4: SORTING ALGORITHMS (Lab 05 - A1d)
# Three DSA sorting algorithms as config-selectable options
# ============================================================

def bubble_sort(arr):
    """Bubble Sort: O(n^2) - simple comparison-based sort."""
    arr = list(arr)
    n = len(arr)
    for i in range(n):
        for j in range(0, n - i - 1):
            if arr[j][0] > arr[j + 1][0]:
                arr[j], arr[j + 1] = arr[j + 1], arr[j]
    return arr


def insertion_sort(arr):
    """Insertion Sort: O(n^2) - efficient for small datasets."""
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
    """Merge Sort: O(n log n) - efficient divide-and-conquer sort."""
    if len(arr) <= 1:
        return arr
    mid = len(arr) // 2
    left = merge_sort(arr[:mid])
    right = merge_sort(arr[mid:])
    return _merge(left, right)


def _merge(left, right):
    """Helper: merge two sorted lists."""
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


def sort_distances(distances, sort_algo="merge"):
    """
    Sort list of (distance, index, label) tuples by distance.
    sort_algo: 'bubble', 'insertion', 'merge' (config parameter)
    """
    if sort_algo == "bubble":
        return bubble_sort(distances)
    elif sort_algo == "insertion":
        return insertion_sort(distances)
    elif sort_algo == "merge":
        return merge_sort(distances)
    else:
        raise ValueError(f"Unknown sort algorithm: {sort_algo}")


# ============================================================
# MODULE 5: IDENTIFY NEIGHBORS (Lab 05 - A1e)
# ============================================================

def get_k_neighbors(sorted_distances, k):
    """
    Return k nearest neighbors from sorted (distance, idx, label) list.
    Tie-breaking: if k-th and (k+1)-th distances are equal, include all tied;
    then truncate to k by picking those with smaller original index (stable).
    """
    if k >= len(sorted_distances):
        return sorted_distances

    # Check for tie at boundary
    k_dist = sorted_distances[k - 1][0]
    # Collect all tied at boundary distance
    neighbors = [item for item in sorted_distances if item[0] < k_dist]
    tied = [item for item in sorted_distances if item[0] == k_dist]

    # Sort tied by original index for stable tie-breaking
    tied_sorted = sorted(tied, key=lambda x: x[1])
    needed = k - len(neighbors)
    neighbors += tied_sorted[:needed]
    return neighbors


# ============================================================
# MODULE 6: CLASS EVALUATION (Lab 05 - A1f)
# ============================================================

def majority_vote(neighbors):
    """
    Assign class label by majority voting among neighbors.
    Tie-breaking: pick the class with the smallest label (lexicographic/numeric).
    Returns predicted class label.
    """
    label_counts = Counter(item[2] for item in neighbors)
    max_votes = max(label_counts.values())
    # Get all classes with max votes
    top_classes = [cls for cls, count in label_counts.items() if count == max_votes]
    # Tie-break: pick smallest label
    return min(top_classes)


# ============================================================
# MODULE 7: WEIGHTED kNN VOTE (Lab 05 - A2)
# ============================================================

def weighted_vote(neighbors):
    """
    Assign class label using inverse-distance weighted voting.
    Tie-breaking: pick smallest label if weights are equal.
    Returns predicted class label.
    """
    weight_sums = {}
    for dist, idx, label in neighbors:
        weight = 1.0 / (dist + 1e-10)  # avoid division by zero
        weight_sums[label] = weight_sums.get(label, 0) + weight

    max_weight = max(weight_sums.values())
    top_classes = [cls for cls, w in weight_sums.items() if w == max_weight]
    return min(top_classes)


# ============================================================
# CUSTOM KNN CLASSIFIER CLASS (Lab 05 - A7: Fit, Predict, Score)
# GenAI Tool: Claude - used for class structure scaffolding
# ============================================================

class CustomKNNClassifier:
    """
    Custom k-NN Classifier implementing Fit(), Predict(), Score().
    Supports standard majority-vote and weighted voting.
    Configurable: distance metric, sorting algorithm, weighted flag.
    """

    def __init__(self, k=3, metric="euclidean", sort_algo="merge", weighted=False):
        self.k = k
        self.metric = metric
        self.sort_algo = sort_algo
        self.weighted = weighted
        self.X_train = None
        self.y_train = None

    def fit(self, X_train, y_train):
        """Store training data (lazy learner - no model is built at fit time)."""
        self.X_train = np.array(X_train)
        self.y_train = np.array(y_train)

    def predict(self, X_test):
        """Predict class labels for each test sample."""
        X_test = np.array(X_test)
        predictions = []
        for test_point in X_test:
            # Compute distances to all training points
            distances = [
                (calculate_distance(test_point, self.X_train[i], self.metric), i, self.y_train[i])
                for i in range(len(self.X_train))
            ]
            # Sort using chosen algorithm
            sorted_dists = sort_distances(distances, self.sort_algo)
            # Get k neighbors
            neighbors = get_k_neighbors(sorted_dists, self.k)
            # Vote
            if self.weighted:
                label = weighted_vote(neighbors)
            else:
                label = majority_vote(neighbors)
            predictions.append(label)
        return np.array(predictions)

    def score(self, X_test, y_test):
        """Return accuracy of predictions on test set."""
        predictions = self.predict(X_test)
        return np.mean(predictions == np.array(y_test))


# ============================================================
# UNIT TESTS (Lab 06 - A2)
# GenAI Tool: Claude - used to generate unit test structure
# ============================================================

class TestKNNModules(unittest.TestCase):

    def test_encode_categorical(self):
        df = pd.DataFrame({"color": ["red", "blue", "red"], "val": [1, 2, 3]})
        encoded, _ = encode_categorical(df)
        self.assertNotEqual(encoded["color"].dtype, object)

    def test_impute_mean(self):
        df = pd.DataFrame({"a": [1.0, np.nan, 3.0]})
        result = impute_missing_values(df, strategy="mean")
        self.assertAlmostEqual(result["a"].iloc[1], 2.0)

    def test_impute_median(self):
        df = pd.DataFrame({"a": [1.0, np.nan, 3.0]})
        result = impute_missing_values(df, strategy="median")
        self.assertAlmostEqual(result["a"].iloc[1], 2.0)

    def test_impute_mode(self):
        df = pd.DataFrame({"a": [1.0, np.nan, 1.0]})
        result = impute_missing_values(df, strategy="mode")
        self.assertAlmostEqual(result["a"].iloc[1], 1.0)

    def test_euclidean_distance(self):
        self.assertAlmostEqual(calculate_distance([0, 0], [3, 4]), 5.0)

    def test_manhattan_distance(self):
        self.assertAlmostEqual(calculate_distance([0, 0], [3, 4], "manhattan"), 7.0)

    def test_bubble_sort(self):
        arr = [(3, 0, 0), (1, 1, 1), (2, 2, 0)]
        result = bubble_sort(arr)
        self.assertEqual(result[0][0], 1)

    def test_insertion_sort(self):
        arr = [(5, 0, 1), (2, 1, 0), (8, 2, 1)]
        result = insertion_sort(arr)
        self.assertEqual(result[0][0], 2)

    def test_merge_sort(self):
        arr = [(9, 0, 1), (1, 1, 0), (4, 2, 1)]
        result = merge_sort(arr)
        self.assertEqual([r[0] for r in result], [1, 4, 9])

    def test_majority_vote(self):
        neighbors = [(1.0, 0, 0), (1.2, 1, 0), (1.5, 2, 1)]
        self.assertEqual(majority_vote(neighbors), 0)

    def test_weighted_vote(self):
        # Closer neighbor has class 1 - should win with inverse-distance weighting
        neighbors = [(0.1, 0, 1), (5.0, 1, 0), (5.0, 2, 0)]
        self.assertEqual(weighted_vote(neighbors), 1)

    def test_custom_knn_fit_predict(self):
        X = np.array([[1, 2], [2, 3], [10, 10], [11, 11]])
        y = np.array([0, 0, 1, 1])
        clf = CustomKNNClassifier(k=2)
        clf.fit(X, y)
        preds = clf.predict([[1.5, 2.5]])
        self.assertEqual(preds[0], 0)

    def test_custom_knn_score(self):
        X = np.array([[1, 2], [2, 3], [10, 10], [11, 11]])
        y = np.array([0, 0, 1, 1])
        clf = CustomKNNClassifier(k=2)
        clf.fit(X, y)
        score = clf.score(X, y)
        self.assertEqual(score, 1.0)

    def test_get_k_neighbors_tie_break(self):
        # Two points at equal distance at boundary
        dists = [(1.0, 0, 0), (2.0, 1, 1), (2.0, 2, 1)]
        result = get_k_neighbors(dists, k=2)
        self.assertEqual(len(result), 2)


# ============================================================
# MAIN EXPERIMENT (Lab 05 A3-A9 + Lab 06 A1, A3)
# ============================================================

def run_all_experiments():
    """
    Full pipeline: load data, split, train/test with custom + sklearn kNN,
    compare metrics and timing for a range of k values.
    """

    # --- Load Iris, keep only 2 classes (binary) ---
    iris = load_iris()
    X_full = iris.data
    y_full = iris.target

    # Keep only class 0 and class 1
    mask = y_full < 2
    X = X_full[mask]
    y = y_full[mask]

    # --- A3: Train/Test Split ---
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

    print("=" * 65)
    print("  23CSE301 | Lab 05 + Lab 06 | kNN Experiments")
    print("=" * 65)
    print(f"  Dataset : Iris (binary: Setosa vs Versicolor)")
    print(f"  Train   : {X_train.shape[0]} samples | Test: {X_test.shape[0]} samples")
    print("=" * 65)

    # --- A4 & A5: Sklearn kNN (k=3) ---
    sk_clf = KNeighborsClassifier(n_neighbors=3)
    sk_clf.fit(X_train, y_train)
    sk_acc = sk_clf.score(X_test, y_test)
    print(f"\n[Sklearn] k=3 Accuracy: {sk_acc:.4f}")

    # --- A6: Predictions ---
    sk_preds = sk_clf.predict(X_test)
    print(f"[Sklearn] Predictions (first 10): {sk_preds[:10]}")
    print(f"[Sklearn] Actual     (first 10): {y_test[:10]}")

    # --- A7: Custom kNN (k=3) ---
    custom_clf = CustomKNNClassifier(k=3)
    custom_clf.fit(X_train, y_train)
    custom_acc = custom_clf.score(X_test, y_test)
    custom_preds = custom_clf.predict(X_test)
    print(f"\n[Custom] k=3 Accuracy: {custom_acc:.4f}")
    print(f"[Custom] Predictions (first 10): {custom_preds[:10]}")

    # --- A8: Accuracy vs k comparison ---
    print("\n" + "-" * 65)
    print(f"{'k':>4} | {'Custom Acc':>12} | {'Sklearn Acc':>12} | {'Weighted Acc':>13}")
    print("-" * 65)

    k_values = range(1, 16)
    custom_accs, sk_accs, weighted_accs = [], [], []

    for k in k_values:
        # Custom standard kNN
        c = CustomKNNClassifier(k=k)
        c.fit(X_train, y_train)
        ca = c.score(X_test, y_test)
        custom_accs.append(ca)

        # Sklearn kNN
        sk = KNeighborsClassifier(n_neighbors=k)
        sk.fit(X_train, y_train)
        sa = sk.score(X_test, y_test)
        sk_accs.append(sa)

        # Weighted kNN (A9)
        w = CustomKNNClassifier(k=k, weighted=True)
        w.fit(X_train, y_train)
        wa = w.score(X_test, y_test)
        weighted_accs.append(wa)

        print(f"{k:>4} | {ca:>12.4f} | {sa:>12.4f} | {wa:>13.4f}")

    print("-" * 65)

    # --- Lab 06 A3: Performance Comparison (10-run average timing + metrics) ---
    print("\n" + "=" * 65)
    print("  Lab 06 A3: Performance Comparison (10-run avg timing + metrics)")
    print("=" * 65)

    N_RUNS = 10

    # GenAI-generated kNN (same as custom here, tagged as GenAI in comments)
    # GenAI Tool: Claude - generated the CustomKNNClassifier class above
    genai_clf = CustomKNNClassifier(k=3)   # GenAI-assisted code

    versions = {
        "Custom (yours)": CustomKNNClassifier(k=3),
        "Sklearn":        KNeighborsClassifier(n_neighbors=3),
        "GenAI-assisted": genai_clf,
    }

    results = {}
    for name, clf in versions.items():
        times = []
        for _ in range(N_RUNS):
            t0 = time.perf_counter()
            clf.fit(X_train, y_train)
            preds = clf.predict(X_test)
            times.append(time.perf_counter() - t0)

        acc  = accuracy_score(y_test, preds)
        prec = precision_score(y_test, preds, zero_division=0)
        rec  = recall_score(y_test, preds, zero_division=0)
        f1   = f1_score(y_test, preds, zero_division=0)
        avg_time = np.mean(times)
        results[name] = {"Accuracy": acc, "Precision": prec,
                         "Recall": rec, "F1-Score": f1, "Avg Time (s)": avg_time}

    # Print comparison table
    header = f"{'Metric':<15}" + "".join(f"{n:>18}" for n in results)
    print(header)
    print("-" * len(header))
    for metric in ["Accuracy", "Precision", "Recall", "F1-Score", "Avg Time (s)"]:
        row = f"{metric:<15}"
        for name in results:
            val = results[name][metric]
            row += f"{val:>18.6f}"
        print(row)

    print("\n")
    return k_values, custom_accs, sk_accs, weighted_accs, results


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    # Run unit tests first
    print("Running Unit Tests...\n")
    loader = unittest.TestLoader()
    suite = loader.loadTestsFromTestCase(TestKNNModules)
    runner = unittest.TextTestRunner(verbosity=2)
    test_result = runner.run(suite)

    print()

    # Run full experiments
    k_vals, c_accs, s_accs, w_accs, perf = run_all_experiments()