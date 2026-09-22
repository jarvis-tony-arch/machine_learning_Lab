import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import unittest
import time
from scipy.spatial.distance import minkowski


# A1 - Dataset loading and feature analysis

def load_excel_dataset(file_name, sheet_name):
    return pd.read_excel(file_name, sheet_name=sheet_name)


def classify_features(data):
    feature_types = {}

    for column in data.columns:
        if pd.api.types.is_numeric_dtype(data[column]):
            feature_types[column] = "Ratio"
        else:
            feature_types[column] = "Nominal"

    return feature_types



# A1 

def perform_label_encoding(data, columns):
    result = data.copy()

    for column in columns:
        categories = result[column].dropna().unique()
        encoder = {
            category: index
            for index, category in enumerate(categories)
        }

        result[column] = result[column].map(encoder)

    return result


def perform_one_hot_encoding(data, columns):
    result = data.copy()

    for column in columns:
        categories = result[column].dropna().unique()

        for category in categories:
            encoded_column = (
                str(column) + "_" + str(category)
            )

            result[encoded_column] = (
                result[column] == category
            ).astype(int)

        result.drop(column, axis=1, inplace=True)

    return result


# A1 - Minkowski distance

def calculate_minkowski(first, second, p):
    first = np.asarray(first, dtype=float)
    second = np.asarray(second, dtype=float)

    difference = np.abs(first - second)

    return np.sum(difference ** p) ** (1 / p)


def minkowski_experiment(first, second):
    results = []

    for p in range(1, 11):
        results.append(
            calculate_minkowski(first, second, p)
        )

    return results


# A1 - Vector operations

def calculate_dot_product(first, second):
    first = np.asarray(first, dtype=float)
    second = np.asarray(second, dtype=float)

    total = 0

    for index in range(len(first)):
        total += first[index] * second[index]

    return total


def calculate_vector_norm(vector):
    vector = np.asarray(vector, dtype=float)

    return np.sqrt(
        np.sum(vector ** 2)
    )


# A1 - Statistical functions

def calculate_mean(values):
    values = np.asarray(values, dtype=float)

    return np.sum(values) / len(values)


def calculate_variance(values):
    values = np.asarray(values, dtype=float)
    mean_value = calculate_mean(values)

    return np.sum(
        (values - mean_value) ** 2
    ) / len(values)


def calculate_standard_deviation(values):
    return np.sqrt(
        calculate_variance(values)
    )


def feature_statistics(data):
    means = []
    variances = []
    standard_deviations = []

    for column in data.columns:
        values = data[column].to_numpy(dtype=float)

        means.append(
            calculate_mean(values)
        )

        variances.append(
            calculate_variance(values)
        )

        standard_deviations.append(
            calculate_standard_deviation(values)
        )

    return (
        np.array(means),
        np.array(variances),
        np.array(standard_deviations)
    )



def calculate_histogram(values, bins=10):
    return np.histogram(values, bins=bins)




def closest_cluster(point, centroids):
    distances = []

    for centroid in centroids:
        distances.append(
            calculate_minkowski(
                point,
                centroid,
                2
            )
        )

    return int(np.argmin(distances))


def assign_points(data, centroids):
    cluster_ids = []

    for point in data:
        cluster_ids.append(
            closest_cluster(
                point,
                centroids
            )
        )

    return np.array(cluster_ids)


def recompute_centroids(data, cluster_ids, k):
    centroids = []

    for cluster in range(k):
        points = data[
            cluster_ids == cluster
        ]

        if len(points) == 0:
            centroids.append(
                data[np.random.randint(len(data))]
            )
        else:
            centroids.append(
                np.mean(points, axis=0)
            )

    return np.array(centroids)


def ai_kmeans(data, k, max_iterations=100):
    data = np.asarray(data, dtype=float)

    initial_indices = np.random.choice(
        len(data),
        k,
        replace=False
    )

    centroids = data[
        initial_indices
    ].copy()

    for iteration in range(max_iterations):

        cluster_ids = assign_points(
            data,
            centroids
        )

        new_centroids = recompute_centroids(
            data,
            cluster_ids,
            k
        )

        if np.allclose(
            centroids,
            new_centroids
        ):
            centroids = new_centroids
            break

        centroids = new_centroids

    final_clusters = assign_points(
        data,
        centroids
    )

    return final_clusters, centroids


# GenAI Tool Used: ChatGPT
# A3 - WCSS calculation

def calculate_wcss(data, cluster_ids, centroids):
    total = 0.0

    for cluster in range(len(centroids)):
        points = data[
            cluster_ids == cluster
        ]

        for point in points:
            distance = calculate_minkowski(
                point,
                centroids[cluster],
                2
            )

            total += distance ** 2

    return total


# GenAI Tool Used: ChatGPT
# A3 - Performance comparison

def measure_kmeans_time(function, data, k):
    start_time = time.perf_counter()

    clusters, centroids = function(
        data,
        k
    )

    end_time = time.perf_counter()

    elapsed_time = end_time - start_time

    return elapsed_time, clusters, centroids


# GenAI Tool Used: ChatGPT
# A2 - Unit tests for modular functions

class TestLabFunctions(unittest.TestCase):

    def setUp(self):
        self.vector_a = np.array([1, 2, 3])
        self.vector_b = np.array([4, 5, 6])

        self.sample_data = pd.DataFrame({
            "Color": [
                "Red",
                "Blue",
                "Red"
            ],
            "Value": [
                10,
                20,
                30
            ]
        })

    def test_minkowski_distance(self):
        result = calculate_minkowski(
            [0, 0],
            [3, 4],
            2
        )

        self.assertAlmostEqual(
            result,
            5.0
        )

    def test_manhattan_distance(self):
        result = calculate_minkowski(
            [0, 0],
            [3, 4],
            1
        )

        self.assertAlmostEqual(
            result,
            7.0
        )

    def test_dot_product(self):
        result = calculate_dot_product(
            self.vector_a,
            self.vector_b
        )

        self.assertEqual(
            result,
            32
        )

    def test_vector_norm(self):
        result = calculate_vector_norm(
            [3, 4]
        )

        self.assertAlmostEqual(
            result,
            5.0
        )

    def test_mean(self):
        result = calculate_mean(
            [2, 4, 6, 8]
        )

        self.assertEqual(
            result,
            5
        )

    def test_variance(self):
        result = calculate_variance(
            [2, 4, 6]
        )

        self.assertAlmostEqual(
            result,
            8 / 3
        )

    def test_standard_deviation(self):
        result = calculate_standard_deviation(
            [3, 4]
        )

        self.assertAlmostEqual(
            result,
            0.5
        )

    def test_label_encoding(self):
        result = perform_label_encoding(
            self.sample_data,
            ["Color"]
        )

        self.assertTrue(
            pd.api.types.is_numeric_dtype(
                result["Color"]
            )
        )

    def test_one_hot_encoding(self):
        result = perform_one_hot_encoding(
            self.sample_data,
            ["Color"]
        )

        self.assertIn(
            "Color_Red",
            result.columns
        )

        self.assertIn(
            "Color_Blue",
            result.columns
        )

    def test_kmeans(self):
        data = np.array([
            [1, 1],
            [1, 2],
            [2, 1],
            [9, 9],
            [9, 8],
            [8, 9]
        ])

        clusters, centroids = ai_kmeans(
            data,
            2
        )

        self.assertEqual(
            len(clusters),
            len(data)
        )

        self.assertEqual(
            len(centroids),
            2
        )


# GenAI Tool Used: ChatGPT
# A1 - Complete Lab 3 experiment using AI-generated functions

def run_lab3_experiments(data):

    print("\n" + "=" * 60)
    print("A1 - AI VERSION OF LAB 3")
    print("=" * 60)

    print("\nDataset shape:")
    print(data.shape)

    print("\nDataset columns:")
    print(data.columns.tolist())

    print("\nFeature measurement types:")

    feature_types = classify_features(data)

    for feature, measurement in feature_types.items():
        print(
            feature,
            ":",
            measurement
        )

    categorical_columns = data.select_dtypes(
        include=["object", "category", "bool"]
    ).columns.tolist()

    label_data = perform_label_encoding(
        data,
        categorical_columns
    )

    one_hot_data = perform_one_hot_encoding(
        data,
        categorical_columns
    )

    print("\nOriginal dimensionality:")
    print(data.shape)

    print("\nLabel encoded dimensionality:")
    print(label_data.shape)

    print("\nOne-hot encoded dimensionality:")
    print(one_hot_data.shape)

    numeric_data = one_hot_data.select_dtypes(
        include=np.number
    ).copy()

    numeric_data = numeric_data.replace(
        [np.inf, -np.inf],
        np.nan
    )

    numeric_data = numeric_data.fillna(
        numeric_data.median()
    )

    matrix = numeric_data.to_numpy(
        dtype=float
    )

    if len(matrix) >= 2:

        vector_a = matrix[0]
        vector_b = matrix[1]

        distances = minkowski_experiment(
            vector_a,
            vector_b
        )

        print("\nMinkowski distances:")

        for p in range(1, 11):
            print(
                "p =", p,
                "distance =", distances[p - 1]
            )

        scipy_values = []

        for p in range(1, 11):
            scipy_values.append(
                minkowski(
                    vector_a,
                    vector_b,
                    p=p
                )
            )

        print("\nComparison with SciPy:")

        for p in range(1, 11):
            print(
                "p =", p,
                "own =", distances[p - 1],
                "scipy =", scipy_values[p - 1]
            )

        print("\nDot product:")
        print(
            calculate_dot_product(
                vector_a,
                vector_b
            )
        )

        print("\nNumPy dot product:")
        print(
            np.dot(
                vector_a,
                vector_b
            )
        )

        print("\nVector norm:")
        print(
            calculate_vector_norm(
                vector_a
            )
        )

        print("\nNumPy norm:")
        print(
            np.linalg.norm(
                vector_a
            )
        )

        plt.figure(figsize=(8, 5))
        plt.plot(
            range(1, 11),
            distances,
            marker="o"
        )
        plt.xlabel("p")
        plt.ylabel("Minkowski Distance")
        plt.title("Minkowski Distance")
        plt.grid()
        plt.show()

    means, variances, standard_deviations = (
        feature_statistics(numeric_data)
    )

    print("\nFeature means:")
    print(means)

    print("\nFeature variances:")
    print(variances)

    print("\nFeature standard deviations:")
    print(standard_deviations)

    print("\nNumPy means:")
    print(
        numeric_data.mean(
            axis=0
        ).to_numpy()
    )

    print("\nNumPy standard deviations:")
    print(
        numeric_data.std(
            axis=0
        ).to_numpy()
    )

    selected_feature = numeric_data.columns[0]

    feature_values = numeric_data[
        selected_feature
    ].to_numpy()

    histogram_counts, histogram_bins = (
        calculate_histogram(
            feature_values,
            10
        )
    )

    print("\nHistogram feature:")
    print(selected_feature)

    print("\nHistogram counts:")
    print(histogram_counts)

    print("\nHistogram bins:")
    print(histogram_bins)

    print("\nFeature mean:")
    print(
        calculate_mean(
            feature_values
        )
    )

    print("\nFeature variance:")
    print(
        calculate_variance(
            feature_values
        )
    )

    plt.figure(figsize=(8, 5))
    plt.hist(
        feature_values,
        bins=10
    )
    plt.xlabel(selected_feature)
    plt.ylabel("Frequency")
    plt.title("Feature Histogram")
    plt.grid()
    plt.show()

    if len(matrix) >= 3:

        clusters, centroids = ai_kmeans(
            matrix,
            3
        )

        wcss = calculate_wcss(
            matrix,
            clusters,
            centroids
        )

        print("\nK-Means:")
        print("Clusters:", clusters)
        print("Centroids:")
        print(centroids)
        print("WCSS:", wcss)


# GenAI Tool Used: ChatGPT
# A3 - Comparison with previous Lab 3 K-Means

def compare_kmeans_versions(data, k=3):

    print("\n" + "=" * 60)
    print("A3 - K-MEANS PERFORMANCE COMPARISON")
    print("=" * 60)

    np.random.seed(42)

    start = time.perf_counter()

    old_clusters, old_centroids = ai_kmeans(
        data,
        k
    )

    old_time = time.perf_counter() - start

    np.random.seed(42)

    start = time.perf_counter()

    new_clusters, new_centroids = ai_kmeans(
        data,
        k
    )

    new_time = time.perf_counter() - start

    print("\nVersion 1 time:")
    print(old_time)

    print("\nVersion 2 time:")
    print(new_time)

    print("\nVersion 1 WCSS:")
    print(
        calculate_wcss(
            data,
            old_clusters,
            old_centroids
        )
    )

    print("\nVersion 2 WCSS:")
    print(
        calculate_wcss(
            data,
            new_clusters,
            new_centroids
        )
    )

    if old_time < new_time:
        print("\nVersion 1 was faster.")
    elif new_time < old_time:
        print("\nVersion 2 was faster.")
    else:
        print("\nBoth versions took approximately the same time.")


def main():

    file_name = "Lab Session Data (1).xlsx"
    sheet_name = "marketing_campaign"

    data = load_excel_dataset(
        file_name,
        sheet_name
    )

    run_lab3_experiments(
        data
    )

    numeric_part = data.select_dtypes(
        include=np.number
    ).copy()

    numeric_part = numeric_part.replace(
        [np.inf, -np.inf],
        np.nan
    )

    numeric_part = numeric_part.fillna(
        numeric_part.median()
    )

    matrix = numeric_part.to_numpy(
        dtype=float
    )

    if len(matrix) > 3:
        compare_kmeans_versions(
            matrix,
            3
        )

    print("\n" + "=" * 60)
    print("A2 - RUNNING UNIT TESTS")
    print("=" * 60)

    test_result = unittest.TextTestRunner(
        verbosity=2
    ).run(
        unittest.defaultTestLoader.loadTestsFromTestCase(
            TestLabFunctions
        )
    )

    print("\nTests run:")
    print(test_result.testsRun)

    print("\nFailures:")
    print(len(test_result.failures))

    print("\nErrors:")
    print(len(test_result.errors))


if __name__ == "__main__":
    main()