import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial.distance import minkowski


def read_data(file_name, sheet_name):
    return pd.read_excel(file_name, sheet_name=sheet_name)


def find_feature_types(dataframe):
    result = {}

    for name in dataframe.columns:
        series = dataframe[name]

        if name == "ID":
            result[name] = "Ratio"
        elif pd.api.types.is_datetime64_any_dtype(series):
            result[name] = "Interval"
        elif pd.api.types.is_numeric_dtype(series):
            result[name] = "Ratio"
        else:
            result[name] = "Nominal"

    return result


def label_encoding(dataframe, categorical_columns):
    result = dataframe.copy()
    mappings = {}

    for column_name in categorical_columns:
        categories = list(result[column_name].dropna().unique())
        conversion = {}

        for number, category in enumerate(categories):
            conversion[category] = number

        result[column_name] = result[column_name].map(conversion)
        mappings[column_name] = conversion

    return result, mappings


def one_hot_encoding(dataframe, categorical_columns):
    result = dataframe.copy()

    for column_name in categorical_columns:
        categories = list(result[column_name].dropna().unique())

        for category in categories:
            encoded_name = str(column_name) + "_" + str(category)

            result[encoded_name] = (
                result[column_name] == category
            ).astype(int)

        result = result.drop(column_name, axis=1)

    return result


def numerical_dataframe(dataframe):
    result = dataframe.select_dtypes(include=np.number).copy()
    result = result.replace([np.inf, -np.inf], np.nan)
    result = result.fillna(result.median())
    return result


def generalized_distance(first_vector, second_vector, order):
    first = np.asarray(first_vector, dtype=float)
    second = np.asarray(second_vector, dtype=float)

    difference = np.abs(first - second)
    powered_difference = difference ** order

    return np.sum(powered_difference) ** (1 / order)


def distances_for_orders(first_vector, second_vector, maximum_order):
    values = []

    for order in range(1, maximum_order + 1):
        distance = generalized_distance(
            first_vector,
            second_vector,
            order
        )
        values.append(distance)

    return values


def vector_dot(first_vector, second_vector):
    first = np.asarray(first_vector, dtype=float)
    second = np.asarray(second_vector, dtype=float)

    total = 0.0

    for index in range(len(first)):
        total += first[index] * second[index]

    return total


def vector_length(vector):
    values = np.asarray(vector, dtype=float)
    squared_sum = 0.0

    for value in values:
        squared_sum += value * value

    return np.sqrt(squared_sum)


def own_mean(values):
    values = np.asarray(values, dtype=float)
    total = 0.0

    for value in values:
        total += value

    return total / len(values)


def own_variance(values):
    values = np.asarray(values, dtype=float)
    average = own_mean(values)
    squared_deviations = 0.0

    for value in values:
        squared_deviations += (value - average) ** 2

    return squared_deviations / len(values)


def own_standard_deviation(values):
    return np.sqrt(own_variance(values))


def column_means(dataframe):
    values = []

    for column_name in dataframe.columns:
        values.append(
            own_mean(dataframe[column_name].to_numpy())
        )

    return np.asarray(values)


def column_variances(dataframe):
    values = []

    for column_name in dataframe.columns:
        values.append(
            own_variance(dataframe[column_name].to_numpy())
        )

    return np.asarray(values)


def column_standard_deviations(dataframe):
    values = []

    for column_name in dataframe.columns:
        values.append(
            own_standard_deviation(
                dataframe[column_name].to_numpy()
            )
        )

    return np.asarray(values)


def make_histogram(values, number_of_bins):
    return np.histogram(values, bins=number_of_bins)


def nearest_centroid(point, centroids):
    distances = []

    for centroid in centroids:
        distances.append(
            generalized_distance(point, centroid, 2)
        )

    return np.argmin(distances)


def create_clusters(dataset, centroids):
    assignments = []

    for point in dataset:
        assignments.append(
            nearest_centroid(point, centroids)
        )

    return np.asarray(assignments)


def update_centroids(dataset, assignments, number_of_clusters):
    new_centroids = []

    for cluster_number in range(number_of_clusters):
        members = dataset[assignments == cluster_number]

        if len(members) == 0:
            replacement = dataset[
                np.random.randint(0, len(dataset))
            ]
            new_centroids.append(replacement)
        else:
            new_centroids.append(
                np.mean(members, axis=0)
            )

    return np.asarray(new_centroids)


def implement_kmeans(dataset, number_of_clusters, maximum_iterations=100):
    dataset = np.asarray(dataset, dtype=float)

    selected = np.random.choice(
        len(dataset),
        number_of_clusters,
        replace=False
    )

    centroids = dataset[selected].copy()

    for _ in range(maximum_iterations):
        assignments = create_clusters(
            dataset,
            centroids
        )

        updated = update_centroids(
            dataset,
            assignments,
            number_of_clusters
        )

        if np.allclose(centroids, updated):
            break

        centroids = updated

    assignments = create_clusters(
        dataset,
        centroids
    )

    return assignments, centroids


def calculate_wcss(dataset, assignments, centroids):
    total = 0.0

    for cluster_number in range(len(centroids)):
        members = dataset[
            assignments == cluster_number
        ]

        for point in members:
            distance = generalized_distance(
                point,
                centroids[cluster_number],
                2
            )
            total += distance ** 2

    return total


def experiment_with_dataset(dataframe, title):
    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)

    categorical = dataframe.select_dtypes(
        include=["object", "category", "bool"]
    ).columns.tolist()

    print("\nCategorical columns:")
    print(categorical)

    label_data, label_maps = label_encoding(
        dataframe,
        categorical
    )

    one_hot_data = one_hot_encoding(
        dataframe,
        categorical
    )

    print("\nOriginal dimensions:")
    print(dataframe.shape)

    print("\nLabel encoded dimensions:")
    print(label_data.shape)

    print("\nOne-hot encoded dimensions:")
    print(one_hot_data.shape)

    numeric_data = numerical_dataframe(one_hot_data)

    if len(numeric_data) >= 2:
        matrix = numeric_data.to_numpy(dtype=float)

        first_vector = matrix[0]
        second_vector = matrix[1]

        distances = distances_for_orders(
            first_vector,
            second_vector,
            10
        )

        print("\nMinkowski distances:")

        for order in range(1, 11):
            print(
                "p =", order,
                "distance =", distances[order - 1]
            )

        plt.figure(figsize=(8, 5))
        plt.plot(
            range(1, 11),
            distances,
            marker="o"
        )
        plt.xlabel("Minkowski order (p)")
        plt.ylabel("Distance")
        plt.title("Minkowski Distance vs p")
        plt.grid()
        plt.show()

        print("\nComparison with SciPy:")

        for order in range(1, 11):
            own_value = generalized_distance(
                first_vector,
                second_vector,
                order
            )

            scipy_value = minkowski(
                first_vector,
                second_vector,
                p=order
            )

            print(
                "p =", order,
                "own =", own_value,
                "scipy =", scipy_value
            )

        own_dot_product = vector_dot(
            first_vector,
            second_vector
        )

        numpy_dot_product = np.dot(
            first_vector,
            second_vector
        )

        print("\nDot product:")
        print("Own function:", own_dot_product)
        print("NumPy:", numpy_dot_product)

        own_first_length = vector_length(first_vector)
        own_second_length = vector_length(second_vector)

        numpy_first_length = np.linalg.norm(first_vector)
        numpy_second_length = np.linalg.norm(second_vector)

        print("\nVector lengths:")
        print("First vector - own:", own_first_length)
        print("First vector - NumPy:", numpy_first_length)
        print("Second vector - own:", own_second_length)
        print("Second vector - NumPy:", numpy_second_length)

    means = column_means(numeric_data)
    variances = column_variances(numeric_data)
    standard_deviations = column_standard_deviations(
        numeric_data
    )

    numpy_means = numeric_data.mean(axis=0).to_numpy()
    numpy_standard_deviations = (
        numeric_data.std(axis=0).to_numpy()
    )

    print("\nFeature means using own function:")
    print(means)

    print("\nFeature variances using own function:")
    print(variances)

    print("\nFeature standard deviations using own function:")
    print(standard_deviations)

    print("\nFeature means using NumPy:")
    print(numpy_means)

    print("\nFeature standard deviations using NumPy:")
    print(numpy_standard_deviations)

    print("\nDifference between own mean and NumPy:")
    print(means - numpy_means)

    print("\nDifference between own standard deviation and NumPy:")
    print(
        standard_deviations -
        numpy_standard_deviations
    )

    if len(numeric_data.columns) > 0:
        selected_feature = numeric_data.columns[0]
        feature_values = numeric_data[
            selected_feature
        ].to_numpy()

        counts, intervals = make_histogram(
            feature_values,
            10
        )

        print("\nHistogram feature:")
        print(selected_feature)

        print("\nHistogram counts:")
        print(counts)

        print("\nHistogram intervals:")
        print(intervals)

        print("\nFeature mean:")
        print(own_mean(feature_values))

        print("\nFeature variance:")
        print(own_variance(feature_values))

        plt.figure(figsize=(8, 5))
        plt.hist(
            feature_values,
            bins=10
        )
        plt.xlabel(selected_feature)
        plt.ylabel("Frequency")
        plt.title("Feature Distribution")
        plt.grid()
        plt.show()

    if len(numeric_data) >= 3:
        matrix = numeric_data.to_numpy(dtype=float)

        cluster_count = 3

        assignments, centroids = implement_kmeans(
            matrix,
            cluster_count
        )

        wcss = calculate_wcss(
            matrix,
            assignments,
            centroids
        )

        print("\nK-Means results:")
        print("Number of clusters:", cluster_count)

        print("\nCluster assignments:")
        print(assignments)

        print("\nCentroids:")
        print(centroids)

        print("\nWCSS:")
        print(wcss)

    return label_data, one_hot_data


def main():
    file_name = "Lab Session Data (1).xlsx"
    sheet_name = "marketing_campaign"

    dataframe = read_data(
        file_name,
        sheet_name
    )

    print("Dataset shape:")
    print(dataframe.shape)

    print("\nDataset columns:")
    print(dataframe.columns.tolist())

    print("\nFirst five records:")
    print(dataframe.head())

    print("\nA1 - Feature measurement types:")

    feature_types = find_feature_types(
        dataframe
    )

    for feature, measurement in feature_types.items():
        print(
            feature,
            ":",
            measurement
        )

    experiment_with_dataset(
        dataframe,
        "Marketing Campaign Dataset"
    )


if __name__ == "__main__":
    main()