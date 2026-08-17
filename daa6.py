import matplotlib.pyplot as plt
import numpy as np


def matrix_chain_order(dims):
    """
    Matrix Chain Multiplication using Dynamic Programming.

    dims: list of dimensions
    Matrix Ai has dimensions dims[i-1] x dims[i]

    Time Complexity: O(n^3)
    Space Complexity: O(n^2)
    """

    n = len(dims) - 1

    # m[i][j] = minimum number of scalar multiplications
    # required to multiply matrices Ai ... Aj
    m = [[0] * (n + 1) for _ in range(n + 1)]

    # s[i][j] = position where optimal split occurs
    s = [[0] * (n + 1) for _ in range(n + 1)]

    # Chain length
    for length in range(2, n + 1):

        for i in range(1, n - length + 2):

            j = i + length - 1
            m[i][j] = float('inf')

            # Try every possible split
            for k in range(i, j):

                cost = (
                    m[i][k]
                    + m[k + 1][j]
                    + dims[i - 1] * dims[k] * dims[j]
                )

                if cost < m[i][j]:
                    m[i][j] = cost
                    s[i][j] = k

    return m, s


def print_optimal_parens(s, i, j):
    """Print the optimal parenthesization."""

    if i == j:
        return f"A{i}"

    k = s[i][j]

    left = print_optimal_parens(s, i, k)
    right = print_optimal_parens(s, k + 1, j)

    return f"({left} × {right})"


def print_dp_table(m, n):
    """Print the DP cost table."""

    print("\nDP Cost Table m[i][j]:")
    print()

    print(f"{'':>8}", end="")

    for j in range(1, n + 1):
        print(f"{'A' + str(j):>10}", end="")

    print()

    for i in range(1, n + 1):

        print(f"{'A' + str(i):>8}", end="")

        for j in range(1, n + 1):

            if j < i:
                print(f"{'---':>10}", end="")
            else:
                print(f"{m[i][j]:>10}", end="")

        print()


def plot_dp_graph(m, n):
    """
    Display the DP table as a heatmap graph.
    """

    # Convert DP table to NumPy array
    data = np.array([
        [m[i][j] if j >= i else np.nan
         for j in range(1, n + 1)]
        for i in range(1, n + 1)
    ], dtype=float)

    plt.figure(figsize=(8, 6))

    # Heatmap
    plt.imshow(data, cmap="viridis", interpolation="nearest")

    # Add values inside cells
    for i in range(n):
        for j in range(n):

            if not np.isnan(data[i][j]):
                plt.text(
                    j,
                    i,
                    int(data[i][j]),
                    ha="center",
                    va="center",
                    color="white",
                    fontsize=11
                )

    # Axis labels
    plt.xticks(
        range(n),
        [f"A{i}" for i in range(1, n + 1)]
    )

    plt.yticks(
        range(n),
        [f"A{i}" for i in range(1, n + 1)]
    )

    plt.xlabel("Ending Matrix (j)")
    plt.ylabel("Starting Matrix (i)")
    plt.title("Matrix Chain Multiplication – DP Cost Graph")

    plt.colorbar(label="Minimum Scalar Multiplications")

    plt.tight_layout()
    plt.show()


# ---------------------------------------------------------
# MAIN PROGRAM
# ---------------------------------------------------------

# Matrix dimensions:
# A1 = 10 x 30
# A2 = 30 x 5
# A3 = 5 x 60
# A4 = 60 x 10

dims = [10, 30, 5, 60, 10]

n = len(dims) - 1

print("Matrix Dimensions:")
print("------------------")

for i in range(n):
    print(f"A{i + 1}: {dims[i]} x {dims[i + 1]}")


# Calculate optimal order
m, s = matrix_chain_order(dims)


# Display minimum cost
print("\nMinimum Scalar Multiplications:")
print(m[1][n])


# Display optimal parenthesization
print("\nOptimal Parenthesization:")
print(print_optimal_parens(s, 1, n))


# Display DP table
print_dp_table(m, n)


# Display graph
plot_dp_graph(m, n)