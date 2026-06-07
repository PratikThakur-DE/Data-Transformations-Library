from data_transformations_project.transformations import transpose2d, window1d, convolution2d
import numpy as np

# Transpose example
input_matrix = [
    [1.0, 2.0, 3.0],
    [4.0, 5.0, 6.0]
]
transposed_matrix = transpose2d(input_matrix)
print("Transposed Matrix:")
print(transposed_matrix)

# Time Series Windowing example
input_array = [1.0, 2.0, 3.0, 4.0, 5.0]
size = 3
windows = window1d(input_array, size)
np.set_printoptions(precision=1, floatmode='fixed')

print("\nTime Series Windows:")
for window in windows:
    print(window)

# Cross-Correlation example
input_matrix = np.array([
    [1, 2, 3, 4],
    [5, 6, 7, 8],
    [9, 10, 11, 12],
    [13, 14, 15, 16]
])
kernel = np.array([
    [1, 0],
    [0, -1]
])
output_matrix = convolution2d(input_matrix, kernel)
print("\nCross-Correlation Output:")
print(output_matrix)