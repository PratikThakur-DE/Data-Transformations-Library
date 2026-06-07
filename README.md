# Data Transformations

**Version:** 0.1.1

## Description

A Python library for common data transformations, including functions for transposing 2D matrices, generating time series windows from 1D arrays, and performing 2D cross-correlation operations. This library is designed to assist with data preprocessing tasks commonly encountered in machine learning workflows.

## Installation

You can install the library using pip:

```
pip install data_transformations_project
```

## Usage
You can find a detailed usage example in the example.py file included in the project. Here are the usage examples:

### Transpose

The `transpose2d` function transposes a 2D matrix (list of lists) with validation to ensure the input is a 2D list and all rows have the same length.


```
from data_transformations.transformations import transpose2d

input_matrix = [
    [1.0, 2.0, 3.0],
    [4.0, 5.0, 6.0]
]
transposed_matrix = transpose2d(input_matrix)
print(transposed_matrix)  # Output: [[1.0, 4.0], [2.0, 5.0], [3.0, 6.0]]
```

### Time Series Windowing

The `window1d` function generates time series windows from a 1D array. Added validation ensures the input array is a list or numpy array, and that the size, shift, and stride parameters are valid.

```
from data_transformations.transformations import window1d
import numpy as np

input_array = [1.0, 2.0, 3.0, 4.0, 5.0]
size = 3
windows = window1d(input_array, size)
print(windows)  # Output: [array([1., 2., 3.]), array([2., 3., 4.]), array([3., 4., 5.])]
```

### Cross-Correlation

The `convolution2d` function performs a 2D cross-correlation operation on an input matrix with a given kernel. Added validation ensures the input matrix and kernel are 2D numpy arrays, and that the stride parameter is valid.

```
from data_transformations.transformations import convolution2d
import numpy as np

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
print(output_matrix)  # Output: array([[-5., -5., -5.], [-5., -5., -5.], [-5., -5., -5.]])
```

## Testing

To run the tests, you can use the following command:

```
python tests/test_transformations.py
```

### Testing Using the pytest Framework

To ensure better structure and readability of your tests, follow these steps:

Step 1: Install pytest
If you haven't already installed pytest, you can do so with:

```
pip install pytest
```

Step 2: Running the Tests
You can run the tests by simply executing the following command in your terminal:
```
pytest
```

## License

This project is not licensed under any specific license. All rights are reserved. You may not use, distribute, or modify this code without explicit permission from the author.

## Author

### Pratik Thakur