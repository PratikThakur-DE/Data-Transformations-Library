import numpy as np
from data_transformations_project.transformations import (
    transpose2d,
    window1d,
    convolution2d,
)


def test_transpose2d():
    input_matrix = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
    expected_output = [[1.0, 4.0], [2.0, 5.0], [3.0, 6.0]]
    assert (
        transpose2d(input_matrix) == expected_output
    ), "Test failed for input_matrix: [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]"

    input_matrix = [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]
    expected_output = [[1.0, 3.0, 5.0], [2.0, 4.0, 6.0]]
    assert (
        transpose2d(input_matrix) == expected_output
    ), "Test failed for input_matrix: [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]"

    input_matrix = [[1.0]]
    expected_output = [[1.0]]
    assert (
        transpose2d(input_matrix) == expected_output
    ), "Test failed for input_matrix: [[1.0]]"


def test_window1d():
    input_array = [1.0, 2.0, 3.0, 4.0, 5.0]
    size = 3
    expected_output = [[1.0, 2.0, 3.0], [2.0, 3.0, 4.0], [3.0, 4.0, 5.0]]
    result = window1d(input_array, size)
    # Convert NumPy arrays to lists for comparison
    result_as_lists = [r.tolist() if isinstance(r, np.ndarray) else r for r in result]
    assert (
        result_as_lists == expected_output
    ), f"Expected {expected_output}, but got {result_as_lists}"

    input_array = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    expected_output = [[1.0, 2.0, 3.0], [2.0, 3.0, 4.0], [3.0, 4.0, 5.0]]
    result = window1d(input_array, size)
    result_as_lists = [r.tolist() if isinstance(r, np.ndarray) else r for r in result]
    assert (
        result_as_lists == expected_output
    ), f"Expected {expected_output}, but got {result_as_lists}"

    input_array = [1.0, 2.0, 3.0, 4.0, 5.0]
    size = 2
    shift = 2
    expected_output = [[1.0, 2.0], [3.0, 4.0]]
    result = window1d(input_array, size, shift)
    result_as_lists = [r.tolist() if isinstance(r, np.ndarray) else r for r in result]
    assert (
        result_as_lists == expected_output
    ), f"Expected {expected_output}, but got {result_as_lists}"


def test_convolution2d():
    input_matrix = np.array(
        [[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12], [13, 14, 15, 16]]
    )
    kernel = np.array([[1, 0], [0, -1]])
    expected_output = np.array(
        [[1 - 6, 2 - 7, 3 - 8], [5 - 10, 6 - 11, 7 - 12], [9 - 14, 10 - 15, 11 - 16]]
    )
    result = convolution2d(input_matrix, kernel)
    assert np.array_equal(
        result, expected_output
    ), f"Expected {expected_output}, but got {result}"

    input_matrix = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
    kernel = np.array([[1, 2], [3, 4]])
    expected_output = np.array(
        [
            [1 * 1 + 2 * 2 + 4 * 3 + 5 * 4, 2 * 1 + 3 * 2 + 5 * 3 + 6 * 4],
            [4 * 1 + 5 * 2 + 7 * 3 + 8 * 4, 5 * 1 + 6 * 2 + 8 * 3 + 9 * 4],
        ]
    )
    result = convolution2d(input_matrix, kernel)
    assert np.array_equal(
        result, expected_output
    ), f"Expected {expected_output}, but got {result}"


if __name__ == "__main__":
    test_transpose2d()
    test_window1d()
    test_convolution2d()
    print("All tests passed.")
