import numpy as np
import pytest
from data_transformations_project.transformations import (
    transpose2d,
    window1d,
    convolution2d,
)


class TestTranspose2D:
    """Test class for the transpose2d function."""

    def test_transpose_square_matrix(self):
        """Test transposing a square matrix."""
        input_matrix = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
        expected_output = [[1.0, 4.0], [2.0, 5.0], [3.0, 6.0]]
        assert transpose2d(input_matrix) == expected_output

    def test_transpose_rectangular_matrix(self):
        """Test transposing a rectangular matrix."""
        input_matrix = [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]
        expected_output = [[1.0, 3.0, 5.0], [2.0, 4.0, 6.0]]
        assert transpose2d(input_matrix) == expected_output

    def test_transpose_single_element_matrix(self):
        """Test transposing a single element matrix."""
        input_matrix = [[1.0]]
        expected_output = [[1.0]]
        assert transpose2d(input_matrix) == expected_output


class TestWindow1D:
    """Test class for the window1d function."""

    def test_window_basic(self):
        """Test generating time series windows with default parameters."""
        input_array = [1.0, 2.0, 3.0, 4.0, 5.0]
        size = 3
        expected_output = [
            np.array([1.0, 2.0, 3.0]),
            np.array([2.0, 3.0, 4.0]),
            np.array([3.0, 4.0, 5.0]),
        ]
        result = window1d(input_array, size)
        assert all(np.array_equal(a, b) for a, b in zip(result, expected_output))

    def test_window_with_numpy_array(self):
        """Test generating time series windows from a numpy array."""
        input_array = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        size = 3
        expected_output = [
            np.array([1.0, 2.0, 3.0]),
            np.array([2.0, 3.0, 4.0]),
            np.array([3.0, 4.0, 5.0]),
        ]
        result = window1d(input_array, size)
        assert all(np.array_equal(a, b) for a, b in zip(result, expected_output))

    def test_window_with_shift(self):
        """Test generating time series windows with a specified shift."""
        input_array = [1.0, 2.0, 3.0, 4.0, 5.0]
        size = 2
        shift = 2
        expected_output = [np.array([1.0, 2.0]), np.array([3.0, 4.0])]
        result = window1d(input_array, size, shift)
        assert all(np.array_equal(a, b) for a, b in zip(result, expected_output))


class TestConvolution2D:
    """Test class for the convolution2d function."""

    def test_convolution_basic(self):
        """Test performing 2D cross-correlation with a basic kernel."""
        input_matrix = np.array(
            [[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12], [13, 14, 15, 16]]
        )
        kernel = np.array([[1, 0], [0, -1]])
        expected_output = np.array(
            [
                [1 - 6, 2 - 7, 3 - 8],
                [5 - 10, 6 - 11, 7 - 12],
                [9 - 14, 10 - 15, 11 - 16],
            ]
        )
        result = convolution2d(input_matrix, kernel)
        assert np.array_equal(result, expected_output)

    def test_convolution_with_different_kernel(self):
        """Test performing 2D cross-correlation with a different kernel."""
        input_matrix = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
        kernel = np.array([[1, 2], [3, 4]])
        expected_output = np.array(
            [
                [1 * 1 + 2 * 2 + 4 * 3 + 5 * 4, 2 * 1 + 3 * 2 + 5 * 3 + 6 * 4],
                [4 * 1 + 5 * 2 + 7 * 3 + 8 * 4, 5 * 1 + 6 * 2 + 8 * 3 + 9 * 4],
            ]
        )
        result = convolution2d(input_matrix, kernel)
        assert np.array_equal(result, expected_output)


if __name__ == "__main__":
    pytest.main()
