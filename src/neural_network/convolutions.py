import numpy as np


class Convolutions:
    identity = np.array([[0, 0, 0], [0, 1, 0], [0, 0, 0]])

    # Sharpening filters
    sharpen = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
    strong_sharpen = np.array([[-1, -1, -1], [-1, 9, -1], [-1, -1, -1]])
    emboss = np.array([[-2, -1, 0], [-1, 1, 1], [0, 1, 2]])

    # Laplacian filters
    laplacian_4 = np.array([[0, -1, 0], [-1, 4, -1], [0, -1, 0]])
    laplacian_8 = np.array([[-1, -1, -1], [-1, 8, -1], [-1, -1, -1]])

    # Sobel filters
    sobel_x = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]])
    sobel_y = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]])
    prewitt_x = np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]])
    prewitt_y = np.array([[-1, -1, -1], [0, 0, 0], [1, 1, 1]])
    scharr_x = np.array([[-3, 0, 3], [-10, 0, 10], [-3, 0, 3]])
    scharr_y = np.array([[-3, -10, -3], [0, 0, 0], [3, 10, 3]])
