import math

import matplotlib.pyplot as plt
import numpy as np


# for Task 2

def apply_operation(img, operation, scalar=None):
    result = img.copy()

    height, width, channels = img.shape

    for i in range(height):
        for j in range(width):
            for k in range(channels):
                pixel = int(img[i, j, k])

                if scalar is None:
                    value = operation(pixel)
                else:
                    value = operation(pixel, scalar)

                if value > 255:
                    value = 255
                elif value < 0:
                    value = 0

                result[i, j, k] = value

    return result


def addition(pixel, scalar):
    return pixel + scalar


def subtraction(pixel, scalar):
    return pixel - scalar


def multiplication(pixel, scalar):
    return int(pixel * scalar)


def division(pixel, scalar):
    if scalar == 0:
        raise ValueError("Scalar cannot be zero")

    return int(pixel / scalar)


def complement(pixel):
    return 255 - pixel


def solarization(pixel, threshold=128):
    return 255 if pixel > threshold else 0


def eliminate_channel(img, channel):
    result = img.copy()

    channels = {'B': 0, 'G': 1, 'R': 2}
    channel = channel.upper()

    if channel not in channels:
        raise ValueError("Channel must be 'R', 'G', or 'B'")

    selected_channel = channels[channel]

    height, width, _ = img.shape

    for i in range(height):
        for j in range(width):
            result[i, j, selected_channel] = 0

    return result


def show_image(img, label=None):
    height, width, _ = img.shape
    rgb_img = img.copy()

    for i in range(height):
        for j in range(width):
            rgb_img[i, j, 0] = img[i, j, 2]
            rgb_img[i, j, 1] = img[i, j, 1]
            rgb_img[i, j, 2] = img[i, j, 0]

    plt.imshow(rgb_img)

    if label:
        plt.title(label)

    plt.axis('off')
    plt.show()


# For Task 3

def histogram_stretching(img):
    result = img.copy()

    height, width, channels = img.shape

    for k in range(channels):
        min_value = 255
        max_value = 0


        for i in range(height):
            for j in range(width):
                pixel = int(img[i, j, k])

                if pixel < min_value:
                    min_value = pixel

                if pixel > max_value:
                    max_value = pixel


        if max_value == min_value:
            continue

        # Stretch pixel values
        for i in range(height):
            for j in range(width):
                pixel = int(img[i, j, k])

                value = (pixel - min_value) * 255 / (max_value - min_value)

                result[i, j, k] = int(value)

    return result



def histogram_equalization(img):
    result = img.copy()

    height, width, channels = img.shape
    total_pixels = height * width

    for k in range(channels):
        histogram = [0] * 256

         # histogram
        for i in range(height):
            for j in range(width):
                pixel = int(img[i, j, k])
                histogram[pixel] += 1

        #  PDF
        pdf = [0.0] * 256

        for value in range(256):
            pdf[value] = histogram[value] / total_pixels

        #  CDF
        cdf = [0.0] * 256
        cdf[0] = pdf[0]

        for value in range(1, 256):
            cdf[value] = cdf[value - 1] + pdf[value]

        #  CDF and rounding
        for i in range(height):
            for j in range(width):
                pixel = int(img[i, j, k])

                value = round(cdf[pixel] * 255)

                result[i, j, k] = value

    return result


# For Task 4

def add_salt_and_pepper_noise(img, amount=0.05):
    result = img.copy()

    height, width, _ = img.shape


    random_values = np.random.rand(height, width)

    result[random_values < amount / 2] = 0          # pepper
    result[random_values > 1 - amount / 2] = 255    # salt

    return result


def median_filter(img, size=3):
    result = img.copy()

    height, width, channels = img.shape
    offset = size // 2

    for i in range(height):
        for j in range(width):
            for k in range(channels):
                window = []

                # Collect the neighbours (border pixels are repeated)
                for m in range(-offset, offset + 1):
                    for n in range(-offset, offset + 1):
                        row = min(max(i + m, 0), height - 1)
                        col = min(max(j + n, 0), width - 1)

                        window.append(int(img[row, col, k]))

                window.sort()

                result[i, j, k] = window[len(window) // 2]

    return result


def calculate_snr(original, processed):
    height, width, channels = original.shape

    signal_power = 0
    noise_power = 0

    for i in range(height):
        for j in range(width):
            for k in range(channels):
                original_pixel = int(original[i, j, k])
                processed_pixel = int(processed[i, j, k])

                signal_power += original_pixel ** 2
                noise_power += (original_pixel - processed_pixel) ** 2

    # if images are identical
    if noise_power == 0:
        return float('inf')

    return 10 * math.log10(signal_power / noise_power)


def apply_kernel(img, kernel):
    result = img.copy()

    height, width, channels = img.shape
    size = len(kernel)
    offset = size // 2

    for i in range(height):
        for j in range(width):
            for k in range(channels):
                value = 0

                for m in range(size):
                    for n in range(size):
                        row = min(max(i + m - offset, 0), height - 1)
                        col = min(max(j + n - offset, 0), width - 1)

                        value += int(img[row, col, k]) * kernel[m][n]

                if value > 255:
                    value = 255
                elif value < 0:
                    value = 0

                result[i, j, k] = int(value)

    return result


def mean_filter(img, size=3):
    weight = 1 / (size * size)
    kernel = [[weight] * size for _ in range(size)]

    return apply_kernel(img, kernel)


def laplacian_sharpening(img):

    kernel = [
        [0, -1, 0],
        [-1, 5, -1],
        [0, -1, 0],
    ]

    return apply_kernel(img, kernel)


def sobel_edge_detection(img):
    result = img.copy()

    height, width, _ = img.shape

    sobel_x = [
        [-1, 0, 1],
        [-2, 0, 2],
        [-1, 0, 1],
    ]

    sobel_y = [
        [-1, -2, -1],
        [0, 0, 0],
        [1, 2, 1],
    ]

  
    gray = [[0] * width for _ in range(height)]

    for i in range(height):
        for j in range(width):
            gray[i][j] = (0.114 * int(img[i, j, 0])
                          + 0.587 * int(img[i, j, 1])
                          + 0.299 * int(img[i, j, 2]))


    for i in range(height):
        for j in range(width):
            gx = 0
            gy = 0

            for m in range(3):
                for n in range(3):
                    row = min(max(i + m - 1, 0), height - 1)
                    col = min(max(j + n - 1, 0), width - 1)

                    gx += gray[row][col] * sobel_x[m][n]
                    gy += gray[row][col] * sobel_y[m][n]

            value = math.sqrt(gx ** 2 + gy ** 2)

            if value > 255:
                value = 255

            for k in range(3):
                result[i, j, k] = int(value)

    return result
