import base64
import io

import cv2
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

from image_processing import (
    add_salt_and_pepper_noise,
    addition,
    apply_kernel,
    apply_operation,
    calculate_snr,
    complement,
    division,
    eliminate_channel,
    histogram_equalization,
    histogram_stretching,
    laplacian_sharpening,
    mean_filter,
    median_filter,
    multiplication,
    sobel_edge_detection,
    solarization,
    subtraction,
)


# Every operation the user can choose, grouped like the tasks
OPERATIONS = {
    "Arithmetic": ["Addition", "Subtraction", "Multiplication", "Division"],
    "Point operations": ["Complement", "Solarization", "Channel Elimination"],
    "Histogram": ["Histogram Stretching", "Histogram Equalization"],
    "Noise": ["Salt-and-Pepper Noise"],
    "Smoothing": ["Median Filter", "Mean Filter"],
    "Sharpening": ["Laplacian Sharpening", "Custom Kernel"],
    "Edge detection": ["Sobel Edge Detection"],
}


def get_parameters(operation):
    """Shows the inputs needed by the chosen operation and returns them."""
    params = {}

    if operation in ("Addition", "Subtraction"):
        params["scalar"] = st.number_input("Scalar", min_value=0, max_value=255, value=50)

    elif operation == "Multiplication":
        params["scalar"] = st.number_input("Scalar", min_value=0.0, value=2.0, step=0.1)

    elif operation == "Division":
        params["scalar"] = st.number_input("Scalar", min_value=0.1, value=2.0, step=0.1)

    elif operation == "Solarization":
        params["threshold"] = st.slider("Threshold", 0, 255, 128)

    elif operation == "Channel Elimination":
        params["channel"] = st.selectbox("Channel to eliminate", ["R", "G", "B"])

    elif operation == "Salt-and-Pepper Noise":
        params["amount"] = st.slider("Noise amount", 0.01, 0.50, 0.05, step=0.01)

    elif operation in ("Median Filter", "Mean Filter"):
        params["size"] = st.selectbox("Window size", [3, 5, 7])

    elif operation == "Custom Kernel":
        params["kernel_text"] = st.text_area(
            "Kernel (one row per line, numbers separated by spaces)",
            value="0 -1 0\n-1 5 -1\n0 -1 0",
        )

    return params


def parse_kernel(text):
    kernel = []

    for line in text.strip().splitlines():
        row = [float(number) for number in line.replace(",", " ").split()]

        if row:
            kernel.append(row)

    size = len(kernel)

    if size == 0 or size % 2 == 0:
        raise ValueError("The kernel must have an odd number of rows (3x3, 5x5, ...)")

    for row in kernel:
        if len(row) != size:
            raise ValueError("The kernel must be square (same number of rows and columns)")

    return kernel


def run_operation(img, operation, params):
    """Calls the matching function from image_processing.py."""
    if operation == "Addition":
        return apply_operation(img, addition, params["scalar"])

    if operation == "Subtraction":
        return apply_operation(img, subtraction, params["scalar"])

    if operation == "Multiplication":
        return apply_operation(img, multiplication, params["scalar"])

    if operation == "Division":
        return apply_operation(img, division, params["scalar"])

    if operation == "Complement":
        return apply_operation(img, complement)

    if operation == "Solarization":
        return apply_operation(img, solarization, params["threshold"])

    if operation == "Channel Elimination":
        return eliminate_channel(img, params["channel"])

    if operation == "Histogram Stretching":
        return histogram_stretching(img)

    if operation == "Histogram Equalization":
        return histogram_equalization(img)

    if operation == "Salt-and-Pepper Noise":
        return add_salt_and_pepper_noise(img, params["amount"])

    if operation == "Median Filter":
        return median_filter(img, params["size"])

    if operation == "Mean Filter":
        return mean_filter(img, params["size"])

    if operation == "Laplacian Sharpening":
        return laplacian_sharpening(img)

    if operation == "Custom Kernel":
        return apply_kernel(img, parse_kernel(params["kernel_text"]))

    if operation == "Sobel Edge Detection":
        return sobel_edge_detection(img)

    raise ValueError("Unknown operation: " + operation)


# A contrast difference below this counts as SMALL
CONTRAST_THRESHOLD = 150

# Width of each bar in the histogram (8 levels per bar -> 32 bars)
BIN_WIDTH = 8


def to_gray(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def analyze_histogram(img):
    """Counts how many pixels have each gray level and measures the
    contrast difference of the image.

    The contrast difference is the range that holds 98% of the pixels
    (1st to 99th percentile), so a few stray very dark / very bright
    pixels do not hide a low-contrast image."""
    gray = to_gray(img)

    low = int(np.percentile(gray, 1))
    high = int(np.percentile(gray, 99))
    contrast_range = high - low

    stats = {
        "gray": gray,
        "min": int(gray.min()),
        "max": int(gray.max()),
        "low": low,
        "high": high,
        "range": contrast_range,
        "mean": float(gray.mean()),
        "std": float(gray.std()),
    }

    if contrast_range < CONTRAST_THRESHOLD:
        recommendation = "Histogram Stretching"
        reason = (
            "98% of the pixels lie between " + str(low) + " and " + str(high)
            + ", a range of only " + str(contrast_range) + " out of 255 "
            "(contrast difference is SMALL, below " + str(CONTRAST_THRESHOLD) + "). "
            "The bars are squeezed into a narrow band, so stretching them "
            "linearly to [0, 255] spreads them over the full scale."
        )
    else:
        recommendation = "Histogram Equalization"
        reason = (
            "98% of the pixels lie between " + str(low) + " and " + str(high)
            + ", a range of " + str(contrast_range) + " out of 255 "
            "(contrast difference is BIG, " + str(CONTRAST_THRESHOLD) + " or more). "
            "The values already reach both ends of the scale, so stretching would "
            "barely change the image. Equalization uses the CDF to spread out the "
            "crowded bars so the histogram becomes flatter."
        )

    return stats, recommendation, reason


def draw_histogram(gray, title):
    """Frequency histogram: one bar per group of gray levels,
    bar height = number of pixels in that group."""
    figure, axis = plt.subplots(figsize=(6, 3.5))

    bins = list(range(0, 256 + BIN_WIDTH, BIN_WIDTH))
    axis.hist(gray.ravel(), bins=bins, color="teal", edgecolor="black")

    axis.set_xlim(0, 256)
    axis.set_xticks(range(0, 257, 32))
    axis.set_title(title)
    axis.set_xlabel("Pixel value")
    axis.set_ylabel("Number of pixels")
    figure.tight_layout()

    return figure


def show_image(img, caption=None):
    """Shows a BGR image embedded directly in the page.
    (st.image serves files through Streamlit's media server, which fails with
    some Streamlit/Starlette versions, so the image is embedded as base64.)"""
    data = base64.b64encode(cv2.imencode(".png", img)[1].tobytes()).decode()
    st.markdown(
        '<img src="data:image/png;base64,' + data + '" style="max-width:100%">',
        unsafe_allow_html=True,
    )

    if caption:
        st.caption(caption)


def show_figure(figure):
    buffer = io.BytesIO()
    figure.savefig(buffer, format="png", dpi=100)
    plt.close(figure)

    data = base64.b64encode(buffer.getvalue()).decode()
    st.markdown(
        '<img src="data:image/png;base64,' + data + '" style="max-width:100%">',
        unsafe_allow_html=True,
    )


def show_histogram_analysis(img, title):
    stats, recommendation, reason = analyze_histogram(img)

    show_figure(draw_histogram(stats["gray"], title))

    st.table({
        "Measure": ["Min", "Max", "98% of pixels between", "Contrast difference", "Std deviation"],
        "Value": [
            str(stats["min"]),
            str(stats["max"]),
            str(stats["low"]) + " and " + str(stats["high"]),
            str(stats["range"]),
            str(round(stats["std"], 1)),
        ],
    })

    return stats, recommendation, reason


def show_channel_analysis(img):
    """Splits the image into its R, G and B channels and shows each one
    as a grayscale image (bright = a lot of that color, dark = little)."""
    b, g, r = cv2.split(img)

    figure, axes = plt.subplots(1, 3, figsize=(12, 4))

    for axis, channel, title in zip(axes, (r, g, b), ("Red", "Green", "Blue")):
        axis.imshow(channel, cmap="gray", vmin=0, vmax=255)
        axis.set_title(title + " (mean " + str(round(float(channel.mean()))) + ")")
        axis.axis("off")

    figure.tight_layout()
    show_figure(figure)


def read_image(uploaded_file, max_side):
    """Turns the uploaded file into a BGR image like cv2.imread does."""
    data = np.frombuffer(uploaded_file.getvalue(), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)

    if img is None:
        return None

    height, width, _ = img.shape
    longest = max(height, width)

    # The filters are pure Python loops, so big photos are shrunk to stay fast
    if max_side and longest > max_side:
        scale = max_side / longest
        img = cv2.resize(img, (int(width * scale), int(height * scale)))

    return img


def main():
    st.set_page_config(page_title="Image Processing Tasks", layout="wide")
    st.title("Image Processing Tasks")

    with st.sidebar:
        st.header("1. Choose a photo")
        uploaded_file = st.file_uploader("Photo", type=["jpg", "jpeg", "png", "bmp"])
        shrink = st.checkbox("Shrink large photos (faster)", value=True)
        max_side = st.slider("Longest side (pixels)", 100, 1000, 400, step=50) if shrink else None

        st.header("2. Choose an operation")
        category = st.selectbox("Category", list(OPERATIONS.keys()))
        operation = st.selectbox("Operation", OPERATIONS[category])

        st.header("3. Enter its data")
        params = get_parameters(operation)

        if not params:
            st.caption("This operation needs no extra data.")

        apply_clicked = st.button("Apply", type="primary")

    if uploaded_file is None:
        st.info("Choose a photo from the sidebar to start.")
        return

    # Reload the photo only when a new file (or a new size) is chosen
    file_key = (uploaded_file.name, uploaded_file.size, max_side)

    if st.session_state.get("file_key") != file_key:
        img = read_image(uploaded_file, max_side)

        if img is None:
            st.error("This file could not be read as an image.")
            return

        st.session_state.file_key = file_key
        st.session_state.original = img
        st.session_state.current = img
        st.session_state.result = None
        st.session_state.history = []

    if apply_clicked:
        try:
            with st.spinner("Applying " + operation + "..."):
                st.session_state.result = run_operation(st.session_state.current, operation, params)
                st.session_state.result_label = operation
        except Exception as error:
            st.error(str(error))

    original = st.session_state.original
    current = st.session_state.current
    result = st.session_state.result

    left, right = st.columns(2)

    with left:
        st.subheader("Input")
        show_image(current)

        if st.session_state.history:
            st.caption("Applied so far: " + " → ".join(st.session_state.history))

    with right:
        st.subheader("Result")

        if result is None:
            st.caption("Click Apply to see the result here.")
        else:
            show_image(result)
            st.caption("After " + st.session_state.result_label)

    if operation == "Channel Elimination":
        st.subheader("Channel analysis (each channel as grayscale)")
        show_channel_analysis(current)

        if result is not None and st.session_state.result_label == "Channel Elimination":
            st.caption("Channels after eliminating " + params["channel"])
            show_channel_analysis(result)

    if category == "Histogram":
        st.subheader("Histogram analysis (frequency diagram)")

        hist_input, hist_result = st.columns(2)

        with hist_input:
            stats, recommendation, reason = show_histogram_analysis(current, "Input histogram")

        with hist_result:
            if result is not None and st.session_state.result_label in OPERATIONS["Histogram"]:
                show_histogram_analysis(result, "Histogram after " + st.session_state.result_label)
            else:
                st.caption("Apply Stretching or Equalization to compare the histograms.")

        st.metric("Contrast difference (range of 98% of pixels)", str(stats["range"]) + " / 255")
        st.success("Recommended: **" + recommendation + "**")
        st.write(reason)

        if operation != recommendation:
            st.warning("You chose " + operation + ", but the analysis suggests " + recommendation + ".")

    if result is not None:
        st.subheader("SNR (compared with the original photo)")

        snr_input, snr_result = st.columns(2)
        snr_input.metric("Input", format_snr(calculate_snr(original, current)))
        snr_result.metric("Result", format_snr(calculate_snr(original, result)))

        use_col, reset_col, download_col = st.columns(3)

        if use_col.button("Use result as new input"):
            st.session_state.history.append(st.session_state.result_label)
            st.session_state.current = result
            st.session_state.result = None
            st.rerun()

        if reset_col.button("Reset to original"):
            st.session_state.current = original
            st.session_state.result = None
            st.session_state.history = []
            st.rerun()

        download_col.download_button(
            "Download result",
            data=cv2.imencode(".png", result)[1].tobytes(),
            file_name="result.png",
            mime="image/png",
        )


def format_snr(value):
    if value == float("inf"):
        return "∞ (identical)"

    return str(round(value, 2)) + " dB"


main()
