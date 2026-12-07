# Image Processing Operations

A Streamlit web app for applying common image processing operations to an image and viewing the result next to the original.

## Features

- **Arithmetic operations** – add, subtract, multiply or divide an image by a value
- **Point operations** – brightness / contrast style pixel-wise transforms
- **Histogram stretching** – expand the intensity range to improve contrast
- **Histogram equalization** – spread intensities evenly across the histogram
- **Noise** – add noise to an image to test filters
- **Median filter** – removes salt-and-pepper noise
- **Mean filter** – smooths the image by averaging neighbouring pixels
- **Laplacian sharpening** – highlights edges and fine detail
- **Custom kernels** – apply your own convolution kernel
- **Sobel edge detection** – detects edges using horizontal and vertical gradients
- **SNR calculation** – measures signal-to-noise ratio between images

## Installation

1. Clone the repository:
   ```
   git clone https://github.com/Ahmedkhaled391/Image-processing-operations.git
   cd Image-processing-operations
   ```
2. (Recommended) Create and activate a virtual environment:
   ```
   python -m venv venv
   venv\Scripts\activate        # Windows
   source venv/bin/activate     # macOS / Linux
   ```
3. Install the dependencies:
   ```
   pip install -r requirements.txt
   ```

## Running the app

```
streamlit run app.py
```

The app opens in your browser at `http://localhost:8501`.

## Usage

1. Upload an image (`jpg`, `jpeg`, `png` or `bmp`).
2. Choose an operation from the sidebar and adjust its settings.
3. View the result and download it as `result.png`.

## Project structure

- `app.py` – Streamlit user interface
- `image_processing.py` – the image processing functions
- `Assets/` – project assets
