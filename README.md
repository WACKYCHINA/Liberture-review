# Liberture-review

This repository demonstrates pattern recognition techniques. The included `hog_demo.py` script computes Histogram of Oriented Gradients (HOG) features for an image and saves a visualization of the gradient structure alongside the flattened feature vector.

## Setup

Install dependencies with:

```bash
pip install -r requirements.txt
```

## Running the HOG demo

To compute HOG features for your own image:

```bash
python hog_demo.py --image path/to/image.jpg --output-dir outputs
```

If you omit `--image`, the script uses the built-in astronaut sample image from `scikit-image` and saves both the HOG feature map (PNG) and the feature vector (NumPy `.npy`) into the `outputs/` directory.

Key parameters you can tweak:
- `--width`: Rescale the image to a specific width while keeping aspect ratio (set to `0` to keep original size).
- `--pixels-per-cell`: Cell size in pixels, e.g., `8 8`.
- `--cells-per-block`: How many cells per block, e.g., `2 2`.
- `--orientations`: Number of gradient orientation bins.
