"""
Generate Histogram of Oriented Gradients (HOG) features and visualization for an image.

Usage:
    python hog_demo.py --image path/to/image.jpg --output-dir outputs

If no image is provided, the built-in ``skimage.data.astronaut`` sample image is used.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Tuple

import matplotlib.pyplot as plt
import numpy as np
from skimage import color, data, io, transform
from skimage.feature import hog


def load_image(image_path: Path | None, target_width: int | None) -> np.ndarray:
    """Load an image from disk or fall back to the sample astronaut image.

    Args:
        image_path: Optional path to an image file. If ``None``, a sample image is used.
        target_width: Optional pixel width to rescale the image while keeping aspect ratio.

    Returns:
        The loaded image as a NumPy array with shape ``(H, W, 3)``.
    """

    if image_path is None:
        image = data.astronaut()
    else:
        image = io.imread(image_path)

        # Ensure the image has three channels; convert grayscale to RGB.
        if image.ndim == 2:
            image = color.gray2rgb(image)
        elif image.shape[2] == 4:
            # Drop alpha channel if present to simplify processing.
            image = color.rgba2rgb(image)

    if target_width is not None and target_width > 0:
        scale = target_width / image.shape[1]
        image = transform.rescale(
            image,
            scale,
            anti_aliasing=True,
            channel_axis=2,
            mode="reflect",
        )

    return image


def compute_hog(
    image: np.ndarray,
    orientations: int = 9,
    pixels_per_cell: Tuple[int, int] = (8, 8),
    cells_per_block: Tuple[int, int] = (2, 2),
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute HOG features and the corresponding visualization.

    Args:
        image: The input image as a NumPy array with shape ``(H, W, 3)``.
        orientations: Number of orientation bins.
        pixels_per_cell: Pixel size of a cell.
        cells_per_block: Number of cells in a block for normalization.

    Returns:
        A tuple containing the HOG feature vector and the HOG visualization image.
    """

    gray = color.rgb2gray(image)

    features, hog_image = hog(
        gray,
        orientations=orientations,
        pixels_per_cell=pixels_per_cell,
        cells_per_block=cells_per_block,
        visualize=True,
        feature_vector=True,
        block_norm="L2-Hys",
    )
    return features, hog_image


def save_outputs(
    image: np.ndarray,
    hog_image: np.ndarray,
    features: np.ndarray,
    output_dir: Path,
    base_name: str,
) -> Path:
    """Save the visualization and features to disk.

    Args:
        image: Original RGB image.
        hog_image: Visualization returned by :func:`compute_hog`.
        features: Flattened HOG feature vector.
        output_dir: Directory to store outputs.
        base_name: Base file name (without extension) for the outputs.

    Returns:
        Path to the saved visualization file.
    """

    output_dir.mkdir(parents=True, exist_ok=True)

    # Plot original image and HOG visualization side by side for clarity.
    fig, axes = plt.subplots(1, 2, figsize=(12, 6), sharex=True, sharey=True)

    axes[0].imshow(image)
    axes[0].set_title("Original")
    axes[0].axis("off")

    axes[1].imshow(hog_image, cmap="inferno")
    axes[1].set_title("HOG visualization")
    axes[1].axis("off")

    visualization_path = output_dir / f"{base_name}_hog.png"
    fig.tight_layout()
    fig.savefig(visualization_path, bbox_inches="tight", dpi=200)
    plt.close(fig)

    features_path = output_dir / f"{base_name}_features.npy"
    np.save(features_path, features)

    return visualization_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compute and visualize HOG features.")
    parser.add_argument(
        "--image",
        type=Path,
        default=None,
        help="Path to an input image. Defaults to skimage's sample astronaut image.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs"),
        help="Directory where outputs (image and .npy features) will be saved.",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=256,
        help="Optional width to rescale the image while keeping aspect ratio. Set to 0 to keep original size.",
    )
    parser.add_argument(
        "--pixels-per-cell",
        type=int,
        nargs=2,
        metavar=("PX", "PY"),
        default=(8, 8),
        help="Pixel dimensions of a cell, e.g. 8 8",
    )
    parser.add_argument(
        "--cells-per-block",
        type=int,
        nargs=2,
        metavar=("CX", "CY"),
        default=(2, 2),
        help="Cell dimensions per block, e.g. 2 2",
    )
    parser.add_argument(
        "--orientations",
        type=int,
        default=9,
        help="Number of orientation bins.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    image = load_image(args.image, args.width if args.width > 0 else None)

    features, hog_image = compute_hog(
        image,
        orientations=args.orientations,
        pixels_per_cell=tuple(args.pixels_per_cell),
        cells_per_block=tuple(args.cells_per_block),
    )

    base_name = args.image.stem if args.image else "astronaut"
    visualization_path = save_outputs(
        image,
        hog_image,
        features,
        args.output_dir,
        base_name,
    )

    print(f"Saved HOG visualization to {visualization_path}")
    print(f"Feature vector length: {features.size}")


if __name__ == "__main__":
    main()
