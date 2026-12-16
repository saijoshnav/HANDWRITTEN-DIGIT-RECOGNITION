"""Predict the digit in one or more image files.

Works with photos or scans of a digit on paper as well as MNIST-style images:
the image is converted to grayscale, inverted if it has a light background,
cropped to the digit, and centred in a 28x28 frame the way MNIST digits are.

Usage:
    python predict.py my_digit.png another.jpg
"""
import argparse

import numpy as np
import torch
from PIL import Image, ImageOps

from data import MNIST_MEAN, MNIST_STD
from model import DigitCNN


def preprocess(image: Image.Image) -> torch.Tensor:
    """Turn an arbitrary digit image into a normalized 1x1x28x28 tensor."""
    gray = ImageOps.grayscale(image)
    arr = np.asarray(gray, dtype=np.float32)

    # MNIST digits are white on black. Invert images with a light background.
    if arr.mean() > 127:
        arr = 255.0 - arr

    # Drop faint background noise, then crop to the digit's bounding box.
    arr[arr < 50] = 0
    ys, xs = np.nonzero(arr)
    if len(xs) > 0:
        arr = arr[ys.min(): ys.max() + 1, xs.min(): xs.max() + 1]

    # Fit the digit in a 20x20 box (keeping its shape) and centre it on 28x28.
    digit = Image.fromarray(arr.astype(np.uint8))
    digit.thumbnail((20, 20), Image.Resampling.LANCZOS)
    canvas = Image.new("L", (28, 28), 0)
    canvas.paste(digit, ((28 - digit.width) // 2, (28 - digit.height) // 2))

    tensor = torch.from_numpy(np.asarray(canvas, dtype=np.float32) / 255.0)
    tensor = (tensor - MNIST_MEAN) / MNIST_STD
    return tensor.unsqueeze(0).unsqueeze(0)


def load_model(weights: str) -> DigitCNN:
    model = DigitCNN()
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    model.eval()
    return model


@torch.no_grad()
def predict(model: DigitCNN, image: Image.Image) -> tuple[int, float]:
    """Return (digit, confidence) for one image."""
    probs = torch.softmax(model(preprocess(image)), dim=1)[0]
    confidence, digit = probs.max(dim=0)
    return int(digit), float(confidence)


def main():
    parser = argparse.ArgumentParser(description="Recognize handwritten digits in images.")
    parser.add_argument("images", nargs="+", help="image files to classify")
    parser.add_argument("--weights", default="mnist_cnn.pt", help="model file from train.py")
    args = parser.parse_args()

    model = load_model(args.weights)
    for path in args.images:
        digit, confidence = predict(model, Image.open(path))
        print(f"{path}: {digit}  ({confidence:.1%} confident)")


if __name__ == "__main__":
    main()
