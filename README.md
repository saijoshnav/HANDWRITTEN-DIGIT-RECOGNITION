# Handwritten Digit Recognition

A convolutional neural network (CNN) in PyTorch that recognizes handwritten digits (0–9).
It is trained on the [MNIST](https://en.wikipedia.org/wiki/MNIST_database) dataset of 70,000
handwritten digits and can also read digits from your own photos or scans.

## How it works

- **Model** (`model.py`): two convolutional blocks (conv → batch norm → ReLU, ×2, then max-pool
  and dropout), followed by a small fully connected classifier. Small enough to train on a laptop CPU.
- **Training** (`train.py`): Adam optimizer with a one-cycle learning-rate schedule, plus light data
  augmentation (small rotations, shifts and zooms) so the model copes with messier handwriting.
  The best model on the test set is saved to `mnist_cnn.pt`.
- **Prediction** (`predict.py`): converts any image to MNIST style (grayscale, white digit on
  black, cropped and centred in a 28×28 frame), then classifies it.

An architecture like this typically reaches around 99% accuracy on the MNIST test set within a few epochs.

## Setup

Requires Python 3.9 or newer.

```bash
git clone https://github.com/saijoshnav/HANDWRITTEN-DIGIT-RECOGNITION.git
cd HANDWRITTEN-DIGIT-RECOGNITION
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Train

```bash
python train.py --epochs 10
```

MNIST (about 12 MB) downloads into `data/` the first time you run it. Training uses a GPU
(CUDA or Apple Silicon) when one is available, and the CPU otherwise. Expect a few minutes
per epoch on a CPU.

Options: `--epochs`, `--batch-size`, `--lr`, `--data-dir`, `--out`.

## Recognize your own digits

Write a digit on paper, take a photo, then:

```bash
python predict.py my_digit.jpg
# my_digit.jpg: 7  (98.6% confident)
```

For best results, use one digit per image, written with a dark pen on plain light paper,
and crop the photo reasonably close to the digit.

## Tests

```bash
pytest
```

The tests check the model, the image preprocessing and the prediction path without
downloading MNIST, so they run in a few seconds.

## Project structure

```
model.py              CNN definition
data.py               MNIST loading and shared preprocessing constants
train.py              training and evaluation script
predict.py            classify your own images
tests/                quick pipeline tests
requirements.txt      dependencies
```
