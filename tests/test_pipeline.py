"""Fast checks that run without downloading MNIST."""
import os
import sys

import numpy as np
import torch
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from model import DigitCNN  # noqa: E402
from predict import predict, preprocess  # noqa: E402


def test_model_output_shape():
    model = DigitCNN()
    out = model(torch.randn(4, 1, 28, 28))
    assert out.shape == (4, 10)


def test_model_can_learn():
    """The model should be able to memorize a tiny random batch."""
    torch.manual_seed(0)
    model = DigitCNN()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    images, labels = torch.randn(32, 1, 28, 28), torch.randint(0, 10, (32,))
    loss_fn = torch.nn.CrossEntropyLoss()
    first = loss_fn(model(images), labels).item()
    for _ in range(50):
        optimizer.zero_grad()
        loss = loss_fn(model(images), labels)
        loss.backward()
        optimizer.step()
    assert loss.item() < first * 0.5


def _drawn_digit(dark_on_light: bool, size=(200, 300)) -> Image.Image:
    bg, fg = (255, 0) if dark_on_light else (0, 255)
    img = Image.new("L", size, bg)
    ImageDraw.Draw(img).line([(100, 40), (100, 260)], fill=fg, width=25)  # a "1"
    return img


def test_preprocess_shape_and_centering():
    tensor = preprocess(_drawn_digit(dark_on_light=True))
    assert tensor.shape == (1, 1, 28, 28)
    pixels = tensor[0, 0].numpy()
    background = pixels.min()
    ys, xs = np.nonzero(pixels > background + 1e-3)
    # Digit should sit inside the central 20x20 box, as in MNIST.
    assert ys.min() >= 4 and ys.max() <= 23
    assert xs.min() >= 4 and xs.max() <= 23


def test_preprocess_inverts_light_backgrounds():
    a = preprocess(_drawn_digit(dark_on_light=True))
    b = preprocess(_drawn_digit(dark_on_light=False))
    assert torch.allclose(a, b, atol=1e-5)


def test_predict_returns_digit_and_confidence():
    digit, confidence = predict(DigitCNN().eval(), _drawn_digit(dark_on_light=True))
    assert 0 <= digit <= 9
    assert 0.0 <= confidence <= 1.0
