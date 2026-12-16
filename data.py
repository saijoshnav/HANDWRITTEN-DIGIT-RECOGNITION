"""MNIST loading and the preprocessing shared by training and prediction."""
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

# Mean and standard deviation of MNIST pixel values.
MNIST_MEAN, MNIST_STD = 0.1307, 0.3081

normalize = transforms.Normalize((MNIST_MEAN,), (MNIST_STD,))

train_transform = transforms.Compose([
    transforms.RandomAffine(degrees=10, translate=(0.1, 0.1), scale=(0.9, 1.1)),
    transforms.ToTensor(),
    normalize,
])

test_transform = transforms.Compose([transforms.ToTensor(), normalize])


def get_loaders(data_dir: str = "data", batch_size: int = 128, num_workers: int = 2):
    """Download MNIST (first run only) and return train and test DataLoaders."""
    train_set = datasets.MNIST(data_dir, train=True, download=True, transform=train_transform)
    test_set = datasets.MNIST(data_dir, train=False, download=True, transform=test_transform)
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    test_loader = DataLoader(test_set, batch_size=1000, shuffle=False, num_workers=num_workers)
    return train_loader, test_loader
