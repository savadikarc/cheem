import os
import json
from scipy.io import loadmat
import numpy as np
from sklearn.model_selection import train_test_split
from PIL import Image

import torch
from torchvision.datasets import MNIST as TorchMNIST
from torchvision.datasets import CIFAR100 as TorchCIFAR100

from .base import ClassificationDataset

__all__ = [
    "VGGFlowers",
    "Aircraft",
    "DTD",
    "MNIST",
    "CIFAR100",
    "Food101",
    "OxfordPets",
    "SUN397",
    "Caltech101",
    "EuroSAT",
    "StanfordCars",
]


class VGGFlowers(ClassificationDataset):

    def __init__(self, root, split, transform=None, target_transform=None, val_ratio=None, cache_dir=None) -> None:
        super().__init__(root, split, transform, target_transform, cache_dir)
        self.image_path = os.path.join("jpg")

        if self.loaded_from_cache:
            return

        label_file = os.path.join(root, "imagelabels.mat")
        metadata_file = os.path.join(root, "setid.mat")
        self.data, self.targets = self.load_data(label_file, metadata_file, cache_dir is not None)

    def load_data(self, label_file, metadata_file, cache=False):
        images = []
        targets = []
        data = loadmat(label_file)
        metadata = loadmat(metadata_file)
        split_id = {"train": "trnid", "val": "valid", "test": "tstid"}[self.split]
        for image_id in metadata[split_id][0]:
            image_path = os.path.join(self.image_path, f"image_{image_id:05d}.jpg")
            images.append(image_path)
            label = int(data["labels"][0][image_id - 1] - 1)
            targets.append(label)

        if cache:
            self.save_cache(self.cache_path, images, targets)

        return images, targets


class Aircraft(ClassificationDataset):

    def __init__(self, root, split, transform=None, target_transform=None, val_ratio=None, cache_dir=None) -> None:
        super().__init__(root, split, transform, target_transform, cache_dir)
        self.image_path = os.path.join("data", "images")

        if self.loaded_from_cache:
            return

        label_file = os.path.join(root, "data", f"images_variant_{split}.txt")
        self.data, self.targets = self.load_data(label_file, cache_dir is not None)

    def load_data(self, label_file, cache=False):
        images = []
        labels = []
        with open(label_file, "r") as f:
            for line in f:
                # Split only once
                image, label = line.split(" ", 1)
                images.append(os.path.join(self.image_path, f"{image}.jpg"))
                labels.append(label)

        unique_labels = sorted(list(set(labels)))
        label_map = {label: i for i, label in enumerate(unique_labels)}
        targets = [label_map[label] for label in labels]

        if cache:
            self.save_cache(self.cache_path, images, targets)

        return images, targets


class DTD(ClassificationDataset):

    def __init__(self, root, split, transform=None, target_transform=None, val_ratio=None, cache_dir=None) -> None:
        super().__init__(root, split, transform, target_transform, cache_dir)
        self.image_path = os.path.join("images")

        if self.loaded_from_cache:
            return

        label_file = os.path.join(root, "imdb", "imdb.mat")
        self.data, self.targets = self.load_data(label_file, cache_dir is not None)

    def load_data(self, label_file, cache=False):
        images = []
        targets = []
        data = loadmat(label_file)["images"][0][0]
        split_id = {"train": 1, "val": 2, "test": 3}[self.split]
        _, image_list, spiit_list, label_list = data
        for image_id, split, label_id in zip(image_list[0], spiit_list[0], label_list[0]):
            image_id, split, label_id = image_id[0], int(split), int(label_id)
            if split == split_id:
                image_path = os.path.join(self.image_path, image_id)
                images.append(image_path)
                targets.append(label_id - 1)

        if cache:
            self.save_cache(self.cache_path, images, targets)

        return images, targets


class MNIST(TorchMNIST):

    def __init__(self, root, split, transform=None, target_transform=None, download=True, val_ratio=0.1, cache_dir=None) -> None:
        assert split in ["train", "val", "test"]
        train = split in ["train", "val"]
        self.split = split
        super().__init__(root, train, transform, target_transform, download)
        self.num_classes = 10

        if split == "test":
            self.generate_class_names()
            return

        # Split the dataset into train and val
        train_cache_path = os.path.join(cache_dir, "train.pt") if cache_dir else None
        val_cache_path = os.path.join(cache_dir, "val.pt") if cache_dir else None
        cache_path = train_cache_path if split == "train" else val_cache_path
        if cache_path and os.path.exists(cache_path):
            self.data, self.targets = torch.load(cache_path)
        else:
            # Create stratified splits and save to cache
            train_indices, val_indices = train_test_split(list(range(len(self.data))), test_size=val_ratio, stratify=self.targets, random_state=42)
            train_data, train_targets = self.data[train_indices], self.targets[train_indices]
            val_data, val_targets = self.data[val_indices], self.targets[val_indices]
            if train_cache_path:
                torch.save((train_data, train_targets), train_cache_path)
            if val_cache_path:
                torch.save((val_data, val_targets), val_cache_path)
            self.data, self.targets = (train_data, train_targets) if split == "train" else (val_data, val_targets)
        self.generate_class_names()
        
    def load_from_cache(self, cache_path):
        assert cache_path is not None, "Cache path is not provided"
        assert os.path.exists(cache_path), f"Cache file not found: {cache_path}"
        return torch.load(cache_path)

    def generate_class_names(self):
        self.class_names = [str(int(t)) for t in self.targets]

    def __getitem__(self, index: int):
        """
        Args:
            index (int): Index

        Returns:
            tuple: (image, target) where target is index of the target class.
        """
        img, target = self.data[index], int(self.targets[index])

        # doing this so that it is consistent with all other datasets
        # to return a PIL Image
        img = Image.fromarray(img.numpy(), mode="L").convert("RGB")

        if self.transform is not None:
            img = self.transform(img)

        if self.target_transform is not None:
            target = self.target_transform(target)

        return img, target
    
class CIFAR100(TorchCIFAR100):

    def __init__(self, root, split, transform=None, target_transform=None, download=True, val_ratio=0.1, cache_dir=None) -> None:
        assert split in ["train", "val", "test"]
        train = split in ["train", "val"]
        self.split = split
        super().__init__(root, train, transform, target_transform, download)
        self.num_classes = 100

        if split == "test":
            self.generate_class_names()
            return

        # Split the dataset into train and val
        train_cache_path = os.path.join(cache_dir, "train.pt") if cache_dir else None
        val_cache_path = os.path.join(cache_dir, "val.pt") if cache_dir else None
        cache_path = train_cache_path if split == "train" else val_cache_path
        if cache_path and os.path.exists(cache_path):
            self.data, self.targets = self.load_from_cache(cache_path)
        else:
            # Create stratified splits and save to cache
            train_indices, val_indices = train_test_split(list(range(len(self.data))), test_size=val_ratio, stratify=self.targets, random_state=42)
            train_data, train_targets = self.data[train_indices], [self.targets[idx] for idx in train_indices]
            val_data, val_targets = self.data[val_indices], [self.targets[idx] for idx in val_indices]
            if train_cache_path:
                torch.save((train_data, train_targets), train_cache_path)
            if val_cache_path:
                torch.save((val_data, val_targets), val_cache_path)
            self.data, self.targets = (train_data, train_targets) if split == "train" else (val_data, val_targets)
        self.generate_class_names()
        
    def load_from_cache(self, cache_path):
        assert cache_path is not None, "Cache path is not provided"
        assert os.path.exists(cache_path), f"Cache file not found: {cache_path}"
        return torch.load(cache_path)

    def generate_class_names(self):
        idx_to_class = {v:k for k, v in self.class_to_idx.items()}
        self.class_names = [idx_to_class[t] for t in self.targets]


class Food101(ClassificationDataset):

    def __init__(self, root, split, transform=None, target_transform=None, val_ratio=0.1, cache_dir=None):
        super().__init__(root, split, transform, target_transform, cache_dir)
        self.image_path = os.path.join("images")

        if self.loaded_from_cache:
            return

        filename = "train" if split in ["train", "val"] else "test"
        metadata_file = os.path.join(root, "meta", f"{filename}.txt")
        self.data, self.targets = self.load_data(metadata_file, val_ratio, cache_dir is not None)

    def load_data(self, metadata_file, val_ratio, cache):
        images = []
        targets = []
        with open(metadata_file, "r") as f:
            for line in f:
                label, image = line.split("/", 1)
                image = image.strip()
                images.append(os.path.join(self.image_path, label, f"{image}.jpg"))
                targets.append(label)

        unique_labels = sorted(list(set(targets)))
        label_map = {label: i for i, label in enumerate(unique_labels)}
        targets = [label_map[label] for label in targets]

        if self.split in ["train", "val"]:
            images, targets = self.split_dataset(images, targets, val_ratio, cache)
        elif cache:
            self.save_cache(self.cache_path, images, targets)

        return images, targets


class OxfordPets(ClassificationDataset):

    def __init__(self, root, split, transform=None, target_transform=None, val_ratio=0.1, cache_dir=None):
        super().__init__(root, split, transform, target_transform, cache_dir)
        self.image_path = os.path.join("images")

        if self.loaded_from_cache:
            return

        filename = "trainval" if split in ["train", "val"] else "test"
        metadata_file = os.path.join(root, "annotations", f"{filename}.txt")
        self.data, self.targets = self.load_data(metadata_file, val_ratio, cache_dir is not None)

    def load_data(self, metadata_file, val_ratio, cache):
        images = []
        targets = []
        with open(metadata_file, "r") as f:
            for line in f:
                image, label, _ = line.split(" ", 2)
                images.append(os.path.join(self.image_path, f"{image.strip()}.jpg"))
                targets.append(label)

        unique_labels = sorted(list(set(targets)))
        label_map = {label: i for i, label in enumerate(unique_labels)}
        targets = [label_map[label] for label in targets]

        if self.split in ["train", "val"]:
            images, targets = self.split_dataset(images, targets, val_ratio, cache)
        elif cache:
            self.save_cache(self.cache_path, images, targets)

        return images, targets


class SUN397(ClassificationDataset):

    def __init__(self, root, split, transform=None, target_transform=None, val_ratio=0.1, cache_dir=None) -> None:
        super().__init__(root, split, transform, target_transform, cache_dir)
        self.image_path = os.path.join("SUN397")

        if self.loaded_from_cache:
            return
        
        metadata_dir = os.path.join(root, "metadata")
        self.data, self.targets = self.load_data(metadata_dir, val_ratio, cache_dir is not None)

    def load_data(self, metadata_dir, val_ratio, cache):
        images = []
        targets = []
        filename = "Testing_01.txt" if self.split == "test" else "Training_01.txt"
        with open(os.path.join(metadata_dir, filename), "r") as f:
            for line in f:
                _, subdir, label_image = line.split("/", 2)
                label, image = label_image.rsplit("/", 1)
                images.append(os.path.join(self.image_path, subdir, label, image.strip()))
                targets.append(label)

        unique_labels = sorted(list(set(targets)))
        label_map = {label: i for i, label in enumerate(unique_labels)}
        targets = [label_map[label] for label in targets]

        if self.split in ["train", "val"]:
            images, targets = self.split_dataset(images, targets, val_ratio, cache)
        elif cache:
            self.save_cache(self.cache_path, images, targets)

        return images, targets


class Caltech101(ClassificationDataset):

    def __init__(self, root, split, transform=None, target_transform=None, val_ratio=0.1, cache_dir=None) -> None:
        super().__init__(root, split, transform, target_transform, cache_dir)
        self.image_path = os.path.join("101_ObjectCategories")

        if self.loaded_from_cache:
            return

        self.data, self.targets = self.load_data(root, val_ratio, cache_dir is not None)

    def load_data(self, root, val_ratio, cache=False):
        images = []
        targets = []
        classes = [c for c in os.listdir(os.path.join(root, self.image_path)) if c != "BACKGROUND_Google"]
        for label, subdir in enumerate(sorted(classes)):
            subdir_path = os.path.join(root, self.image_path, subdir)
            for image in os.listdir(subdir_path):
                images.append(os.path.join(self.image_path, subdir, image))
                targets.append(label)

        trainval_images, test_images, trainval_targets, test_targets = train_test_split(images, targets, test_size=0.3, stratify=targets, random_state=42)
        train_images, val_images, train_targets, val_targets = train_test_split(trainval_images, trainval_targets, test_size=val_ratio, stratify=trainval_targets, random_state=42)
        if cache:
            self.save_cache(self.train_cache_path, train_images, train_targets)
            self.save_cache(self.val_cache_path, val_images, val_targets)
            self.save_cache(self.test_cache_path, test_images, test_targets)

        if self.split == "train":
            images, targets = train_images, train_targets
        elif self.split == "val":
            images, targets = val_images, val_targets
        else:
            images, targets = test_images, test_targets

        return images, targets


class EuroSAT(ClassificationDataset):

    def __init__(self, root, split, transform=None, target_transform=None, val_ratio=0.1, cache_dir=None):
        super().__init__(root, split, transform, target_transform, cache_dir)
        self.image_path = os.path.join("EuroSAT_RGB")

        if self.loaded_from_cache:
            return
        
        self.data, self.targets = self.load_data(root, val_ratio, cache_dir is not None)

    def load_data(self, root, val_ratio, cache=False):
        images = []
        targets = []
        classes = [c for c in os.listdir(os.path.join(root, self.image_path))]
        for label, subdir in enumerate(sorted(classes)):
            subdir_path = os.path.join(root, self.image_path, subdir)
            for image in os.listdir(subdir_path):
                images.append(os.path.join(self.image_path, subdir, image))
                targets.append(label)

        trainval_images, test_images, trainval_targets, test_targets = train_test_split(images, targets, test_size=0.3, stratify=targets, random_state=42)
        train_images, val_images, train_targets, val_targets = train_test_split(trainval_images, trainval_targets, test_size=val_ratio, stratify=trainval_targets, random_state=42)
        if cache:
            self.save_cache(self.train_cache_path, train_images, train_targets)
            self.save_cache(self.val_cache_path, val_images, val_targets)
            self.save_cache(self.test_cache_path, test_images, test_targets)

        if self.split == "train":
            images, targets = train_images, train_targets
        elif self.split == "val":
            images, targets = val_images, val_targets
        else:
            images, targets = test_images, test_targets

        return images, targets


class StanfordCars(ClassificationDataset):

    def __init__(self, root, split, transform=None, target_transform=None, val_ratio=0.1, cache_dir=None):
        super().__init__(root, split, transform, target_transform, cache_dir)
        image_dir = "cars_train" if split in ["train", "val"] else "cars_test"
        self.image_path = os.path.join(image_dir, image_dir)

        if self.loaded_from_cache:
            return

        filename = "cars_train_annos.mat" if split in ["train", "val"] else "cars_test_annos_withlabels.mat"
        metadata_file = os.path.join(root, "devkit", filename)
        self.data, self.targets = self.load_data(metadata_file, val_ratio, cache_dir is not None)

    def load_data(self, metadata_file, val_ratio, cache=False):
        images = []
        targets = []
        data = loadmat(metadata_file)
        annotations = data["annotations"][0]
        for annotation in annotations:
            image_name = str(np.squeeze(annotation[5]))
            label = int(np.squeeze(annotation[4]) - 1)
            images.append(os.path.join(self.image_path, image_name))
            targets.append(label)

        if self.split in ["train", "val"]:
            images, targets = self.split_dataset(images, targets, val_ratio, cache)
        elif cache:
            self.save_cache(self.cache_path, images, targets)

        return images, targets
