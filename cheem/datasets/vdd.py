import os
import json
from collections import OrderedDict
from pathlib import Path
from sklearn.model_selection import train_test_split
from typing import Any, Callable, Optional, Tuple, Union
import numpy as np
from PIL import Image

import torch
from torchvision import transforms
from torchvision.datasets import SVHN as TorchSVHN
from torchvision.datasets import GTSRB as TorchGTSRB

from .base import ClassificationDataset
from .incremental_dataset import IncrementalDataset
from .task_datasets import CIFAR100, DTD, Aircraft, VGGFlowers


class _VDDBase(ClassificationDataset):
    annotation_file = None

    def __init__(self, root, split, transform=None, target_transform=None, val_ratio=None, cache_dir=None) -> None:
        super().__init__(root, split, transform, target_transform, cache_dir)
        self.image_path = "."

        if self.loaded_from_cache:
            return
        
        self.data, self.targets = self.load_data(root, val_ratio, cache_dir is not None)

    def load_data(self, root, val_ratio, cache):
        loading_split = {"train": "train", "val": "train", "test": "val"}[self.split]
        annotations_file = os.path.join(root, "annotations", f"{self.annotation_file}_{loading_split}.json")
        with open(annotations_file, "r") as f:
            content = json.load(f)

        info = content["info"]
        data = content["images"]
        annotations = content["annotations"]
        categories = content["categories"]

        assert len(data) == len(annotations)
        image_to_labels = {
            annotation["image_id"]: annotation["category_id"] for annotation in annotations
        }
        category_to_name = {
            category["id"]: category["name"] for category in categories
        }

        images = []
        targets = []
        for image in data:
            image_id = image["id"]
            filename = image["file_name"]
            label = category_to_name[image_to_labels[image_id]]
            images.append(os.path.join(self.image_path, filename))
            targets.append(label)

        unique_labels = sorted(list(set(targets)))
        label_map = {label: i for i, label in enumerate(unique_labels)}
        targets = [label_map[label] for label in targets]
        if self.split in ["train", "val"]:
            images, targets = self.split_dataset(images, targets, val_ratio, cache)
        elif cache:
            self.save_cache(self.cache_path, images, targets)

        return images, targets


class SVHN(TorchSVHN):

    def __init__(self, root, split, transform=None, target_transform=None, download=True, val_ratio=0.1, cache_dir=None) -> None:
        assert split in ["train", "val", "test"]
        torch_split = {"train": "train", "val": "train", "test": "test"}[split]
        super().__init__(root, torch_split, transform, target_transform, download)
        self.num_classes = 10

        if split == "test":
            self.targets = self.labels
            return

        self.targets = self.labels

        # Split the dataset into train and val
        train_cache_path = os.path.join(cache_dir, "train.pt") if cache_dir else None
        val_cache_path = os.path.join(cache_dir, "val.pt") if cache_dir else None
        cache_path = train_cache_path if split == "train" else val_cache_path
        if cache_path and os.path.exists(cache_path):
            print(f"Loading from cache: {cache_path}")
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
        
    def load_from_cache(self, cache_path):
        assert cache_path is not None, "Cache path is not provided"
        assert os.path.exists(cache_path), f"Cache file not found: {cache_path}"
        return torch.load(cache_path)

    def __len__(self) -> int:
        return len(self.data)
    
    def __getitem__(self, index: int) -> Tuple[Any, Any]:
        """
        Args:
            index (int): Index

        Returns:
            tuple: (image, target) where target is index of the target class.
        """
        img, target = self.data[index], int(self.targets[index])

        # doing this so that it is consistent with all other datasets
        # to return a PIL Image
        img = Image.fromarray(np.transpose(img, (1, 2, 0)))

        if self.transform is not None:
            img = self.transform(img)

        if self.target_transform is not None:
            target = self.target_transform(target)

        return img, target


class GTSRB(TorchGTSRB):

    def __init__(
            self, 
            root, 
            split="train", 
            transform=None, 
            target_transform=None, 
            download=True,
            val_ratio=0.1, 
            cache_dir=None
        ) -> None:
        assert split in ["train", "val", "test"]
        torch_split = {"train": "train", "val": "train", "test": "test"}[split]
        super().__init__(root, torch_split, transform, target_transform, download)
        self.num_classes = 43
        
        self.data = []
        self.targets = []
        for i, (img, target) in enumerate(self._samples):
            self.data.append(img)
            self.targets.append(target)

        if split == "test":
            return

        train_cache_path = os.path.join(cache_dir, "train.json") if cache_dir else None
        val_cache_path = os.path.join(cache_dir, "val.json") if cache_dir else None
        cache_path = train_cache_path if split == "train" else val_cache_path
        if cache_path and os.path.exists(cache_path):
            self.data, self.targets = self.load_from_cache(cache_path)
        else:
            # Create stratified splits and save to cache
            train_indices, val_indices = train_test_split(list(range(len(self.data))), test_size=val_ratio, stratify=self.targets, random_state=42)
            train_data, train_targets = [self.data[idx] for idx in train_indices], [self.targets[idx] for idx in train_indices]
            val_data, val_targets = [self.data[idx] for idx in val_indices], [self.targets[idx] for idx in val_indices]
            if train_cache_path:
                with open(train_cache_path, "w") as f:
                    json.dump({"data": train_data, "targets": train_targets}, f)
            if val_cache_path:
                with open(val_cache_path, "w") as f:
                    json.dump({"data": val_data, "targets": val_targets}, f)
            self.data, self.targets = (train_data, train_targets) if split == "train" else (val_data, val_targets)

    def load_from_cache(self, cache_path):
        assert cache_path is not None, "Cache path is not provided"
        assert os.path.exists(cache_path), f"Cache file not found: {cache_path}"
        with open(cache_path, "r") as f:
            content = json.load(f)
        return content["data"], content["targets"]
    
    def __len__(self) -> int:
        return len(self.data)
    
    def __getitem__(self, index: int) -> Tuple[Any, Any]:

        path, target = self.data[index], self.targets[index]
        sample = Image.open(path).convert("RGB")

        if self.transform is not None:
            sample = self.transform(sample)

        if self.target_transform is not None:
            target = self.target_transform(target)

        return sample, target


class UCF101(_VDDBase):
    annotation_file = "ucf101"


class Omniglot(_VDDBase):
    annotation_file = "omniglot"


class PedCls(_VDDBase):
    annotation_file = "daimlerpedcls"


DATASET_CLASSES = {
    "imagenet": None,
    "cifar100": CIFAR100,
    "svhn": SVHN,
    "ucf101": UCF101,
    "omniglot": Omniglot,
    "gtsrb": GTSRB,
    "daimlerpedcls": PedCls,
    "vgg-flowers": VGGFlowers,
    "aircraft": Aircraft,
    "dtd": DTD,
}


def get_transforms(split, mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5), interpolation="bilinear"):
    interpolation = {
        "bilinear": transforms.InterpolationMode.BILINEAR,
        "bicubic": transforms.InterpolationMode.BICUBIC,
    }.get(interpolation, transforms.InterpolationMode.BILINEAR)
    if split == "train":
        transform = transforms.Compose([
            transforms.Resize((224, 224), interpolation=interpolation),
            transforms.ToTensor(),
            transforms.Normalize(mean, std)
        ])
    else:
        transform = transforms.Compose([
            transforms.Resize((224, 224), interpolation=interpolation),
            transforms.ToTensor(),
            transforms.Normalize(mean, std)
        ])

    return transform


class VDD(IncrementalDataset):

    def __init__(
            self, 
            task_names, 
            task_roots, 
            split="train", 
            cache_dir=None, 
            val_ratio=0.1, 
            mean=(0.5, 0.5, 0.5), 
            std=(0.5, 0.5, 0.5),
            offset_classes=False,
        ):
        
        datasets = OrderedDict()
        for task_name in task_names:
            if task_name == "imagenet":
                continue
            task_root = task_roots[task_name]
            cache_path = os.path.join(cache_dir, task_name)
            transform = get_transforms(split, mean=mean, std=std)
            datasets[task_name] = DATASET_CLASSES[task_name](
                task_root, 
                split=split, 
                cache_dir=cache_path, 
                val_ratio=val_ratio, 
                transform=transform
            )
        super().__init__(datasets, offset_classes=offset_classes)
