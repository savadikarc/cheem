import os
import json

from PIL import Image
from sklearn.model_selection import train_test_split
from torchvision.datasets import VisionDataset


class ClassificationDataset(VisionDataset):

    def __init__(self, root, split, transform=None, target_transform=None, cache_dir=None, cache_ext="json") -> None:
        super().__init__(root, transform=transform, target_transform=target_transform)
        self.data, self.targets = [], []
        self.cache_dir = cache_dir
        self.cache_ext = cache_ext
        assert split in ["train", "val", "trainval", "test"]
        self.split = split
        self.loaded_from_cache = False
        if cache_dir and self.cache_exists:
            self.data, self.targets, self.class_names = self.load_from_cache()
            self.loaded_from_cache = True
        elif cache_dir:
            os.makedirs(cache_dir, exist_ok=True)
        self._num_classes = None
        
    def load_data(self, label_file):
        raise NotImplementedError("load_data method is not implemented")

    def load_cache(self, cache_path):
        with open(cache_path, "r") as f:
            cache = json.load(f)
        return cache
    
    def load_from_cache(self):
        assert self.cache_dir is not None, "cache_dir is not provided"
        print(f"Loading data from cache: {self.cache_path}")
        cache = self.load_cache(self.cache_path)
        data, targets = cache["data"], cache["targets"]
        class_names = cache.get("class_names", None)
        return data, targets, class_names
    
    def save_cache(self, cache_path, data, targets):
        cache = {"data": data, "targets": targets}
        with open(cache_path, "w") as f:
            json.dump(cache, f, indent=4)

    @property
    def num_classes(self):
        if self._num_classes is None:
            self._num_classes = len(set(self.targets))
        return self._num_classes

    @property
    def cache_path(self):
        assert self.cache_dir is not None, "cache_dir is not provided"
        return os.path.join(self.cache_dir, f"{self.split}.{self.cache_ext}")
    
    @property
    def train_cache_path(self):
        assert self.cache_dir is not None, "cache_dir is not provided"
        return os.path.join(self.cache_dir, f"train.{self.cache_ext}")
    
    @property
    def val_cache_path(self):
        assert self.cache_dir is not None, "cache_dir is not provided"
        return os.path.join(self.cache_dir, f"val.{self.cache_ext}")
    
    @property
    def test_cache_path(self):
        assert self.cache_dir is not None, "cache_dir is not provided"
        return os.path.join(self.cache_dir, f"test.{self.cache_ext}")

    @property
    def cache_exists(self):
        return os.path.exists(self.cache_path)
    
    def __len__(self):
        return len(self.data)
    
    def split_dataset(self, images, targets, val_ratio, cache=False):
        # Split the dataset into train and val
        assert not self.cache_exists, "Cache file already exists"
        train_data, val_data, train_targets, val_targets = train_test_split(images, targets, test_size=val_ratio, stratify=targets, random_state=42)
        if cache:
            self.save_cache(self.train_cache_path, train_data, train_targets)
            self.save_cache(self.val_cache_path, val_data, val_targets)
        data, targets = (train_data, train_targets) if self.split == "train" else (val_data, val_targets)
        return data, targets
    
    def __getitem__(self, idx):
        image_path = os.path.join(self.root, self.data[idx])
        target = self.targets[idx]
        image = Image.open(image_path).convert("RGB")

        if self.transform:
            image = self.transform(image)

        if self.target_transform:
            target = self.target_transform(target)

        return image, target

    @property
    def zero_shot_templates(self):
        raise NotImplementedError("zero_shot_template method is not implemented")
