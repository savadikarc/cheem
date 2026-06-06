import os
from collections import OrderedDict
from torchvision import transforms

from .incremental_dataset import IncrementalDataset
from .task_datasets import VGGFlowers, Aircraft, DTD, MNIST, Food101, OxfordPets, SUN397, Caltech101, EuroSAT, StanfordCars, CIFAR100

DATASET_CLASSES = {
    "imagenet": None,
    "vgg-flowers": VGGFlowers,
    "aircraft": Aircraft,
    "caltech-101": Caltech101,
    "dtd": DTD,
    "eurosat": EuroSAT,
    "food-101": Food101,
    "oxford-pets": OxfordPets,
    "sun397": SUN397,
    "stanfordcars": StanfordCars,
    "mnist": MNIST,
    "cifar100": CIFAR100,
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

class MTIL(IncrementalDataset):

    def __init__(
            self, 
            root, 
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
                os.path.join(root, task_root), 
                split=split, 
                cache_dir=cache_path, 
                val_ratio=val_ratio, 
                transform=transform
            )
        super().__init__(datasets, offset_classes=offset_classes)
