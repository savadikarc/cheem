from torch.utils.data import Dataset


class IncrementalDataset(Dataset):

    def __init__(self, task_datasets, offset_classes=False):

        self.task_datasets = []
        self.task_order = []
        self.offset_classes = offset_classes
        self.offsets = []
        offset = 0
        for task_name, task_ds in task_datasets.items():
            if offset_classes:
                self.offsets.append(offset)
                # Add offset to the targets
                # for i in range(len(task_ds)):
                #     task_ds.targets[i] += offset
                offset += task_ds.num_classes
            self.task_datasets.append(task_ds)
            self.task_order.append(task_name)

        self.active_dataset = None
        self.task_idx = -1

    def load_task(self, task_idx):
        self.task_idx = task_idx
        self.active_dataset = self.task_datasets[task_idx]

    def __getitem__(self, index):
        image, target = self.active_dataset[index]
        if self.offset_classes:
            target += self.offsets[self.task_idx]
        return image, target


    def __len__(self):
        return len(self.active_dataset)
    
    @property
    def total_num_classes(self):
        return sum([ds.num_classes for ds in self.task_datasets])
    
    @property
    def num_classes(self):
        return self.active_dataset.num_classes
