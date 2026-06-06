from dataclasses import dataclass

@dataclass
class DistConfig:
    distributed: bool = False
    rank: int = 0
    local_rank: int = 0
    world_size: int = 1
    worker_id: int = 0

    def is_primary(self):
        return self.rank == 0 and self.local_rank == 0
