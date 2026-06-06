import torch.nn as nn
from copy import deepcopy

DEFAULT_PRIMITIVES = ["skip", "reuse", "adapt", "new"]

DEFAULT_PRIMITIVE_COSTS = {
    "skip": -2,
    "reuse": 0,
    "adapt": 1,
    "new": 2,
    "identity": 0
}


class Primitive(nn.Module):

    def __init__(self, primitive, expert_op, parent_expert_id, size, associated_tasks):

        super(Primitive, self).__init__()

        self.primitive = primitive
        self.parent_expert_id = parent_expert_id
        self.size = size
        self.expert_op = expert_op
        self.associated_tasks = associated_tasks

    @property
    def config(self):

        return {
            "primitive": self.primitive,
            "expert_op": self.expert_op.config,
            "parent_expert_id": self.parent_expert_id,
            "size": self.size,
            "associated_tasks": self.associated_tasks,
        }

    def forward(self, parent_input, parent_output, **kwargs):
        raise NotImplementedError

    def associate_task(self, task):
        self.associated_tasks.append(task)

    def associate_tasks(self, tasks):
        assert isinstance(tasks, list)
        self.associated_tasks += tasks

    @classmethod
    def from_config(cls, base_layer, config: dict):
        from .ops import OPERATION_TO_CLS
        # Make a deep copy of the config
        _config = deepcopy(config)
        primitive = _config.pop("primitive")

        op_config = _config.pop("expert_op")
        op_name = op_config.pop("name")
        expert_op = OPERATION_TO_CLS[op_name](base_layer, **op_config)
        
        return PRIMITIVE_TO_CLS[primitive](expert_op, **_config)
            

# Special expert for backbone
class Identity(Primitive):

    def __init__(self, expert_op, parent_expert_id, size=DEFAULT_PRIMITIVE_COSTS["identity"], associated_tasks=[]):
        super(Identity, self).__init__("identity", expert_op, parent_expert_id, size, associated_tasks)

    def forward(self, parent_input, parent_output, **kwargs):
        return self.expert_op(parent_output)


class Skip(Primitive):

    def __init__(self, expert_op, parent_expert_id=None, size=DEFAULT_PRIMITIVE_COSTS["skip"], associated_tasks=[]):
        super(Skip, self).__init__("skip", expert_op, parent_expert_id, size, associated_tasks)

    def forward(self, parent_input, parent_output, **kwargs):
        return self.expert_op(parent_input)


class Reuse(Primitive):
    """Identity operation"""
    def __init__(self, expert_op, parent_expert_id, size=DEFAULT_PRIMITIVE_COSTS["reuse"], associated_tasks=[]):
        super(Reuse, self).__init__("reuse", expert_op, parent_expert_id, size, associated_tasks)

    def forward(self, parent_input, parent_output, **kwargs):
        return self.expert_op(parent_output)


class Adapt(Primitive):

    def __init__(self, expert_op, parent_expert_id, size=DEFAULT_PRIMITIVE_COSTS["adapt"], associated_tasks=[]):
        super(Adapt, self).__init__("adapt", expert_op, parent_expert_id, size, associated_tasks)

    def forward(self, parent_input, parent_output, **kwargs):
        return self.expert_op(parent_input, parent_output, **kwargs)


class New(Primitive):

    def __init__(self, expert_op, parent_expert_id, size=DEFAULT_PRIMITIVE_COSTS["new"], associated_tasks=[]):
        super(New, self).__init__("new", expert_op, parent_expert_id, size, associated_tasks)

    def forward(self, parent_input, parent_output, **kwargs):
        return self.expert_op(parent_input, **kwargs)


PRIMITIVE_TO_CLS = {
    "identity": Identity,
    "skip": Skip,
    "reuse": Reuse,
    "adapt": Adapt,
    "new": New
}
