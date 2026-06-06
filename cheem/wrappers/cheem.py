from typing import Callable, Dict, Iterable, Tuple, Any, Optional, Union
from collections import OrderedDict
import logging

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

from ..modules.primitives import DEFAULT_PRIMITIVES, DEFAULT_PRIMITIVE_COSTS
from ..modules.continual_utils import ContinualModule

_logger = logging.getLogger(__name__)


def running_stat(current_stat: nn.Parameter, batch_stat: torch.Tensor, momentum: float=0.1):

    assert momentum < 1. and momentum > 0.
    updated_stat = momentum * current_stat + (1. - momentum) * batch_stat

    return updated_stat


class Statistics(nn.Module):

    def __init__(self, expert_keys, dim, stat_func, stat_update_function):
        super().__init__()

        self.dim = dim
        self.expert_keys = expert_keys
        self.stat_func = stat_func
        self.stat_update_function = stat_update_function

        # Register buffers
        for expert_key in expert_keys:
            self.register_buffer(expert_key, torch.zeros(dim))

    def forward(self, x: torch.Tensor, expert_key: str):
        # Update the buffer
        batch_stat = self.stat_func(x)
        assert batch_stat.shape[0] == self.dim
        setattr(self, expert_key, self.stat_update_function(getattr(self, expert_key), batch_stat))
        return x
    
    def __repr__(self):
        return f"Statistics(experts={self.expert_keys}, dim={self.dim})"


class ContinualMoE(nn.Module):

    def __init__(
            self,
            backbone: nn.Module, 
            config: dict, 
            backbone_iterator: Callable[[nn.Module], Iterable[Tuple[nn.Module, nn.Module]]],
            head_factory: Callable[[nn.Module], nn.ModuleList],
            stat_funcs: Dict[str, Callable[[torch.Tensor], torch.Tensor]]=None, 
            stat_update_function: Callable[[torch.Tensor, torch.Tensor, Optional[Any]], torch.Tensor]=running_stat, 
            initial_expert_ids: str="expert_0",
        ):
        super().__init__()
        
        self.backbone = backbone
        self.backbone_iterator = backbone_iterator
        self.stat_funcs = stat_funcs
        self.stat_update_function = stat_update_function

        self.initial_expert_ids = initial_expert_ids

        # Init experts based on the config
        self.init_experts(config)
        if stat_funcs is not None:
            self.init_statistics()

        # One head per task: Should be an nn.ModuleList
        self.heads = head_factory(backbone) 

        self.grad_off()

        self.preprocessing_hook_handles = []
        self.postprocessing_hook_handles = []
        self.stat_hook_handles = []
        self._conditional_execution_hooks_registered = False

        self.task_idx = None
        self._expert_ids_to_use = None

        self.register_conditional_execution_hooks()

    def iter_backbone(self) -> Iterable[Tuple[str, Union[ContinualModule, nn.Module]]]:
        yield from self.backbone_iterator(self.backbone)

    def init_experts_from_empty_config(self):

        for layer, (layer_name, cheem_layer) in enumerate(self.iter_backbone()):

            identity_config = {
                "primitive": "identity",
                "expert_op": {
                    "name": "identity",
                },
                "parent_expert_id": None,
                "size": DEFAULT_PRIMITIVE_COSTS["identity"],
                "associated_tasks": [0],
            }
            expert_id = self.initial_expert_ids
            expert_config = {expert_id: identity_config}
            cheem_layer.from_config(expert_config)

            layer_task_to_expert_map = {0: expert_id}
            layer_expert_to_task_map = {expert_id: [0]}
            layer_expert_ids= [expert_id]

            self.task_to_expert_map.append(layer_task_to_expert_map)
            self.expert_to_task_map.append(layer_expert_to_task_map)
            self.expert_ids.append(layer_expert_ids)
            

    def init_experts(self, config: dict, ):

        self.task_to_expert_map = []
        self.expert_to_task_map = []
        self.expert_ids = []

        if len(config) == 0:
            return self.init_experts_from_empty_config()
    
        for layer, (layer_name, cheem_layer) in enumerate(self.iter_backbone()):
            
            layer_config = config[layer]
            
            cheem_layer.from_config(layer_config)

            layer_task_to_expert_map = dict()
            layer_expert_to_task_map = dict()
            for expert_id, expert_config in layer_config.items():
                associated_tasks = expert_config["associated_tasks"]
                # Associate the tasks with experts
                layer_task_to_expert_map.update({task: expert_id for task in associated_tasks})
                layer_expert_to_task_map[expert_id] = associated_tasks

            self.task_to_expert_map.append(layer_task_to_expert_map)
            self.expert_to_task_map.append(layer_expert_to_task_map)

            layer_expert_ids = sorted(list(layer_config.keys()))
            self.expert_ids.append(layer_expert_ids)

    def grad_off(self):
        self.requires_grad_(False)

    def set_task_idx(self, task_idx, train=False):

        # assert not ((task_idx == 0) and train), "Cannot train the parameters for task 0, i.e., the bakcbone model."

        self.task_idx = task_idx
        self.grad_off()

        if train and task_idx > 0:
            self.heads[str(task_idx)].requires_grad_(True)
            for layer, (layer_name, cheem_layer) in enumerate(self.iter_backbone()):
                expert_id = self.task_to_expert_map[layer][task_idx]
                cheem_layer.unfreeze(expert_id)

    def register_conditional_execution_hooks(self):
        # Conditional execution for the backbone layer which serves as the task memory.
        for layer, (layer_name, cheem_layer) in enumerate(self.iter_backbone()):
            preprocesing_hook_handle = cheem_layer.register_forward_pre_hook(self.preprocessing_hook(layer), with_kwargs=True)
            self.preprocessing_hook_handles.append(preprocesing_hook_handle)

        self._conditional_execution_hooks_registered = True

    def preprocessing_hook(self, l: int):

        def preprocess(module, input, kwargs):
            
            expert_id = None
            if self._expert_ids_to_use:
                # Is the expert id to use defined by the forward/nas method?
                expert_id = self._expert_ids_to_use[l]
            else:
                # If not, use the task_to_expert_map
                expert_id = self.task_to_expert_map[l][self.task_idx]
            
            kwargs["expert_id"] = expert_id
            
            return input, kwargs

        return preprocess

    def register_stat_hooks(self, task_idx: int):
        
        assert self._conditional_execution_hooks_registered, "Conditional execution hooks must be registered before registering the stat hooks."

        self.stat_hook_handles = []
        for layer, (layer_name, cheem_layer) in enumerate(self.iter_backbone()):
            layer_stat_hooks = dict()
            # Register the hooks for the experts of task_idx
            expert_id = self.task_to_expert_map[layer][task_idx]
            # Register the hooks for the expert, but
            # define which task this expert is used for. This way a new mean is
            # calculated for each task
            expert_stat_hook_handle = cheem_layer.register_forward_hook(self.stat_hook(layer, expert_id, task_idx))
            layer_stat_hooks = {expert_id: expert_stat_hook_handle}

            # Save the handles since we need to remove the hooks later
            self.stat_hook_handles.append(layer_stat_hooks)

    def remove_stat_hooks(self):

        for layer, layer_stat_hooks in enumerate(self.stat_hook_handles):
            for expert_id, stat_hook_handle in layer_stat_hooks.items():
                stat_hook_handle.remove()
        self.stat_hook_handles = []

    def init_statistics(self):
        
        for stat, stat_func in self.stat_funcs.items():
            stats = []
            for layer, (layer_name, cheem_layer) in enumerate(self.iter_backbone()):
                dim = cheem_layer.out_dim
                expert_list = self.expert_ids[layer]
                expert_to_task_map = self.expert_to_task_map[layer]

                # Expand with the associated tasks
                stat_keys = []
                for expert_id in expert_list:
                    associated_tasks = expert_to_task_map[expert_id]
                    for task in associated_tasks:
                        stat_keys.append(f"{expert_id}_task{task}")
                layer_stats = Statistics(stat_keys, dim, stat_func, self.stat_update_function)
                stats.append(layer_stats)

            setattr(self, stat, nn.ModuleList(stats))

    def stat_hook(self, layer: int, expert_id: str, associated_task_idx: int):

        def calculate_stats(module, input, output):
            
            with torch.no_grad():
                for stat in self.stat_funcs.keys():
                    stat_module = getattr(self, stat)[layer]
                    stat_key = f"{expert_id}_task{associated_task_idx}"
                    stat_module(output, stat_key)

        return calculate_stats

    def state_dict(self, *args, destination=None, prefix='', keep_vars=False):

        _state_dict = super().state_dict(*args, destination=destination, prefix=prefix, keep_vars=keep_vars)
        # Remove the backbone parameters
        keys_wo_backbone = [key for key in _state_dict.keys() if "expert" in key or key.startswith("heads")]

        return OrderedDict({key: _state_dict[key] for key in keys_wo_backbone})

    def load_state_dict(self, state_dict: 'OrderedDict[str, torch.Tensor]', strict: bool = False):
        # Note the change of default value of strict from True to False
        return super().load_state_dict(state_dict, strict)

    def forward(self, x, expert_ids: int=None, return_features=False):
        self._expert_ids_to_use = expert_ids

        x = self.backbone.forward_features(x)
        x = self.backbone.forward_head(x, pre_logits=True)

        self._expert_ids_to_use = None

        if return_features:
            return x
        
        x = self.heads[str(self.task_idx)](x)

        return x

    @property
    def config(self):
        config = []
        for layer, (layer_name, cheem_layer) in enumerate(self.iter_backbone()):
            config.append(cheem_layer.config)
        
        return config


class Supernet(ContinualMoE):

    def __init__(
            self, 
            task_idx: int,
            primitive_op_kwargs: dict,
            backbone: nn.Module, 
            config: dict, 
            backbone_iterator: Callable[[nn.Module], Iterable[Tuple[nn.Module, nn.Module]]],
            head_factory: Callable[[nn.Module], nn.ModuleList],
            stat_funcs: Dict[str, Callable[[torch.Tensor], torch.Tensor]]=None, 
            stat_update_function: Callable[[torch.Tensor, torch.Tensor, Optional[Any]], torch.Tensor]=running_stat, 
            initial_expert_ids: str="expert_0", 
        ):

        # NAS supernet is only used after training the initial backbone
        assert task_idx > 0

        # Initialize the previous learned model with the default arguments
        super().__init__(
            backbone=backbone, 
            config=config, 
            backbone_iterator=backbone_iterator, 
            head_factory=head_factory, 
            stat_funcs=stat_funcs,
            stat_update_function=stat_update_function, 
            initial_expert_ids=initial_expert_ids
        )
        
        self.task_idx = task_idx

        self.init_search_space_ops(**primitive_op_kwargs)
        self.unfreeze()

        self.learned_ops = None

        self.seed = None

    def generate_primitive_config(self, primitive, primitive_op_kwargs, parent_expert_id=None):
        config = {
            "primitive": primitive,
            "expert_op": primitive_op_kwargs[primitive],
            "parent_expert_id": parent_expert_id,
            "size": DEFAULT_PRIMITIVE_COSTS[primitive],
            "associated_tasks": [],
        }
        return config

    def init_search_space_ops(self, **primitive_op_kwargs):

        self.nas_expert_list = []
        self.nas_search_space = []
        previous_config = super().config
        primitives_to_use = DEFAULT_PRIMITIVES

        for layer, (layer_name, cheem_layer) in enumerate(self.iter_backbone()):
            layer_config = previous_config[layer]
            layer_expert_ids = self.expert_ids[layer]

            # Hide the previous skip experts form NAS since we don't want to reuse/adapt them
            expert_ids_for_nas = [expert_id for expert_id in layer_expert_ids if layer_config[expert_id]["primitive"] != "skip"]

            # Save for future reference
            self.nas_expert_list.append(expert_ids_for_nas)

            # layer_nas_experts = dict()
            n_experts = len(expert_ids_for_nas)
            num_ops = 0 # Reuse always present
            if "reuse" in primitives_to_use:
                num_ops += n_experts
            if "adapt" in primitives_to_use:
                num_ops += n_experts
            if "new" in primitives_to_use:
                num_ops += 1
            if "skip" in primitives_to_use:
                num_ops += 1
            layer_nas_search_space = []

            for expert_id in expert_ids_for_nas:
                if "reuse" in primitives_to_use:
                    # Create the Reuse expert
                    nas_expert_id = f"reuse_{expert_id}"
                    reuse_config = self.generate_primitive_config("reuse", primitive_op_kwargs, parent_expert_id=expert_id)
                    cheem_layer.add_expert_from_config(nas_expert_id, reuse_config)
                    layer_nas_search_space.append(nas_expert_id)
                if "adapt" in primitives_to_use:
                    # Create the Adapt expert
                    nas_expert_id = f"adapt_{expert_id}"
                    adapt_config = self.generate_primitive_config("adapt", primitive_op_kwargs, parent_expert_id=expert_id)
                    cheem_layer.add_expert_from_config(nas_expert_id, adapt_config)
                    layer_nas_search_space.append(nas_expert_id)

            if "new" in primitives_to_use:
                # Create the new expert
                nas_expert_id = "new"
                new_config = self.generate_primitive_config("new", primitive_op_kwargs)
                cheem_layer.add_expert_from_config(nas_expert_id, new_config)
                layer_nas_search_space.append(nas_expert_id)

            if "skip" in primitives_to_use:
                # Create the skip expert
                nas_expert_id = "skip"
                skip_config = self.generate_primitive_config("skip", primitive_op_kwargs)
                cheem_layer.add_expert_from_config(nas_expert_id, skip_config)
                layer_nas_search_space.append(nas_expert_id)

            assert len(layer_nas_search_space) == num_ops, f"Expected {num_ops}, got {len(layer_nas_search_space)}"

            self.nas_search_space.append(layer_nas_search_space)

    def get_search_space_probs(self, layer):
        # Default is a uniform distribution
        return [1. / len(self.nas_search_space[layer]) for _ in self.nas_search_space[layer]]

    def unfreeze(self):
        self.heads[str(self.task_idx)].requires_grad_(True)
    
    def expert_size(self, layer, expert_id):
        config = layer.config[expert_id]
        op_size = config["size"]
        if config["primitive"] in ["reuse", "adapt"]:
            parent_expert_id = config["parent_expert_id"]
            parent_op_size = self.expert_size(layer, parent_expert_id)
            op_size += parent_op_size
        return op_size
    
    def arch_size(self, nas_expert_ids):

        size = 0
        for layer, (expert_id, (layer_name, cheem_layer)) in enumerate(zip(nas_expert_ids, self.iter_backbone())):
            # config = cheem_layer.config[expert_id]
            # op_size = config["size"]
            op_size = self.expert_size(cheem_layer, expert_id)
            size += op_size
        return size

    def choose_ops(self, expert_ids: list[str]):
        self.learned_ops = expert_ids
        for layer, (chosen_nas_expert_id, (layer_name, cheem_layer)) in enumerate(zip(expert_ids, self.iter_backbone())):
            layer_config = cheem_layer.config[chosen_nas_expert_id]
            primitive = layer_config["primitive"]
            if primitive == "reuse":
                chosen_expert_id = layer_config["parent_expert_id"]
            else:
                # Generate a new expert id
                chosen_expert_id = f"expert_{len(self.expert_ids[layer])}"
                cheem_layer.rename_expert(chosen_nas_expert_id, chosen_expert_id)
                self.expert_ids[layer].append(chosen_expert_id)

            # Associate the task with the chosen expert
            cheem_layer.associate_task(chosen_expert_id, self.task_idx)

            # Remove the excess experts
            existing_expert_ids = set(cheem_layer.config.keys())
            required_expert_ids = set(self.expert_ids[layer])
            extra_experts = list(existing_expert_ids.difference(required_expert_ids))

            for extra_expert_id in extra_experts:
                cheem_layer.remove_expert(extra_expert_id)

    def forward(
            self, 
            x, 
            task_idx: int=None,
            expert_ids: list[int]=None,
            return_features=False,
        ):

        if expert_ids is not None:
            # expert_ids will be defined when calculating the task_stats or
            # running the evolutionary search
            assert task_idx is None
        elif task_idx is not None:
            assert expert_ids is None
            expert_ids = [self.task_to_expert_map[l][task_idx] for l in range(len(self.task_to_expert_map))]
        else:
            raise ValueError("Either task_idx or expert_ids must be defined.")
        
        self._expert_ids_to_use = expert_ids

        task_idx = self.task_idx if task_idx is None else task_idx
        
        x = self.backbone.forward_features(x)
        x = self.backbone.forward_head(x, pre_logits=True)
        # Reset
        self._expert_ids_to_use = None

        if return_features:
            return x
        
        x = self.heads[str(task_idx)](x)
        return x

    @property
    def config(self):
        assert self.learned_ops is not None, "Final operators must be chosen for config to be valid."
        return super().config


class SimilaritySupernet(Supernet):

    def __init__(
            self, 
            task_idx: int,
            primitive_op_kwargs: dict,
            backbone: nn.Module, 
            config: dict, 
            backbone_iterator: Callable[[nn.Module], Iterable[Tuple[nn.Module, nn.Module]]],
            head_factory: Callable[[nn.Module], nn.ModuleList],
            stat_funcs: Callable[[torch.Tensor], torch.Tensor]=None, 
            stat_update_function: Callable[[torch.Tensor, torch.Tensor, Optional[Any]], torch.Tensor]=running_stat, 
            initial_expert_ids: str="expert_0", 
            similarity_stat=None,
            normalize_similarities: bool=True,
        ):

        super().__init__(
            task_idx=task_idx,
            primitive_op_kwargs=primitive_op_kwargs,
            backbone=backbone,
            config=config,
            backbone_iterator=backbone_iterator,
            head_factory=head_factory,
            stat_funcs=stat_funcs,
            stat_update_function=stat_update_function,
            initial_expert_ids=initial_expert_ids,
        )
        
        self.normalize_similarities = normalize_similarities
        self.similarities = None
        self.similarity_stat = similarity_stat
        assert self.similarity_stat is not None, "Similarity stat must be defined."
        self.task_similarity_stat = f"task_{self.similarity_stat}"

        if stat_funcs is not None:
            self.init_task_statistics()

    def init_task_statistics(self):

        for stat, stat_func in self.stat_funcs.items():
            stats = []
            for layer, (layer_name, cheem_layer) in enumerate(self.iter_backbone()):
                dim = cheem_layer.out_dim
                expert_list = self.expert_ids[layer]
                expert_to_task_map = self.expert_to_task_map[layer]

                # Expand with the associated tasks
                stat_keys = []
                for expert_id in expert_list:
                    associated_tasks = expert_to_task_map[expert_id]
                    for task in associated_tasks:
                        stat_keys.append(f"{expert_id}_task{task}")
                layer_stats = Statistics(stat_keys, dim, stat_func, self.stat_update_function)
                
                stats.append(layer_stats)

            setattr(self, f"task_{stat}", nn.ModuleList(stats))

    def stat_hook(self, layer: int, expert_id: str, associated_task_idx: int):

        def calculate_stats(module, input, output):
            
            with torch.no_grad():
                for stat in self.stat_funcs.keys():
                    stat_module = getattr(self, f"task_{stat}")[layer]
                    stat_key = f"{expert_id}_task{associated_task_idx}"
                    stat_module(output, stat_key)

        return calculate_stats
    
    @torch.no_grad()
    def calculate_similarities(self):

        self._similarities = []
        min_similarity = 2.
        max_similarity = -2.
        for layer, (layer_name, cheem_layer) in enumerate(self.iter_backbone()):

            expert_list = self.nas_expert_list[layer]
            layer_expert_list = []
            # Expand with the associated tasks
            config = cheem_layer.config
            for expert_id in expert_list:
                associated_tasks = config[expert_id]["associated_tasks"]
                for task in associated_tasks:
                    layer_expert_list.append(f"{expert_id}_task{task}")

            stats = getattr(self, self.similarity_stat)[layer]
            task_stats = getattr(self, self.task_similarity_stat)[layer]
            # layer_similarities = torch.zeros(len(layer_expert_list), dtype=dtype)
            layer_similarities = dict()

            for i, expert_id in enumerate(layer_expert_list):
                stored_stat = getattr(stats, expert_id)
                task_stat = getattr(task_stats, expert_id)
                similarity = F.cosine_similarity(stored_stat, task_stat, dim=0).item()
                layer_similarities[expert_id] = similarity
                min_similarity = min(min_similarity, similarity)
                max_similarity = max(max_similarity, similarity)

            self._similarities.append(layer_similarities)

        self.min_similarity = min_similarity
        self.max_similarity = max_similarity

        if self.normalize_similarities:
            self.calculate_normalized_similarities()
            self.similarities = self._normalized_similarities
        else:
            self.similarities = self._similarities

        self.calculate_search_space_probs()

    def calculate_normalized_similarities(self):
        self._normalized_similarities = []
        for l, _similarities in enumerate(self._similarities):
            layer_similarities = dict()
            for expert_id, similarity in _similarities.items():
                similarity = (similarity - self.min_similarity) / (self.max_similarity - self.min_similarity + 1e-8)
                similarity = 2. * similarity - 1.
                layer_similarities[expert_id] = similarity

            self._normalized_similarities.append(layer_similarities)

    def calculate_search_space_probs(self):
        self.search_space_probabilities = []
        self.expert_sampling_probabilities = []
        self.retention_probabilities = []
        for layer, (layer_name, cheem_layer) in enumerate(self.iter_backbone()):
            nas_expert_ids = self.nas_expert_list[layer]
            search_space_ids = self.nas_search_space[layer]
            similarities = self.similarities[layer]

            indices = {}

            layer_similarities = []
            composite_ids = []
            for i, nas_expert_id in enumerate(nas_expert_ids):
                for associated_task in cheem_layer.config[nas_expert_id]["associated_tasks"]:
                    expert_id = f"{nas_expert_id}_task{associated_task}"
                    composite_ids.append(expert_id)
                    indices[expert_id] = i
                    layer_similarities.append(similarities[expert_id])
            new_skip_similarities = -1. * max(layer_similarities)
            layer_similarities.append(new_skip_similarities)
            layer_similarities = torch.tensor(layer_similarities, dtype=torch.float32)
            expert_sampling_probs = F.softmax(layer_similarities, dim=0).cpu().numpy()
            retention_probs = torch.sigmoid(layer_similarities[:-1]).cpu().numpy()

            self.expert_sampling_probabilities.append({
                expert_id: expert_sampling_probs[i] for i, expert_id in enumerate(composite_ids)
            })
            self.retention_probabilities.append({
                expert_id: retention_probs[i] for i, expert_id in enumerate(composite_ids)
            })

            reuse = expert_sampling_probs[:-1] * retention_probs
            adapt = expert_sampling_probs[:-1] * (1 - retention_probs)
            new = 0.5 * expert_sampling_probs[-1]
            skip = 0.5 * expert_sampling_probs[-1]

            reuse_probabilities = np.zeros((len(nas_expert_ids),))
            adapt_probabilities = np.zeros((len(nas_expert_ids),))
            for i, expert_id in enumerate(composite_ids):
                reuse_probabilities[indices[expert_id]] += reuse[i]
                adapt_probabilities[indices[expert_id]] += adapt[i]

            search_space_probabilities = np.zeros((len(search_space_ids),))
            for i, expert_id in enumerate(nas_expert_ids):
                reuse_id = f"reuse_{expert_id}"
                adapt_id = f"adapt_{expert_id}"
                reuse_prob = reuse_probabilities[i]
                adapt_prob = adapt_probabilities[i]
                search_space_probabilities[search_space_ids.index(reuse_id)] = reuse_prob
                search_space_probabilities[search_space_ids.index(adapt_id)] = adapt_prob
            search_space_probabilities[search_space_ids.index("new")] = new
            search_space_probabilities[search_space_ids.index("skip")] = skip
            search_space_probabilities = search_space_probabilities / search_space_probabilities.sum()

            assert len(search_space_probabilities) == len(search_space_ids)
            self.search_space_probabilities.append(search_space_probabilities)

    def get_search_space_probs(self, layer):
        return self.search_space_probabilities[layer]
