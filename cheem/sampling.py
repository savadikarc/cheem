import random
import torch
import numpy as np
import logging

from .dist import DistConfig

_logger = logging.getLogger(__name__)


def sample_op(search_space, probabilities=None):
    return np.random.choice(search_space, p=probabilities)


class LayerSampler:

    def __init__(self):
        self.seed = None
    
    def sample_op(self):
        raise NotImplementedError
    
    def set_seed(self, seed):
        self.seed = seed
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        np.random.seed(seed)
        random.seed(seed)

    def update_probabilities(self):
        pass
    

class HierarchicalSamplerV2(LayerSampler):

    def __init__(self, search_space):

        super(HierarchicalSamplerV2, self).__init__()
        self.search_space = search_space
        self.search_space_prob = None
        self.experts = [s.split("_", 1)[1] for s in self.search_space if "reuse" in s]

    def update_probabilities(self, search_space_prob):
        self.search_space_prob = search_space_prob

    def sample_op(self, mode):
        assert mode in ["explore", "exploit"]
        probabilities = self.search_space_prob if mode == "exploit" else None
        sampled_op = sample_op(self.search_space, probabilities=probabilities)
        return sampled_op.split("_task")[0]


class UniformSampler(LayerSampler):

    def __init__(self, search_space, search_space_prob=None):
        super(UniformSampler, self).__init__()
        self.search_space = search_space
        self.search_space_prob = search_space_prob

    def sample_op(self):
        return sample_op(self.search_space)


class Sampler:

    def __init__(self, model, sampler_type, dist_config: DistConfig):
        self.model = model
        self.sampler_type = sampler_type
        if sampler_type == "uniform":
            self.samplers = self.init_uniform_samplers(model)
        elif sampler_type == "hierarchical":
            self.samplers = self.init_hierarchical_samplers(model)
        self.dist_config = dist_config
        self.seed = None

    def init_uniform_samplers(self, model):
        layer_samplers = []
        for layer, (layer_name, cheem_layer) in enumerate(model.iter_backbone()):
            layer_sampler = UniformSampler(model.nas_search_space[layer])
            layer_samplers.append(layer_sampler)

        return layer_samplers

    def init_hierarchical_samplers(self, model):
        layer_samplers = []
        for layer, (layer_name, cheem_layer) in enumerate(model.iter_backbone()):
            layer_sampler = HierarchicalSamplerV2(model.nas_search_space[layer])
            layer_samplers.append(layer_sampler)

        return layer_samplers
    
    def update_probabilities(self):
        for layer, (layer_name, cheem_layer) in enumerate(self.model.iter_backbone()):
            layer_sampler = self.samplers[layer]
            search_space_probabilities = self.model.get_search_space_probs(layer)
            layer_sampler.update_probabilities(search_space_probabilities)
    
    def dist_setup(self, seed, constant_sample_per_worker=True):
        
        # Setting the seed here ensures that different expert_ids are sampled at each forward pass
        if self.seed is not None:
            assert seed != self.seed, "The seed must be different from the previous seed"
        
        if not constant_sample_per_worker and seed is not None:
            self.seed += seed

    def sample_ops(self, seed=0, constant_sample_per_worker=True, **kwargs):
        
        if self.dist_config.distributed:
            self.dist_setup(seed, constant_sample_per_worker)

        sampled_ops = []
        for layer, sampler in enumerate(self.samplers):
            if self.dist_config.distributed:
                sampler.set_seed(self.seed)
                self.seed += 1
            sampled_ops.append(sampler.sample_op(**kwargs))
        
        return sampled_ops


class SamplerFull:

    def __init__(self, model, sampler_type, dist_config: DistConfig):
        self.model = model
        self.sampler_type = sampler_type
        if sampler_type == "uniform":
            self.samplers = self.init_uniform_samplers(model)
        elif sampler_type == "hierarchical":
            self.samplers = self.init_hierarchical_samplers(model)
        self.dist_config = dist_config
        self.seed = None

    def init_hierarchical_samplers(self, model):
        layer_samplers = []
        for layer, (layer_name, cheem_layer, cheem_sublayer) in enumerate(model.iter_backbone()):
            layer_sampler = HierarchicalSamplerV2(model.nas_search_space[layer])
            layer_samplers.append(layer_sampler)

        return layer_samplers
    
    def update_probabilities(self):
        for layer, (layer_name, cheem_layer, cheem_sublayer) in enumerate(self.model.iter_backbone()):
            layer_sampler = self.samplers[layer]
            search_space_probabilities = self.model.get_search_space_probs(layer)
            layer_sampler.update_probabilities(search_space_probabilities)
    
    def dist_setup(self, seed, constant_sample_per_worker=True):
        
        # Setting the seed here ensures that different expert_ids are sampled at each forward pass
        if self.seed is not None:
            assert seed != self.seed, "The seed must be different from the previous seed"
        
        if not constant_sample_per_worker and seed is not None:
            self.seed += seed

    def sample_ops(self, seed=0, constant_sample_per_worker=True, **kwargs):
        
        if self.dist_config.distributed:
            self.dist_setup(seed, constant_sample_per_worker)

        sampled_ops = []
        for layer, sampler in enumerate(self.samplers):
            if self.dist_config.distributed:
                sampler.set_seed(self.seed)
                self.seed += 1
            sampled_ops.append(sampler.sample_op(**kwargs))
        
        return sampled_ops