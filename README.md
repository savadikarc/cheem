# cheem

[Chinmay Savadikar](https://savadikarc.github.io)<sup>1</sup>, Michelle Dai<sup>2</sup>, [Tianfu Wu](https://ece.ncsu.edu/people/twu19/)<sup>1</sup><br>
<sup>1</sup>North Carolina State University, <sup>2</sup>Johns Hopkins University<br>
CVPR 2026<br>
[[**CVPR Proceedings**](https://openaccess.thecvf.com/content/CVPR2026/papers/Savadikar_CHEEM_Continual_Learning_by_Reuse_New_Adapt_and_Skip_-_CVPR_2026_paper.pdf)] | [[**ArXiv**](https://arxiv.org/abs/2303.08250)]


# Data Preparation
1. Download the ImageNet dataset and place it in `data/imagenet/`.
2. Download the individual datasets from the MTIL benchmark and place them in `data/MTIL/`.
The expected MTIL dataset directories are configured in [`conf/benchmark/mtil.yaml`](conf/benchmark/mtil.yaml).

# Training and Evaluation

## ImageNet Mean calculation

Before running MTIL experiments, compute the ImageNet feature means used to initialize the component:

```bash
bash scripts/imagenet/calculate_imagenet_mean.sh <GPU> <SEED> [vit_base|deit_tiny]
```

The model variant defaults to `vit_base`. For example, to compute ViT-Base means on GPU `0` with seed `42`:

```bash
bash scripts/imagenet/calculate_imagenet_mean.sh 0 42
```

To compute DeiT-Tiny means:

```bash
bash scripts/imagenet/calculate_imagenet_mean.sh 0 42 deit_tiny
```

The script expects ImageNet at `data/imagenet/` and writes the mean checkpoint to:

```text
artifacts/<MODEL>/mlp_down-imagenet-mean/means.pth
```

where `<MODEL>` is `vit_base` or `diet_tiny`.


## Training and evaluating on MTIL

The MTIL benchmark is trained incrementally from the ImageNet initialization task through the remaining 11 downstream tasks:

```text
imagenet -> aircraft -> caltech-101 -> cifar100 -> dtd -> eurosat -> vgg-flowers -> food-101 -> mnist -> oxford-pets -> stanfordcars -> sun397
```

Before running MTIL, make sure:

- MTIL datasets are available under `data/MTIL/`.
- ImageNet is available at `data/imagenet`.
- The MLP ImageNet mean checkpoint exists at `artifacts/<MODEL>/mlp_down-imagenet-mean/means.pth`, where `<MODEL>` is `vit_base` or `diet_tiny`.
- `WANDB_USERNAME` in [`scripts/mtil/run_mlp.sh`](scripts/mtil/run_mlp.sh) is updated if `LOG_WANDB=True`.

Run the MLP experiment with:

```bash
bash scripts/mtil/run_mlp.sh <GPU> <SEED> [vit_base|deit_tiny]
```

The model variant defaults to `vit_base`. For example, to run ViT-Base on GPU `0` with seed `42`:

```bash
bash scripts/mtil/run_mlp.sh 0 42
```

To run DeiT-Tiny:

```bash
bash scripts/mtil/run_mlp.sh 0 42 deit_tiny
```

The script runs `search.py`, `finetune.py`, and `evaluate.py` for each downstream MTIL task. Outputs are written to:

```text
artifacts/<MODEL>/mtil/ee-<SEED><SUFFIX>/
```

where `<MODEL>` is `vit_base` or `diet_tiny`, and `<SUFFIX>` is the model-specific suffix defined in the script. Each task's output includes:
