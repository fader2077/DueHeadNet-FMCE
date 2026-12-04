# DueHeadNet-FMCE: Feature-Map Constraints with Cosine Similarity Loss

透過特徵圖約束與餘弦相似度損失函數提升特徵學習能力

A dual-head CNN that adds a cosine-similarity penalty between the feature maps of its two heads, so the second head learns features that differ from the pre-trained first head. Evaluated on CIFAR-10, Caltech-101 and Flowers-102.

## Motivation

Standard CNNs often learn similar or overlapping features. This redundancy can limit generalization, especially on datasets where classes differ only in fine visual detail. We ask whether a simple loss term can push two parts of a network to learn complementary rather than overlapping features.

## Method

**Dual-head architecture (DueHeadNet).** Two SE-ResNet backbones built with `timm`:

- `model1`: a pre-trained backbone.
- `model2`: a second backbone trained from scratch, meant to cover features `model1` misses.

Both heads receive the same image. Their feature maps are added together and passed to the classifier.

**Feature-Map Constraint Enhancement (FMCE).** During training, the cosine similarity between the flattened feature maps of `model1` and `model2` is used as a penalty and added to the classification loss:

```
Total Loss = CrossEntropyLoss + CosineSimilarityLoss(features_model1, features_model2)
```

A similarity near 1 (overlapping features) increases the loss; a similarity near 0 (independent features) reduces it.

**Training setup.** AdamW (lr 4e-4, weight decay 5e-4), CosineAnnealingLR, 30 epochs, batch size 64. Metric: top-1 accuracy on the test split.

**Compared models.**

1. Single SE-ResNet baselines (34 / 50 / 101 / 152).
2. DueHeadNet without the constraint (NFMCE).
3. DueHeadNet with the constraint (FMCE).

## Results

Top-1 accuracy (%). Parameters are for the full model.

| Model | Params | CIFAR-10 | Caltech-101 | Flowers-102 |
| --- | ---: | ---: | ---: | ---: |
| SE-ResNet34 | 21.49M | 76.45 | 72.06 | 41.56 |
| SE-ResNet50 | 26.24M | 77.23 | 72.23 | 42.25 |
| SE-ResNet101 | 47.48M | 77.38 | 72.52 | 45.29 |
| SE-ResNet152 | 64.98M | **77.88** | 72.98 | 45.39 |
| DueHeadNet (SE-ResNet18) NFMCE | 23.21M | 76.97 | 71.88 | 45.19 |
| DueHeadNet (SE-ResNet18) FMCE | 23.21M | 77.11 | 73.04 | 45.98 |
| DueHeadNet (SE-ResNet34) NFMCE | 43.57M | 77.70 | 72.48 | 47.05 |
| DueHeadNet (SE-ResNet34) FMCE | 43.57M | 77.83 | **73.24** | **47.35** |

Observations:

- FMCE scored higher than NFMCE on every dataset and both backbone sizes.
- DueHeadNet (SE-ResNet34) FMCE reached 77.83% on CIFAR-10, close to SE-ResNet152 (77.88%), with about 33% fewer parameters (43.57M vs 64.98M).
- The largest gains over single-backbone baselines were on Flowers-102, where classes are visually similar.

Accuracy curves for each dataset are in [`imgs/`](imgs/); raw per-run logs are in [`exp_data/`](exp_data/).

### Statistical check

A chi-square test compared FMCE and NFMCE (SE-ResNet34 backbone) on each dataset.

| Dataset | NFMCE | FMCE | Gap | p-value | Result |
| --- | ---: | ---: | ---: | ---: | --- |
| CIFAR-10 | 77.70% | 77.83% | +0.13 | 0.838 | Not significant |
| Caltech-101 | 72.48% | 73.24% | +0.76 | 0.356 | Not significant |
| Flowers-102 | 47.05% | 47.35% | +0.30 | 0.759 | Not significant |

All p-values are above 0.05, so the FMCE improvement over NFMCE is consistent in direction but **not statistically significant** in this setup. Results come from a single 30-epoch training schedule per configuration.

## Repository layout

```
src/cifar10/       models.py (DueHeadNet), losses.py, utils.py, main.py, main.ipynb
src/caltech101/    utils.py, main.ipynb
src/flowers102/    models.py, losses.py, utils.py, main.ipynb
exp_data/          per-run JSON logs and plotting scripts
imgs/              accuracy comparison plots
```

## Running

```bash
pip install -r requirements.txt
cd src/cifar10
python main.py --help
```

The Caltech-101 and Flowers-102 experiments run from their `main.ipynb` notebooks.

## Future work

- Apply the constraint to other architectures (Transformers, ConvNeXt).
- Test on detection and segmentation tasks.
- Study how the weight of the cosine-similarity term affects learned features.

## Team and credits

NYCU course project, Group 5 (2025): 呂茗憲, 詹智雅, 李郡益, 李捷新 (Jie-Xin Li).

The DueHeadNet code and experiment scripts are based on [hibana2077/Feature-Map-Constraints-Enhance-Learning](https://github.com/hibana2077/Feature-Map-Constraints-Enhance-Learning) by 李軒豪 (Syuan-Hao Li), released under the MIT License. The original copyright notice is kept in [`LICENSE`](LICENSE).
