# MK-UNet++

MK-UNet's multi-kernel blocks on a UNet++ nested dense skip grid, for polyp segmentation. The code builds on [SLDGroup/MK-UNet](https://github.com/SLDGroup/MK-UNet).

**Result in one line:** in this experiment MK-UNet++ did not improve on MK-UNet. It is roughly tied when trained on ClinicDB, clearly worse when trained on ColonDB, and costs about 2.2 times the FLOPs at a similar parameter count.

## Architecture

The encoder is the MK-UNet encoder, unchanged. The decoder is replaced by a nested grid of nodes X(i,j), where i is the depth and j is the position along the skip pathway (i + j <= 4):

```
X(0,0) -- X(0,1) -- X(0,2) -- X(0,3) -- X(0,4) -> 1x1 conv head
X(1,0) -- X(1,1) -- X(1,2) -- X(1,3)
X(2,0) -- X(2,1) -- X(2,2)
X(3,0) -- X(3,1)
X(4,0)
```

`X(i,0)` are the five encoder outputs (channels 16, 32, 64, 96, 160). Every other node is:

```
g      = Up(1x1 projection of X(i+1, j-1))
s_k    = GAG(g, X(i,k))          for k = 0 .. j-1
X(i,j) = MKIRA(g + Fuse(s_0, ..., s_{j-1}))
```

- **MKIR:** multi-kernel inverted residual block (parallel depth-wise 1, 3 and 5 convolutions), from MK-UNet.
- **MKIRA:** channel attention, then spatial attention, then MKIR, the order MK-UNet uses in its decoder.
- **GAG:** grouped attention gate, one per skip tensor (20 gates over 10 nested nodes).
- **Fuse:** 1x1 convolution and batch norm (identity when there is a single skip).

There is no deep supervision: the model returns one logit map, like MK-UNet. The two deepest-resolution stages use activation checkpointing during training, which lowers memory without changing outputs or gradients.

`mkunet_network.py` is an unmodified copy of the baseline. The new model is in `mkunet_pp.py`.

## Results

Image size 352, one run per model and dataset. Each checkpoint is the one with the best **validation** Dice; test scores never select a checkpoint.

### Complexity

| Model | Params (M) | FLOPs at 256 (G) | FLOPs at 352 (G) |
|---|---|---|---|
| MK-UNet | 0.316 | 0.328 | 0.619 |
| MK-UNet++ | 0.311 | 0.713 | 1.349 |

FLOPs are as counted by `thop`.

### In-domain

| Dataset | Model | Best val Dice | Test Dice | Test IoU | Best epoch |
|---|---|---|---|---|---|
| ClinicDB | MK-UNet | 0.8960 | **0.9372** | **0.8866** | 197 |
| ClinicDB | MK-UNet++ | 0.9015 | 0.9341 | 0.8817 | 194 |
| ColonDB | MK-UNet | 0.8910 | **0.9114** | **0.8449** | 173 |
| ColonDB | MK-UNet++ | 0.8677 | 0.8667 | 0.7910 | 140 |

### Cross-dataset (tested on the dataset not used for training)

| Trained on | Tested on | Model | Dice | IoU |
|---|---|---|---|---|
| ClinicDB | ColonDB | MK-UNet | 0.5753 | **0.4744** |
| ClinicDB | ColonDB | MK-UNet++ | 0.5764 | 0.4607 |
| ColonDB | ClinicDB | MK-UNet | **0.6872** | **0.5932** |
| ColonDB | ClinicDB | MK-UNet++ | 0.6253 | 0.5288 |

`results/cross_dataset_results.csv` also has scores computed at each image's native resolution.

## Read these numbers with care

- **One unseeded run** per model and dataset. Differences as small as those on ClinicDB are not meaningful.
- **Small test sets:** 62 ClinicDB images and 38 ColonDB images.
- **Frame-level splits:** neighbouring video frames can fall in both train and test, so in-domain scores are optimistic. Cross-dataset scores are the better test of generalisation.
- **Different machines:** MK-UNet was trained on a laptop RTX 4060, MK-UNet++ on a Colab L4 (both MK-UNet++ runs sharing one GPU). Both used PyTorch 2.5.1, timm 0.6.12 and albumentations 1.1.0. The MK-UNet++ checkpoints were re-evaluated on the laptop and gave the same scores.
- The default evaluation follows the original `test_polyp.py` protocol, so the two models are compared the same way.

## Setup

Tested with Python 3.10, PyTorch 2.5.1 (CUDA 12.1) and NumPy 1.26.4.

```bash
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
pip install numpy==1.26.4 albumentations==1.1.0 timm==0.6.12 opencv-python thop medpy pandas openpyxl scipy scikit-image scikit-learn seaborn matplotlib simpleitk tqdm segmentation-mask-overlay==0.3.4
```

`requirements.txt` is the original MK-UNet list.

### Data

Use the ClinicDB and ColonDB splits linked by the MK-UNet authors ([ClinicDB](https://drive.google.com/drive/folders/1FPJr5f91uUCikxMvkwtZSEnYHemTZq1P?usp=share_link), [ColonDB](https://drive.google.com/drive/folders/1u4_8dMztnEBUaX-w3XfUR3jXLBhpccPA?usp=share_link)), arranged as:

```
data/polyp/target/{ClinicDB,ColonDB}/{train,val,test}/{images,masks}
```

## Training

Settings: batch size 8, learning rate 0.0005, 200 epochs, augmentation on, AdamW, cosine annealing, structure loss.

```bash
python -W ignore train_polyp.py --network MK_UNet_PP --dataset_name ClinicDB --runs 1 --epoch 200 --batchsize 8 --lr 0.0005
python -W ignore train_polyp.py --network MK_UNet_PP --dataset_name ColonDB --runs 1 --epoch 200 --batchsize 8 --lr 0.0005
```

For the baseline, use `--network MK_UNet`. Each run writes to `model_pth/<run_id>/`. To continue an interrupted run, repeat its command with `--resume <run_id>`.

## Evaluation

This tests a checkpoint on both datasets, giving the in-domain and the cross-dataset score:

```bash
python -W ignore eval_cross_dataset.py --network MK_UNet_PP --checkpoint model_pth/<run_id>/<run_id>-best.pth
```

The model and shape checks are run with:

```bash
python -W ignore verify_mkunet_pp.py
```

## Acknowledgements and citations

This repository is a derivative of [MK-UNet](https://github.com/SLDGroup/MK-UNet) by Md Mostafijur Rahman and Radu Marculescu (System Level Design Group, The University of Texas at Austin), released under the BSD 3-Clause License. Their copyright notice is kept in `LICENSE`.

| Source | What it contributes here |
|---|---|
| MK-UNet (Rahman and Marculescu) | `mkunet_network.py` (unmodified), the MKIR block and attention modules reused in `mkunet_pp.py`, the `utils/` code, and the training and test scripts, which are modified here |
| UNet++ (Zhou, Siddiquee, Tajbakhsh and Liang) | The nested dense skip design |
| Attention U-Net (Oktay et al.) | The attention gate idea behind GAG |
| CBAM (Woo, Park, Lee and Kweon) | The channel and spatial attention design |
| CVC-ClinicDB (Bernal et al.) and CVC-ColonDB (Tajbakhsh et al.) | The polyp datasets. No dataset files are included in this repository |

The MK-UNet authors also thank [EMCAD](https://github.com/SLDGroup/EMCAD), [CASCADE](https://github.com/SLDGroup/CASCADE), [MERIT](https://github.com/SLDGroup/MERIT), [G-CASCADE](https://github.com/SLDGroup/G-CASCADE), [PP-SAM](https://github.com/SLDGroup/PP-SAM), [PraNet](https://github.com/DengPingFan/PraNet) and [Polyp-PVT](https://github.com/DengPingFan/Polyp-PVT), on which their framework is based.

```
@inproceedings{rahman2025mk,
  title={Mk-unet: Multi-kernel lightweight cnn for medical image segmentation},
  author={Rahman, Md Mostafijur and Marculescu, Radu},
  booktitle={Proceedings of the IEEE/CVF International Conference on Computer Vision},
  pages={1042--1051},
  year={2025}
}

@article{zhou2019unetplusplus,
  title={UNet++: Redesigning Skip Connections to Exploit Multiscale Features in Image Segmentation},
  author={Zhou, Zongwei and Siddiquee, Md Mahfuzur Rahman and Tajbakhsh, Nima and Liang, Jianming},
  journal={IEEE Transactions on Medical Imaging},
  volume={39},
  number={6},
  pages={1856--1867},
  year={2020}
}

@inproceedings{oktay2018attention,
  title={Attention U-Net: Learning Where to Look for the Pancreas},
  author={Oktay, Ozan and Schlemper, Jo and Le Folgoc, Loic and Lee, Matthew and Heinrich, Mattias and Misawa, Kazunari and Mori, Kensaku and McDonagh, Steven and Hammerla, Nils Y. and Kainz, Bernhard and Glocker, Ben and Rueckert, Daniel},
  booktitle={Medical Imaging with Deep Learning},
  year={2018}
}

@inproceedings{woo2018cbam,
  title={CBAM: Convolutional Block Attention Module},
  author={Woo, Sanghyun and Park, Jongchan and Lee, Joon-Young and Kweon, In So},
  booktitle={European Conference on Computer Vision},
  year={2018}
}

@article{bernal2015wmdova,
  title={WM-DOVA maps for accurate polyp highlighting in colonoscopy: Validation vs. saliency maps from physicians},
  author={Bernal, Jorge and S{\'a}nchez, F. Javier and Fern{\'a}ndez-Esparrach, Gloria and Gil, Debora and Rodr{\'\i}guez, Cristina and Vilari{\~n}o, Fernando},
  journal={Computerized Medical Imaging and Graphics},
  volume={43},
  pages={99--111},
  year={2015}
}

@article{tajbakhsh2016polyp,
  title={Automated Polyp Detection in Colonoscopy Videos Using Shape and Context Information},
  author={Tajbakhsh, Nima and Gurudu, Suryakanth R. and Liang, Jianming},
  journal={IEEE Transactions on Medical Imaging},
  volume={35},
  number={2},
  pages={630--644},
  year={2016}
}
```
