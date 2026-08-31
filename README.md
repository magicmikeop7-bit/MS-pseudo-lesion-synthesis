# Anatomy-Constrained 2.5D CycleGAN for MS Lesion Synthesis

This project extends [pytorch-CycleGAN-and-pix2pix](https://github.com/junyanz/pytorch-CycleGAN-and-pix2pix) to synthesize multiple sclerosis (MS) lesions in **lesion-free T1-weighted MRI**. It uses unpaired training, so lesion-free and real MS images do not need to come from the same subject.

Three adjacent slices form a 2.5D image input, with a white-matter prior supplied as the fourth channel. A stochastic mask generator predicts lesion masks across neighboring slices. A mask-conditioned appearance generator synthesizes lesions within anatomically constrained regions, and Gaussian feathering blends the generated appearance into the original T1 image. Slice-wise outputs can then be stacked into a 3D NIfTI volume, with a synthetic lesion pseudo-label derived from image differences.

> This repository contains source code only. It does not include medical images, manual annotations, trained weights, training logs, or generated results.

## 1. Method Overview

### 1.1 2.5D Input

For a center slice `k`, the model reads the previous, current, and next slices and appends the white-matter prior of the current slice:

```text
A_k = [X_(k-1), X_k, X_(k+1), P_A]
B_k = [Y_(k-1), Y_k, Y_(k+1), P_B]
```

Training must therefore use:

```text
--input_nc 4 --output_nc 4
```

At a volume boundary, the data loader repeats the current slice when a preceding or following slice is unavailable.

### 1.2 Network Components

- `G_M`: an attention-gated encoder-decoder that receives the four-channel lesion-free input and a 64-dimensional random vector, then predicts lesion masks for the previous, current, and next slices.
- `G_A`: a mask-conditioned ResNet-9 generator. Its residual blocks use SPADE modulation to synthesize lesion appearance.
- `G_B`: a restoration generator that maps real or synthetic MS images back to the lesion-free domain using a residual output.
- `D_A`: a PatchGAN discriminator for real and synthetic MS images. Its adversarial loss is weighted inside the lesion mask.
- `D_B`: a standard PatchGAN discriminator for real lesion-free and restored images.
- `D_Mask`: a dual-head mask discriminator that receives `[white-matter prior, lesion mask]` and uses positional encoding, Transformer-based feature mixing, a spatial head, and a global head.

### 1.3 Anatomical Constraint and Blending

The generated mask is first constrained by the white-matter prior:

```text
M_tilde = M_k * Erode_5x5(P_A)
```

The constrained mask is smoothed with a `7 x 7` Gaussian kernel (`sigma = 2`), multiplied by `1.5`, and clipped to `[0, 1]` to obtain the blending weight `alpha`:

```text
B_hat = (1 - alpha) * X + alpha * B_raw
```

The generator does not modify the white-matter prior. The fourth input channel is copied to the fourth output channel.

### 1.4 Active Training Objectives

The current implementation uses the following objectives:

- image adversarial losses;
- bidirectional cycle-consistency losses for domains A and B;
- reconstruction gradient loss;
- consistency outside the lesion region;
- background anatomy preservation loss;
- dual-head mask GAN and feature-matching losses;
- mask-area upper-bound and collapse-rescue losses;
- synthetic-to-real lesion contrast matching;
- mask boundary-scatter regularization;
- inter-slice 3D mask-consistency loss;
- total-variation losses for reconstructed images and lesion regions.

Shape-cleaning, binarization, island, spatial-center, and identity losses that are explicitly multiplied by zero in the source code are not part of the active objective.

## 2. Repository Structure

```text
.
|-- data/
|   |-- mri_25d_dataset.py       # 2.5D MRI, prior, and mask loading
|   `-- base_dataset.py
|-- models/
|   |-- cycle_gan_model.py       # Main training flow and losses
|   |-- networks.py              # G_M, SPADE-ResNet, D_Mask, and others
|   `-- base_model.py
|-- options/                     # Training and test CLI options
|-- util/                        # Visualization, HTML, and image-pool utilities
|-- scripts/                     # Upstream CycleGAN/pix2pix helper scripts
|-- preprocess.py                # Convert training NIfTI volumes into slices
|-- preprocess_mask.py           # Convert real lesion labels into slices
|-- Fast.py                      # Extract white-matter priors
|-- preprocess2.py               # Convert test NIfTI volumes into slices
|-- process_3d_results.py        # Stack slices and derive difference pseudo-labels
|-- analyze.py                   # Real/synthetic mask morphology statistics
|-- p90.py                       # Real lesion-area distribution statistics
|-- train.py
|-- test.py
`-- requirements.txt
```

## 3. Installation

Linux, Python 3.10 or 3.11, and an NVIDIA GPU with CUDA support are recommended.

```bash
git clone <YOUR_REPOSITORY_URL>
cd <YOUR_REPOSITORY_NAME>

conda create -n ms-lesion-cyclegan python=3.11 -y
conda activate ms-lesion-cyclegan

pip install -r requirements.txt
```

The medical-image preprocessing and 3D output scripts additionally require:

```bash
pip install SimpleITK nibabel opencv-python scipy
```

The provided `requirements.txt` targets PyTorch 2.4.0 with CUDA 12.1. If your CUDA environment differs, install the appropriate PyTorch build from the [official PyTorch installation page](https://pytorch.org/get-started/locally/) before installing the remaining dependencies.

## 4. Data Preparation

### 4.1 Domains

- Domain A: lesion-free T1-weighted MRI.
- Domain B: real MS T1-weighted MRI.
- `B_mask`: manual lesion labels corresponding to domain B.
- `A_prior` and `B_prior`: binary white-matter priors spatially aligned with their MRI slices.

Training is unpaired. `Mri25dDataset` reads domain-A slices sequentially and randomly samples domain-B slices.

### 4.2 Directory Layout

```text
datasets/ms_lesion/
|-- trainA/
|-- trainA_prior/
|-- trainB/
|-- trainB_prior/
|-- trainB_mask/
|-- testA/
|-- testA_prior/
|-- testB/
|-- testB_prior/
`-- testB_mask/
```

Training requires at least the five `train*` directories. Testing with `--model cycle_gan --dataset_mode mri_25d` should also provide the corresponding `test*` directories.

### 4.3 File Naming

Every slice filename must contain a three-digit `_sliceNNN` suffix:

```text
OASIS0001_slice000.png
OASIS0001_slice001.png
OASIS0001_slice002.png
```

The MRI, white-matter prior, and lesion label for the same slice must have exactly the same filename. For example:

```text
trainB/training03_01_mprage_pp_slice104.png
trainB_prior/training03_01_mprage_pp_slice104.png
trainB_mask/training03_01_mprage_pp_slice104.png
```

All images and masks should be `256 x 256` PNG files. MRI slices must be 8-bit grayscale images; priors and lesion labels must be binary masks.

### 4.4 Converting NIfTI Volumes into Training Slices

Place lesion-free and real MS NIfTI images under a local `raw_nii/` directory and place real lesion labels under `raw_nii/mask/`. Update the path settings at the top of `preprocess.py` before running:

```bash
python preprocess.py
```

The script performs the following operations:

1. clips intensities to the 1st-99th percentile range and normalizes them to 8-bit;
2. determines a common crop center from the nonzero brain region;
3. center-crops or zero-pads each slice to `256 x 256`;
4. exports PNG slices with `_sliceNNN` filenames;
5. exports spatially matched lesion masks for domain B.

Next, update `base_path` in `Fast.py` and generate the white-matter priors:

```bash
python Fast.py
```

`Fast.py` approximates the T1 white-matter region using the 65th-97th percentile range of intracranial intensities. This is a heuristic method; inspect the resulting priors manually before running a formal experiment.

## 5. Training

The following command matches the current four-channel, ResNet-9, `256 x 256` configuration:

```bash
python train.py \
  --dataroot ./datasets/ms_lesion \
  --name ms_lesion_v23_base \
  --model cycle_gan \
  --dataset_mode mri_25d \
  --direction AtoB \
  --input_nc 4 \
  --output_nc 4 \
  --netG resnet_9blocks \
  --netD basic \
  --norm instance \
  --load_size 256 \
  --crop_size 256 \
  --preprocess none \
  --batch_size 8 \
  --num_threads 4 \
  --n_epochs 100 \
  --n_epochs_decay 20 \
  --lr 0.0002 \
  --gan_mode lsgan \
  --no_flip \
  --no_dropout \
  --save_epoch_freq 5 \
  --checkpoints_dir ./check
```

Weights, options, and HTML previews are saved under:

```text
check/ms_lesion_v23_base/
```

If GPU memory is insufficient, reduce `--batch_size 8` to `4`, `2`, or `1`.

### 5.1 Resuming Training

```bash
python train.py \
  --dataroot ./datasets/ms_lesion \
  --name ms_lesion_v23_base \
  --model cycle_gan \
  --dataset_mode mri_25d \
  --input_nc 4 \
  --output_nc 4 \
  --netG resnet_9blocks \
  --preprocess none \
  --load_size 256 \
  --crop_size 256 \
  --batch_size 8 \
  --no_flip \
  --no_dropout \
  --checkpoints_dir ./check \
  --continue_train \
  --epoch latest \
  --epoch_count 40
```

Set `--epoch_count` to the epoch number that should be displayed next.

## 6. Inference

First, use `preprocess2.py` to convert new NIfTI volumes into test PNG slices. Before running it, update `source_dir`, `CUT_AXIS`, and the output paths at the top of the script. The slicing orientation must match the training data.

Then prepare `testA_prior/`. The complete CycleGAN test pipeline also expects `testB/`, `testB_prior/`, and `testB_mask/`.

```bash
python test.py \
  --dataroot ./datasets/ms_lesion \
  --name ms_lesion_v23_base \
  --model cycle_gan \
  --dataset_mode mri_25d \
  --direction AtoB \
  --input_nc 4 \
  --output_nc 4 \
  --netG resnet_9blocks \
  --norm instance \
  --preprocess none \
  --load_size 256 \
  --crop_size 256 \
  --checkpoints_dir ./check \
  --results_dir ./results \
  --epoch latest \
  --phase test \
  --num_test 100000 \
  --no_dropout \
  --eval
```

Slice-wise outputs are saved by default under:

```text
results/ms_lesion_v23_base/test_latest/images/
```

Common outputs include:

- `*_real_A_vis.png`: lesion-free center slice;
- `*_gen_mask_pure.png`: generated lesion mask for the center slice;
- `*_gen_mask_vis.png`: overlay of the white-matter prior and generated mask;
- `*_fake_B_vis.png`: synthetic MS lesion image;
- `*_rec_A_vis.png`: A-to-B-to-A reconstruction;
- `*_fake_A_vis.png`: restored version of a real MS image;
- `*_rec_B_vis.png`: B-to-A-to-B reconstruction.

## 7. 3D Volumes and Pseudo-Labels

`process_3d_results.py` groups slices by subject prefix, stacks `real_A_vis` and `fake_B_vis` in filename order, and computes:

```text
M_pseudo = abs(Fake_B - Real_A) > 15
```

Update `INPUT_DIR`, `OUTPUT_DIR`, and `DIFF_THRESHOLD` at the top of the script before running:

```bash
python process_3d_results.py
```

Outputs:

```text
<subject>_3D_Real_A.nii.gz
<subject>_3D_Fake_B.nii.gz
<subject>_3D_Fake_Mask.nii.gz
```

### Important Limitation

The current script directly stacks PNG files and writes an identity affine. The output therefore represents a volume in **slice-index space** and does not automatically restore the orientation, spacing, origin, or physical coordinates of the original NIfTI image. For quantitative medical analysis or overlay with the original labels, reconstruct the NIfTI output using metadata from the source image.

The difference threshold of 15 produces a pseudo-label, not a manual annotation. Inspect the model's direct `gen_mask_pure` output as well, and apply connected-component, volume, and anatomical-location quality control.

## 8. Mask Quality Analysis

Measure the area distribution of real lesions:

```bash
python p90.py
```

Compare the area, connected components, and morphology of real and generated masks:

```bash
python analyze.py \
  --real-dir ./datasets/ms_lesion/trainB_mask \
  --fake-dir ./results/ms_lesion_v23_base/test_latest/images \
  --out mask_shape_stats.csv
```

Run `python analyze.py --help` for the available arguments.

## 9. Data and Reproducibility Notes

- Do not commit patient images, manual labels, or patient-identifying information to a public repository.
- Domains A and B do not need to be paired, but their orientation, crop region, pixel dimensions, and intensity processing should be as consistent as possible.
- MRI images, white-matter priors, and labels must receive identical spatial transformations.
- Never use bilinear or bicubic interpolation for masks. The code uses nearest-neighbor interpolation.
- Create subject-level training, validation, and test splits before slicing to prevent slices from the same subject leaking across subsets.
- `Fast.py`, `preprocess.py`, `preprocess_mask.py`, `preprocess2.py`, and `process_3d_results.py` contain local path settings that must be updated by the user.
- This project is intended for research use and is not clinical diagnostic software.

## 10. Acknowledgements

This project is derived from the official [pytorch-CycleGAN-and-pix2pix](https://github.com/junyanz/pytorch-CycleGAN-and-pix2pix) repository and incorporates SPADE-style spatial conditioning in the generator.

If you use this project, please cite both CycleGAN and SPADE:

```bibtex
@inproceedings{zhu2017unpaired,
  title={Unpaired Image-to-Image Translation Using Cycle-Consistent Adversarial Networks},
  author={Zhu, Jun-Yan and Park, Taesung and Isola, Phillip and Efros, Alexei A.},
  booktitle={Proceedings of the IEEE International Conference on Computer Vision},
  year={2017}
}

@inproceedings{park2019semantic,
  title={Semantic Image Synthesis with Spatially-Adaptive Normalization},
  author={Park, Taesung and Liu, Ming-Yu and Wang, Ting-Chun and Zhu, Jun-Yan},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition},
  year={2019}
}
```

## 11. License

This project follows the license of the upstream repository. See [LICENSE](LICENSE) for details.

