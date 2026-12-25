# A fairness evaluation of pose detectors for pedestrian attention

Course project for the Deep Learning class at Centro de Informática, Universidade Federal de Pernambuco
(2024), by Maria Eduarda Mota and Maria Luísa Lima.

Detecting whether a pedestrian is looking at the car helps an autonomous vehicle judge how likely they are
to step in front of it. This project takes the eye-contact detector of
[Belkada et al. (2021)](https://arxiv.org/abs/2112.04212), which works on body keypoints, and asks:

1. Does it perform equally well across **gender** and **age** groups on the
   [JAAD](https://github.com/ykotseruba/JAAD) dataset?
2. Does training with darkened images (simulated night) change that?
3. How does the choice of **pose detector** (OpenPifPaf, HRNet, ViTPose) affect it?

The full write-up is in [report/fairness_evaluation_report.pdf](report/fairness_evaluation_report.pdf).
Read [Known issues](#known-issues) before relying on the numbers.

## Repository layout

```
report/            final report (PDF)
results/           per-group counts behind Tables I and II, and the statistical tests
notebooks/         statistical tests, error rates by group, dataset exploration
data/full/         ground truth and splits built from all JAAD frames
data/reduced/      70,000-frame subset used in the augmentation experiments
pose_estimation/   scripts to run HRNet/ViTPose on JAAD and convert their output
looking/           eye-contact detector: data preparation, training and evaluation
```

`looking/` is a modified copy of [vita-epfl/looking](https://github.com/vita-epfl/looking); its original
documentation is in [looking/README.md](looking/README.md). The main additions are the age and gender
labels carried through the data, `evaluate_with_ann` (correct and incorrect predictions per group), and the
low-light augmentation.

| File in `results/` | Contents |
| --- | --- |
| `jaad_full_baseline.csv` | baseline on the full test split (Table I is iteration 0) |
| `jaad_reduced_augmented.csv` | reduced data, trained with augmentation (Table II uses iteration 9) |
| `jaad_reduced_no_augmentation.csv` | reduced data, no augmentation; only iteration 9 survives, recovered from the notebook |
| `statistical_tests.xlsx` | chi-square tests and odds ratios |

Group codes follow JAAD: gender 1 = female, 2 = male; age 0 = child, 1 = young, 2 = adult, 3 = senior.
Group 0 of gender is "not annotated".

## Extracted poses

The HRNet and ViTPose predictions for JAAD (MMPose format, one JSON per frame) are attached to the
[course-submission-2024 release](https://github.com/MEBM1/projeto_final_deep/releases/tag/course-submission-2024):

| Archive | Frames |
| --- | --- |
| `jaad_poses_hrnet.tar.gz` | 10,478 |
| `jaad_poses_vitpose.tar.gz` | 10,158 |
| `jaad_poses_vitpose_reduced.tar.gz` | 926 |

## Running the code

Developed on Python 3.8 with PyTorch and OpenPifPaf 0.13.

```bash
pip install torch torchvision "openpifpaf==0.13.11" pandas seaborn scikit-learn scikit-image opencv-python tqdm
```

1. **Images and annotations.** Follow the [JAAD instructions](https://github.com/ykotseruba/JAAD) and put
   the clone, with its extracted `images` folder, in `data/JAAD`.
2. **OpenPifPaf poses.** Download the ones
   [precomputed by the paper's authors](https://drive.google.com/file/d/1zUAUALzhOuaaqYcogZdmpq6jTqSst6eL/view)
   into `data/`.
3. **Crops.** `looking/create_data` has the scripts that match poses to pedestrians and write the crops and
   keypoints to `data/jaad_crops`. The paths are set at the top of each script.
4. **Train and evaluate**, from the `looking` folder:

   ```bash
   python train.py --file config_jaad.ini
   python evaluate.py --file config_jaad.ini
   ```

   The splits in `data/reduced` include age and gender, which these commands need. Those in `data/full` do
   not; regenerate them with `split_jaad_with_attributes.py`. Crop file names depend on the run that created
   them, so the split files must come from the same run as the crops.

To extract poses with another detector, install [MMPose](https://github.com/open-mmlab/mmpose) 1.3.2 and
MMDetection, then run `pose_estimation/run_mmpose_on_jaad.py --save-predictions` followed by
`pose_estimation/convert_mmpose_to_openpifpaf.py`.

Model weights are not included.

## Known issues

Found while reviewing the code in 2026, after the report was written. The experiments were not rerun.

- **Augmented samples were stored incorrectly.** `process_augmented_image` in
  `looking/utils/predictor.py` returns the boxes and keypoints of the darkened images in the wrong format, so
  the augmentation results are not reliable. The code here is left as it was used.
- **Boxes from HRNet and ViTPose were converted incorrectly.** The original conversion script kept MMPose's
  corner coordinates where the pipeline expects width and height. In a sample of the released poses, only 1%
  of pedestrians would then pass the matching threshold (IoU ≥ 0.3), versus 99% with the right format. The
  script is fixed here, but the detector comparison should be redone.
- **The reduced subset uses its own random split.** Its training videos include 90 of the 118 test videos of
  the full split, so a model trained on one must not be evaluated on the other.
- **Frames are not independent.** The chi-square tests count each frame as an observation, although many
  frames show the same pedestrian. This overstates significance.

The fairness conclusions should therefore be read as preliminary.

## History

The [`course-submission-2024`](https://github.com/MEBM1/projeto_final_deep/tree/course-submission-2024) tag keeps
the repository exactly as submitted, including the full copy of MMPose 1.3.2 that was removed in the
reorganization.

## Credits

- Eye-contact detector: [vita-epfl/looking](https://github.com/vita-epfl/looking), by Belkada, Bertoni,
  Caristan, Mordan and Alahi. That repository declares no license, so none is granted here for `looking/`.
- `pose_estimation/run_mmpose_on_jaad.py` is adapted from [MMPose](https://github.com/open-mmlab/mmpose)
  (Apache 2.0, see `pose_estimation/LICENSE`); the ViTPose configuration is from
  [ViTPose](https://github.com/ViTAE-Transformer/ViTPose).
- Dataset: [JAAD](https://github.com/ykotseruba/JAAD), by Kotseruba, Rasouli and Tsotsos.
