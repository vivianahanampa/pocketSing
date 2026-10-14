# Dataset Preparation Instructions for Pose-Based ISLR

This repository supports the training and evaluation of pose-based sign language recognition models, including SignERT and related variants.

## 🔗 Step 1: Download Official Video Datasets

Please download the raw video datasets from their original sources. This repository does **not** host or redistribute video data. You must agree to the licenses or usage terms of each dataset individually.

- **WLASL (Word-Level American Sign Language)**  
  [https://github.com/dxli94/WLASL](https://github.com/dxli94/WLASL)

- **MS-ASL (Microsoft American Sign Language)**  
  [https://www.microsoft.com/en-us/research/project/ms-asl/](https://www.microsoft.com/en-us/research/project/ms-asl/)

- **ASL-Citizen (Community-Sourced Dataset)**  
  [https://www.microsoft.com/en-us/research/project/asl-citizen/](https://www.microsoft.com/en-us/research/project/asl-citizen/)

- **DGI-PUCP30 (Peruvian Sign Language)**  
  [https://datos.pucp.edu.pe/dataset.xhtml?persistentId=hdl:20.500.12534/OJYYYS](https://datos.pucp.edu.pe/dataset.xhtml?persistentId=hdl:20.500.12534/OJYYYS)

- **LSA64 (Argentinian Sign Language)**  
  [https://facundoq.github.io/datasets/lsa64/](https://facundoq.github.io/datasets/lsa64/)

## 🔍 Step 2: Extract 2D Keypoints with HRNet (MMPose)

Once downloaded, process the video files using **HRNet** from the [MMPose](https://github.com/open-mmlab/mmpose) toolbox to extract 2D pose keypoints.

Recommended configuration:
- Detector: YOLOv3 or Ground Truth Boxes
- Pose Estimator: HRNet (WholeBody or Body+Hands+Face variant)
- Frame rate: 25–30 fps
- Output format: JSON or HDF5 (one pose array per frame)

## 📌 Step 3: Select Keypoints According to `points_96.csv`

After extracting all keypoints (typically 133 or more per frame), use the `points_96.csv` file included in this repository to select a standardized subset of 96 landmarks (body, hands, face) used by our models.

## 📂 Example Output Structure
```
data/
├── WLASL100_96-Train.hdf5
├── WLASL100_96-Val.hdf5
└── WLASL100_96-Test.hdf5
```

## 🧪 Training Ready

Once your data is prepared in this format, you can proceed to train SignERT or other models using the provided configuration files and training scripts.

If you encounter any issues with keypoint alignment, video decoding, or augmentation, please refer to the `notebooks/` or `scripts/` folders for examples and diagnostic tools.
