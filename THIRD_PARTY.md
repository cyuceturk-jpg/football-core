# Third-party notices

football-core is licensed under Apache-2.0 (see LICENSE). It depends on the following
software; each is used under its own licence. Versions are the ones pinned or tested
(12.12.2026).

| Component | Licence | Use |
|---|---|---|
| RF-DETR 1.12.1 (code and Nano/Small/Medium/Large COCO weights) | Apache-2.0 | player and ball detection |
| trackers 2.7.0 | Apache-2.0 | BoT-SORT tracking |
| supervision 0.32.3 | MIT | detection data structures |
| PyTorch 2.15.0, torchvision 0.29.2 | BSD-3-Clause (and others, see package) | model inference |
| OpenCV (opencv-python) 5.1 | Apache-2.0 (wheel bundles FFmpeg, see below) | drawing, pitch mask, homography |
| PyAV 19.0.2 | BSD-3-Clause (wheel bundles FFmpeg, see below) | video reading and writing |
| NumPy, SciPy | BSD-3-Clause | numerics |
| PyArrow, PyYAML, psutil | Apache-2.0 / MIT / BSD-3-Clause | storage, config, memory monitor |

## FFmpeg inside the binary wheels

PyAV and OpenCV wheels bundle FFmpeg, which may include libx264 (GPL). football-core does not
distribute any wheel or binary: you install them from PyPI, under their own terms. Only the
source code here (Apache-2.0) is distributed. If you redistribute a build, check the licence of
the FFmpeg inside your wheels.

## Design reference

`src/futbol/team.py` follows the fit/predict structure of `TeamClassifier` in Roboflow
`sports` (MIT, Copyright (c) 2024 Roboflow, https://github.com/roboflow/sports). No code was
copied; it uses torso colour features and a numpy k-means instead of SigLIP/UMAP.

## Not included

Ultralytics YOLO (AGPL-3.0) and RF-DETR XLarge/2XLarge (Platform Model License) are not used.
Fine-tuned weights and training data are not distributed with this repository.
The COCO-pretrained weights are widely used commercially, but their training-data terms are not
fully settled; check them for your own use.
