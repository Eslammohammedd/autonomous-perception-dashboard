# Dataset Acquisition & Split Policy — KITTI 2D Object Detection (4-Class Subset)

## Official Metadata
- **Dataset:** KITTI 2D Object Detection (Ultralytics `kitti.yaml` / `kitti.zip`)
- **Original Provider:** Karlsruhe Institute of Technology (KIT) & Toyota Technological Institute at Chicago
- **Official URL:** https://www.cvlibs.net/datasets/kitti/eval_object.php?obj_benchmark=2d
- **License:** CC BY-NC-SA 3.0 (non-commercial research and educational use)
- **Target Classes (4):** `0 = car`, `1 = truck`, `2 = pedestrian`, `3 = cyclist` (tram/misc excluded)

## Scene-Clustered Split Counts (6,354 Clean Images)
- **Training:** 4,447 images (22,331 boxes)
- **Validation:** 955 images (5,730 boxes)
- **Held-Out Test:** 952 images (5,439 boxes)

## Acquisition
Raw KITTI archives are not committed to GitHub. Download via Ultralytics (`kitti.yaml`) or the official KITTI portal into a local `data/` directory ignored by Git, then validate annotations with `src/data_validation.py`.

## Known Limitations
- Scene clustering reduces near-duplicate frames across splits (max cross-split cosine similarity <= 0.9849), though complete driving-sequence independence is not claimed without official sequence IDs.
- Tracking benchmarks (`102.61 FPS` detection / `39.60 FPS` with DeepSORT on NVIDIA L4) measure runtime throughput only; MOTA/IDF1 are not reported due to lack of ground-truth tracking IDs.
