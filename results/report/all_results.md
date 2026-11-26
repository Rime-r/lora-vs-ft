# All results

Mean ± standard deviation over seeds. Accuracy or mAP: top-1 accuracy (classification) or mAP@[.5:.95] on VOC 2007 (detection). Macro-F1 or mAP@0.5: the second metric of each task. Forgetting, in points: drop in ImageNetV2 top-1 accuracy (classification) or COCO val2017 mAP@[.5:.95] (detection), with the original heads put back.

## Main results

| Task | Model | Dataset | Data (%) | Method | LoRA rank | Accuracy or mAP (%) | Macro-F1 or mAP@0.5 (%) | Forgetting (pts) | Forgetting, BN stats restored (pts) | Trainable (%) | Peak memory (GB) | Time per epoch (s) | Training time per run (min) | Seeds |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Classification | ResNet-50 | Cats vs dogs (Oxford Pets) | 1 | Linear probe | – | 99.05 ± 0.44 | 98.90 ± 0.51 | 0.01 ± 0.01 | – | 0.02 | 0.83 | – | 0.77 | 3 |
| Classification | ResNet-50 | Cats vs dogs (Oxford Pets) | 1 | LoRA | 16 | 98.58 ± 0.52 | 98.37 ± 0.60 | 16.79 ± 7.11 | – | 5.02 | 2.58 | 0.24 | 5.90 | 3 |
| Classification | ResNet-50 | Cats vs dogs (Oxford Pets) | 1 | Full fine-tuning | – | 92.80 ± 3.34 | 91.24 ± 4.59 | 25.41 ± 9.49 | 54.87 ± 22.06 | 100.00 | 1.83 | 0.23 | 5.21 | 3 |
| Classification | ResNet-50 | Cats vs dogs (Oxford Pets) | 100 | Linear probe | – | 99.86 ± 0.03 | 99.84 ± 0.03 | 0.01 ± 0.01 | – | 0.02 | 0.83 | – | 0.78 | 3 |
| Classification | ResNet-50 | Cats vs dogs (Oxford Pets) | 100 | LoRA | 16 | 99.77 ± 0.21 | 99.74 ± 0.24 | 20.63 ± 5.59 | – | 5.02 | 4.43 | 7.73 | 3.16 | 3 |
| Classification | ResNet-50 | Cats vs dogs (Oxford Pets) | 100 | Full fine-tuning | – | 99.43 ± 0.11 | 99.35 ± 0.13 | 23.83 ± 8.24 | 62.13 ± 10.76 | 100.00 | 3.30 | 6.34 | 2.60 | 3 |
| Classification | ResNet-50 | EuroSAT | 1 | Linear probe | – | 87.14 ± 0.80 | 86.45 ± 0.73 | 0.00 ± 0.00 | – | 0.09 | 0.83 | – | 0.79 | 3 |
| Classification | ResNet-50 | EuroSAT | 1 | LoRA | 16 | 88.55 ± 0.91 | 88.25 ± 0.89 | 39.96 ± 1.30 | – | 5.09 | 4.43 | 0.58 | 8.61 | 3 |
| Classification | ResNet-50 | EuroSAT | 1 | Full fine-tuning | – | 87.89 ± 0.98 | 87.48 ± 1.06 | 63.35 ± 0.77 | 66.72 ± 1.86 | 100.00 | 3.30 | 0.53 | 5.62 | 3 |
| Classification | ResNet-50 | EuroSAT | 100 | Linear probe | – | 96.04 ± 0.09 | 95.85 ± 0.09 | 0.01 ± 0.01 | – | 0.09 | 0.83 | – | 1.09 | 3 |
| Classification | ResNet-50 | EuroSAT | 100 | LoRA | 16 | 98.43 ± 0.04 | 98.36 ± 0.04 | 52.94 ± 4.25 | – | 5.09 | 4.43 | 42.12 | 7.75 | 3 |
| Classification | ResNet-50 | EuroSAT | 100 | Full fine-tuning | – | 98.44 ± 0.18 | 98.39 ± 0.18 | 67.43 ± 0.21 | 68.69 ± 0.06 | 100.00 | 3.30 | 32.51 | 5.94 | 3 |
| Classification | ResNet-50 | Flowers-102 | 100 | Linear probe | – | 82.39 ± 0.28 | 81.45 ± 0.31 | -0.01 ± 0.01 | – | 0.88 | 0.83 | – | 0.64 | 3 |
| Classification | ResNet-50 | Flowers-102 | 100 | LoRA | 16 | 89.54 ± 0.21 | 89.14 ± 0.14 | 36.35 ± 2.57 | – | 5.84 | 4.43 | 2.93 | 2.81 | 3 |
| Classification | ResNet-50 | Flowers-102 | 100 | Full fine-tuning | – | 90.45 ± 0.80 | 90.06 ± 0.56 | 34.49 ± 0.46 | 63.90 ± 0.78 | 100.00 | 3.30 | 2.44 | 2.20 | 3 |
| Classification | ViT-B/16 | Cats vs dogs (Oxford Pets) | 1 | Linear probe | – | 98.62 ± 1.01 | 98.43 ± 1.15 | 0.00 ± 0.00 | – | 0.00 | 0.70 | – | 0.67 | 3 |
| Classification | ViT-B/16 | Cats vs dogs (Oxford Pets) | 1 | LoRA | 16 | 99.37 ± 0.07 | 99.28 ± 0.08 | 0.66 ± 0.48 | – | 1.03 | 2.33 | 0.24 | 6.72 | 3 |
| Classification | ViT-B/16 | Cats vs dogs (Oxford Pets) | 1 | Full fine-tuning | – | 98.62 ± 0.48 | 98.40 ± 0.56 | 7.00 ± 3.04 | – | 100.00 | 3.66 | 0.26 | 6.11 | 3 |
| Classification | ViT-B/16 | Cats vs dogs (Oxford Pets) | 100 | Linear probe | – | 99.87 ± 0.07 | 99.85 ± 0.08 | 0.03 ± 0.05 | – | 0.00 | 0.70 | – | 0.76 | 3 |
| Classification | ViT-B/16 | Cats vs dogs (Oxford Pets) | 100 | LoRA | 16 | 99.93 ± 0.06 | 99.92 ± 0.06 | 0.90 ± 0.46 | – | 1.03 | 4.25 | 9.17 | 3.62 | 3 |
| Classification | ViT-B/16 | Cats vs dogs (Oxford Pets) | 100 | Full fine-tuning | – | 99.90 ± 0.02 | 99.89 ± 0.02 | 5.43 ± 0.23 | – | 100.00 | 5.90 | 10.99 | 4.17 | 3 |
| Classification | ViT-B/16 | EuroSAT | 1 | Linear probe | – | 88.17 ± 0.64 | 87.54 ± 0.72 | 0.00 ± 0.00 | – | 0.01 | 0.70 | – | 0.77 | 3 |
| Classification | ViT-B/16 | EuroSAT | 1 | LoRA | 16 | 93.28 ± 0.73 | 93.01 ± 0.71 | 1.15 ± 0.22 | – | 1.04 | 4.25 | 0.64 | 10.46 | 3 |
| Classification | ViT-B/16 | EuroSAT | 1 | Full fine-tuning | – | 92.70 ± 0.39 | 92.44 ± 0.44 | 2.25 ± 0.42 | – | 100.00 | 5.90 | 0.74 | 9.55 | 3 |
| Classification | ViT-B/16 | EuroSAT | 100 | Linear probe | – | 97.02 ± 0.03 | 96.88 ± 0.04 | 0.03 ± 0.05 | – | 0.01 | 0.70 | – | 1.46 | 3 |
| Classification | ViT-B/16 | EuroSAT | 100 | LoRA | 16 | 98.99 ± 0.06 | 98.94 ± 0.06 | 2.31 ± 0.26 | – | 1.04 | 4.25 | 52.24 | 9.56 | 3 |
| Classification | ViT-B/16 | EuroSAT | 100 | Full fine-tuning | – | 98.98 ± 0.05 | 98.93 ± 0.05 | 3.52 ± 0.14 | – | 100.00 | 5.90 | 62.82 | 11.19 | 3 |
| Classification | ViT-B/16 | Flowers-102 | 100 | Linear probe | – | 99.06 ± 0.04 | 98.91 ± 0.10 | 0.08 ± 0.00 | – | 0.09 | 0.70 | – | 0.63 | 3 |
| Classification | ViT-B/16 | Flowers-102 | 100 | LoRA | 16 | 99.26 ± 0.17 | 99.14 ± 0.26 | 1.72 ± 0.14 | – | 1.12 | 4.25 | 3.18 | 2.77 | 3 |
| Classification | ViT-B/16 | Flowers-102 | 100 | Full fine-tuning | – | 98.83 ± 0.20 | 98.77 ± 0.17 | 11.74 ± 0.91 | – | 100.00 | 5.90 | 3.76 | 3.01 | 3 |
| Detection | RT-DETR-R18 | Pascal VOC 2007 | 10 | Head only | – | 68.94 ± 0.25 | 88.41 ± 0.32 | -0.00 ± 0.000403674 | – | 0.13 | 9.73 | 9.87 | 7.03 | 3 |
| Detection | RT-DETR-R18 | Pascal VOC 2007 | 10 | LoRA | 16 | 67.91 ± 0.64 | 87.38 ± 0.41 | 4.64 ± 0.60 | – | 2.58 | 10.56 | 14.61 | 10.10 | 3 |
| Detection | RT-DETR-R18 | Pascal VOC 2007 | 10 | Full fine-tuning | – | 64.49 ± 0.40 | 85.27 ± 0.26 | 14.94 ± 0.55 | – | 100.00 | 11.57 | 15.28 | 10.31 | 3 |
| Detection | RT-DETR-R18 | Pascal VOC 2007 | 100 | Head only | – | 69.77 ± 0.30 | 89.21 ± 0.35 | -0.01 ± 0.00 | – | 0.13 | 9.73 | 86.83 | 18.41 | 3 |
| Detection | RT-DETR-R18 | Pascal VOC 2007 | 100 | LoRA | 16 | 71.14 ± 0.28 | 89.12 ± 0.03 | 7.98 ± 1.10 | – | 2.58 | 10.56 | 123.51 | 25.81 | 3 |
| Detection | RT-DETR-R18 | Pascal VOC 2007 | 100 | Full fine-tuning | – | 70.14 ± 0.35 | 89.38 ± 0.36 | 15.32 ± 0.85 | – | 100.00 | 11.57 | 169.00 | 35.21 | 3 |

## Rank sweeps

| Task | Model | Dataset | Data (%) | LoRA rank | Accuracy or mAP (%) | Forgetting (pts) | Trainable (%) | Peak memory (GB) | Time per epoch (s) | Training time per run (min) | Seeds |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Classification | ViT-B/16 | Flowers-102 | 100 | 1 | 99.20 ± 0.03 | 1.12 ± 0.27 | 0.16 | 4.23 | 3.11 | 2.59 | 3 |
| Classification | ViT-B/16 | Flowers-102 | 100 | 4 | 99.10 ± 0.13 | 1.23 ± 0.13 | 0.35 | 4.23 | 3.16 | 2.63 | 3 |
| Classification | ViT-B/16 | Flowers-102 | 100 | 16 | 99.25 ± 0.13 | 1.77 ± 0.33 | 1.12 | 4.25 | 3.18 | 2.65 | 3 |
| Classification | ViT-B/16 | Flowers-102 | 100 | 64 | 99.04 ± 0.11 | 2.67 ± 0.26 | 4.21 | 4.32 | 3.16 | 2.63 | 3 |
| Detection | RT-DETR-R18 | Pascal VOC 2007 | 10 | 1 | 69.02 ± 0.39 | 2.41 ± 0.12 | 0.28 | 10.56 | 13.16 | 9.06 | 2 |
| Detection | RT-DETR-R18 | Pascal VOC 2007 | 10 | 4 | 68.65 ± 0.04 | 4.20 ± 0.81 | 0.74 | 10.56 | 13.96 | 9.66 | 2 |
| Detection | RT-DETR-R18 | Pascal VOC 2007 | 10 | 16 | 67.86 ± 0.90 | 4.29 ± 0.16 | 2.58 | 10.56 | 15.04 | 10.42 | 2 |
| Detection | RT-DETR-R18 | Pascal VOC 2007 | 10 | 64 | 64.46 ± 0.13 | 12.66 ± 0.11 | 9.95 | 10.57 | 13.53 | 9.33 | 2 |

## LR tuning

| Task | Model | Dataset | Data (%) | Method | Learning rate | Validation accuracy or mAP (%) | Test accuracy or mAP (%) | Forgetting (pts) | Selected | Time per epoch (s) | Training time per run (min) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Classification | ResNet-50 | Cats vs dogs (Oxford Pets) | 1 | Linear probe | 0.001 | 96.20 | 96.24 | -0.03 |  | – | 1.20 |
| Classification | ResNet-50 | Cats vs dogs (Oxford Pets) | 1 | Linear probe | 0.003 | 97.83 | 97.19 | 0.02 |  | – | 0.96 |
| Classification | ResNet-50 | Cats vs dogs (Oxford Pets) | 1 | Linear probe | 0.01 | 98.73 | 97.90 | 0.00 |  | – | 1.01 |
| Classification | ResNet-50 | Cats vs dogs (Oxford Pets) | 1 | Linear probe | 0.03 | 99.28 | 98.56 | 0.02 | yes | – | 0.98 |
| Classification | ResNet-50 | Cats vs dogs (Oxford Pets) | 1 | LoRA | 0.0003 | 95.65 | 94.06 | 35.73 |  | 0.56 | 11.96 |
| Classification | ResNet-50 | Cats vs dogs (Oxford Pets) | 1 | LoRA | 0.001 | 98.19 | 96.70 | 30.96 |  | 0.65 | 13.74 |
| Classification | ResNet-50 | Cats vs dogs (Oxford Pets) | 1 | LoRA | 0.003 | 98.73 | 98.04 | 24.66 | yes | 0.70 | 14.32 |
| Classification | ResNet-50 | Cats vs dogs (Oxford Pets) | 1 | LoRA | 0.01 | 97.10 | 96.70 | 34.66 |  | 0.28 | 6.21 |
| Classification | ResNet-50 | Cats vs dogs (Oxford Pets) | 1 | Full fine-tuning | 3e-05 | 72.10 | 72.01 | 13.67 |  | 0.25 | 5.47 |
| Classification | ResNet-50 | Cats vs dogs (Oxford Pets) | 1 | Full fine-tuning | 0.0001 | 88.77 | 87.44 | 16.22 |  | 0.24 | 5.27 |
| Classification | ResNet-50 | Cats vs dogs (Oxford Pets) | 1 | Full fine-tuning | 0.0003 | 89.49 | 87.98 | 21.32 |  | 0.23 | 5.16 |
| Classification | ResNet-50 | Cats vs dogs (Oxford Pets) | 1 | Full fine-tuning | 0.001 | 91.30 | 90.54 | 29.72 | yes | 0.23 | 5.26 |
| Classification | ResNet-50 | Cats vs dogs (Oxford Pets) | 1 | Full fine-tuning | 0.003 | 87.14 | 85.80 | 48.45 |  | 0.22 | 5.14 |
| Classification | ResNet-50 | EuroSAT | 1 | Linear probe | 0.001 | 84.04 | 83.83 | 0.02 |  | – | 1.08 |
| Classification | ResNet-50 | EuroSAT | 1 | Linear probe | 0.003 | 86.52 | 86.56 | -0.02 |  | – | 0.75 |
| Classification | ResNet-50 | EuroSAT | 1 | Linear probe | 0.01 | 86.74 | 86.15 | 0.02 | yes | – | 0.70 |
| Classification | ResNet-50 | EuroSAT | 1 | Linear probe | 0.03 | 86.48 | 85.85 | 0.02 |  | – | 0.71 |
| Classification | ResNet-50 | EuroSAT | 1 | LoRA | 0.0003 | 87.67 | 86.63 | 46.13 |  | 0.64 | 8.68 |
| Classification | ResNet-50 | EuroSAT | 1 | LoRA | 0.001 | 89.59 | 88.28 | 32.27 | yes | 0.67 | 9.07 |
| Classification | ResNet-50 | EuroSAT | 1 | LoRA | 0.003 | 89.22 | 89.06 | 39.24 |  | 0.60 | 8.40 |
| Classification | ResNet-50 | EuroSAT | 1 | LoRA | 0.01 | 73.00 | 72.96 | 38.31 |  | 0.55 | 8.11 |
| Classification | ResNet-50 | EuroSAT | 1 | Full fine-tuning | 3e-05 | 52.52 | 52.52 | 62.73 |  | 0.62 | 6.85 |
| Classification | ResNet-50 | EuroSAT | 1 | Full fine-tuning | 0.0001 | 73.15 | 75.46 | 63.65 |  | 0.56 | 5.74 |
| Classification | ResNet-50 | EuroSAT | 1 | Full fine-tuning | 0.0003 | 87.52 | 87.69 | 58.59 |  | 0.53 | 5.66 |
| Classification | ResNet-50 | EuroSAT | 1 | Full fine-tuning | 0.001 | 88.30 | 88.20 | 65.89 | yes | 0.52 | 5.55 |
| Classification | ResNet-50 | EuroSAT | 1 | Full fine-tuning | 0.003 | 87.04 | 86.48 | 67.93 |  | 0.52 | 5.71 |
| Classification | ResNet-50 | Flowers-102 | 100 | Linear probe | 0.001 | 81.76 | 79.66 | 0.00 |  | – | 0.54 |
| Classification | ResNet-50 | Flowers-102 | 100 | Linear probe | 0.003 | 84.12 | 81.41 | -0.01 |  | – | 0.60 |
| Classification | ResNet-50 | Flowers-102 | 100 | Linear probe | 0.01 | 84.31 | 82.71 | -0.01 | yes | – | 0.60 |
| Classification | ResNet-50 | Flowers-102 | 100 | Linear probe | 0.03 | 84.31 | 82.40 | -0.02 |  | – | 0.76 |
| Classification | ResNet-50 | Flowers-102 | 100 | LoRA | 0.0003 | 89.22 | 84.75 | 32.30 |  | 3.02 | 3.37 |
| Classification | ResNet-50 | Flowers-102 | 100 | LoRA | 0.001 | 91.27 | 87.56 | 22.38 |  | 2.80 | 3.11 |
| Classification | ResNet-50 | Flowers-102 | 100 | LoRA | 0.003 | 91.67 | 88.60 | 18.74 |  | 2.86 | 2.50 |
| Classification | ResNet-50 | Flowers-102 | 100 | LoRA | 0.01 | 91.86 | 90.67 | 39.39 | yes | 2.83 | 2.58 |
| Classification | ResNet-50 | Flowers-102 | 100 | Full fine-tuning | 3e-05 | 16.18 | 15.73 | 14.82 |  | 2.51 | 2.24 |
| Classification | ResNet-50 | Flowers-102 | 100 | Full fine-tuning | 0.0001 | 65.29 | 63.46 | 17.48 |  | 2.44 | 2.19 |
| Classification | ResNet-50 | Flowers-102 | 100 | Full fine-tuning | 0.0003 | 88.43 | 85.15 | 28.37 |  | 2.42 | 2.19 |
| Classification | ResNet-50 | Flowers-102 | 100 | Full fine-tuning | 0.001 | 91.86 | 89.33 | 35.12 | yes | 2.29 | 2.07 |
| Classification | ResNet-50 | Flowers-102 | 100 | Full fine-tuning | 0.003 | 91.47 | 89.87 | 56.62 |  | 2.17 | 1.92 |
| Classification | ViT-B/16 | Cats vs dogs (Oxford Pets) | 1 | Linear probe | 0.001 | 96.74 | 96.38 | 0.00 |  | – | 0.94 |
| Classification | ViT-B/16 | Cats vs dogs (Oxford Pets) | 1 | Linear probe | 0.003 | 97.28 | 97.11 | 0.00 |  | – | 0.84 |
| Classification | ViT-B/16 | Cats vs dogs (Oxford Pets) | 1 | Linear probe | 0.01 | 97.46 | 97.52 | 0.06 | yes | – | 0.98 |
| Classification | ViT-B/16 | Cats vs dogs (Oxford Pets) | 1 | Linear probe | 0.03 | 97.46 | 97.77 | 0.00 |  | – | 1.02 |
| Classification | ViT-B/16 | Cats vs dogs (Oxford Pets) | 1 | LoRA | 0.0003 | 99.82 | 99.32 | 0.86 | yes | 0.54 | 13.03 |
| Classification | ViT-B/16 | Cats vs dogs (Oxford Pets) | 1 | LoRA | 0.001 | 99.82 | 99.45 | 1.08 |  | 0.45 | 10.86 |
| Classification | ViT-B/16 | Cats vs dogs (Oxford Pets) | 1 | LoRA | 0.003 | 99.82 | 99.43 | 3.90 |  | 0.37 | 8.47 |
| Classification | ViT-B/16 | Cats vs dogs (Oxford Pets) | 1 | LoRA | 0.01 | 99.46 | 99.54 | 3.48 |  | 0.47 | 11.17 |
| Classification | ViT-B/16 | Cats vs dogs (Oxford Pets) | 1 | Full fine-tuning | 3e-06 | 98.37 | 97.36 | 0.58 |  | 0.61 | 13.43 |
| Classification | ViT-B/16 | Cats vs dogs (Oxford Pets) | 1 | Full fine-tuning | 1e-05 | 98.73 | 98.20 | 1.71 |  | 0.57 | 12.23 |
| Classification | ViT-B/16 | Cats vs dogs (Oxford Pets) | 1 | Full fine-tuning | 3e-05 | 99.09 | 98.28 | 13.33 | yes | 0.55 | 11.87 |
| Classification | ViT-B/16 | Cats vs dogs (Oxford Pets) | 1 | Full fine-tuning | 0.0001 | 98.91 | 98.17 | 2.85 |  | 0.52 | 11.21 |
| Classification | ViT-B/16 | EuroSAT | 1 | Linear probe | 0.001 | 87.41 | 88.31 | 0.00 |  | – | 0.99 |
| Classification | ViT-B/16 | EuroSAT | 1 | Linear probe | 0.003 | 88.26 | 88.91 | 0.00 | yes | – | 0.75 |
| Classification | ViT-B/16 | EuroSAT | 1 | Linear probe | 0.01 | 87.56 | 88.48 | 0.00 |  | – | 0.73 |
| Classification | ViT-B/16 | EuroSAT | 1 | LoRA | 0.0003 | 93.37 | 93.52 | 1.07 | yes | 0.64 | 10.55 |
| Classification | ViT-B/16 | EuroSAT | 1 | LoRA | 0.001 | 93.07 | 93.54 | 1.39 |  | 0.64 | 10.60 |
| Classification | ViT-B/16 | EuroSAT | 1 | LoRA | 0.003 | 92.78 | 92.52 | 8.33 |  | 0.63 | 10.45 |
| Classification | ViT-B/16 | EuroSAT | 1 | Full fine-tuning | 3e-06 | 91.30 | 91.04 | 1.10 |  | 0.91 | 10.63 |
| Classification | ViT-B/16 | EuroSAT | 1 | Full fine-tuning | 1e-05 | 93.89 | 92.80 | 1.77 | yes | 0.73 | 9.47 |
| Classification | ViT-B/16 | EuroSAT | 1 | Full fine-tuning | 3e-05 | 92.93 | 91.70 | 3.46 |  | 0.70 | 9.37 |
| Classification | ViT-B/16 | EuroSAT | 1 | Full fine-tuning | 0.0001 | 92.44 | 91.74 | 10.40 |  | 0.70 | 9.14 |
| Classification | ViT-B/16 | Flowers-102 | 100 | Linear probe | 0.001 | 98.63 | 98.98 | 0.08 |  | – | 0.64 |
| Classification | ViT-B/16 | Flowers-102 | 100 | Linear probe | 0.003 | 98.82 | 99.11 | 0.08 | yes | – | 0.69 |
| Classification | ViT-B/16 | Flowers-102 | 100 | Linear probe | 0.01 | 98.63 | 98.85 | 0.08 |  | – | 0.65 |
| Classification | ViT-B/16 | Flowers-102 | 100 | LoRA | 0.0003 | 99.31 | 99.15 | 1.40 | yes | 3.60 | 2.94 |
| Classification | ViT-B/16 | Flowers-102 | 100 | LoRA | 0.001 | 99.31 | 99.07 | 2.38 |  | 3.12 | 2.61 |
| Classification | ViT-B/16 | Flowers-102 | 100 | LoRA | 0.003 | 98.43 | 98.05 | 11.08 |  | 3.27 | 2.85 |
| Classification | ViT-B/16 | Flowers-102 | 100 | Full fine-tuning | 3e-06 | 90.49 | 88.73 | 5.84 |  | 3.50 | 2.59 |
| Classification | ViT-B/16 | Flowers-102 | 100 | Full fine-tuning | 1e-05 | 97.75 | 97.45 | 9.26 |  | 3.82 | 3.02 |
| Classification | ViT-B/16 | Flowers-102 | 100 | Full fine-tuning | 3e-05 | 99.12 | 98.62 | 10.70 | yes | 3.79 | 3.02 |
| Classification | ViT-B/16 | Flowers-102 | 100 | Full fine-tuning | 0.0001 | 98.53 | 98.06 | 11.49 |  | 3.78 | 3.03 |
| Detection | RT-DETR-R18 | Pascal VOC 2007 | 10 | Head only | 0.0003 | 68.65 | 69.17 | -0.00 |  | 5.44 | 3.98 |
| Detection | RT-DETR-R18 | Pascal VOC 2007 | 10 | Head only | 0.001 | 68.69 | 69.13 | -0.00 |  | 6.70 | 4.85 |
| Detection | RT-DETR-R18 | Pascal VOC 2007 | 10 | Head only | 0.003 | 68.90 | 69.18 | -0.00 | yes | 6.36 | 4.60 |
| Detection | RT-DETR-R18 | Pascal VOC 2007 | 10 | Head only | 0.01 | 67.63 | 67.23 | -0.00 |  | 9.21 | 6.61 |
| Detection | RT-DETR-R18 | Pascal VOC 2007 | 10 | LoRA | 0.0001 | 66.15 | 67.07 | 7.60 |  | 8.65 | 6.03 |
| Detection | RT-DETR-R18 | Pascal VOC 2007 | 10 | LoRA | 0.0003 | 66.12 | 67.50 | 7.40 |  | 9.16 | 6.35 |
| Detection | RT-DETR-R18 | Pascal VOC 2007 | 10 | LoRA | 0.001 | 66.98 | 67.02 | 7.72 | yes | 9.70 | 6.79 |
| Detection | RT-DETR-R18 | Pascal VOC 2007 | 10 | LoRA | 0.003 | 64.70 | 64.03 | 13.04 |  | 13.10 | 9.05 |
| Detection | RT-DETR-R18 | Pascal VOC 2007 | 10 | Full fine-tuning | 3e-05 | 62.61 | 63.87 | 14.48 |  | 16.19 | 10.87 |
| Detection | RT-DETR-R18 | Pascal VOC 2007 | 10 | Full fine-tuning | 0.0001 | 64.16 | 64.49 | 14.58 | yes | 15.75 | 10.65 |
| Detection | RT-DETR-R18 | Pascal VOC 2007 | 10 | Full fine-tuning | 0.0003 | 60.40 | 58.63 | 20.38 |  | 15.08 | 10.17 |

## BatchNorm check

| Model | Dataset | Data (%) | Learning rate | Seed | Test accuracy (%) | Forgetting (pts) | Forgetting, BN stats restored (pts) | Share caused by BN statistics (%) |
|---|---|---|---|---|---|---|---|---|
| ResNet-50 | EuroSAT | 1 | 3e-05 | 0 | 52.44 | 64.41 | 0.93 | 98.56 |
| ResNet-50 | EuroSAT | 1 | 3e-05 | 1 | 51.30 | 62.38 | 0.59 | 99.05 |
| ResNet-50 | EuroSAT | 1 | 3e-05 | 2 | 53.43 | 61.01 | 0.97 | 98.41 |
|  |  | – | nan | mean | 52.39 | 62.60 | 0.83 | 98.67 |
|  |  | – | nan | std | 1.07 | 1.71 | 0.21 | 0.34 |
