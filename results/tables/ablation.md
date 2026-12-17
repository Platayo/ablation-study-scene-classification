Final-epoch results, mean ± SD over seeds. Validation numbers use the reporting half (5,000 images). 'Change vs reference' is the paired difference in validation top-5 error (negative = better). Runs used different GPU models, so cost is compared only with reference runs on the same model.

| Group | Setting | Seeds | Train top-5 err % | Val top-5 err % | Val top-5 acc % | Gap | Val top-1 acc % | Change vs reference | s / epoch | Cost vs reference (same GPU) | GPU |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Residual connections and depth | ResNet-18 (reference) | 3 | 0.0 ± 0.0 | 18.1 ± 0.4 | 81.9 ± 0.4 | 18.1 ± 0.4 | 54.3 ± 0.2 |  | 52.8 | 1.00x | L4, RTX A4000 |
| Residual connections and depth | Plain-18 | 3 | 0.0 ± 0.0 | 18.3 ± 0.2 | 81.7 ± 0.2 | 18.3 ± 0.2 | 54.2 ± 0.5 | 0.2 ± 0.5 | 36.2 | 0.91x | L4, L40S, RTX A4000 |
| Residual connections and depth | Plain-34 | 3 | 0.8 ± 0.1 | 20.9 ± 0.6 | 79.1 ± 0.6 | 20.1 ± 0.6 | 50.6 ± 0.5 | 2.8 ± 0.7 | 84.7 | 1.70x | RTX A4000 |
| Residual connections and depth | ResNet-34 | 3 | 0.0 ± 0.0 | 17.1 ± 0.2 | 82.9 ± 0.2 | 17.1 ± 0.2 | 55.7 ± 0.3 | -1.0 ± 0.5 | 69.0 | 1.81x | L40S, RTX 2080 Ti, RTX A4000 |
| Data augmentation | flip + crop + colour (reference) | 3 | 0.0 ± 0.0 | 18.1 ± 0.4 | 81.9 ± 0.4 | 18.1 ± 0.4 | 54.3 ± 0.2 |  | 52.8 | 1.00x | L4, RTX A4000 |
| Data augmentation | + CutMix | 3 | 2.5 ± 0.1 | 13.4 ± 0.4 | 86.6 ± 0.4 | 10.9 ± 0.3 | 59.9 ± 0.4 | -4.7 ± 0.4 | 40.8 | 1.02x | L4, L40S, RTX A4000 |
| Data augmentation | + CutMix or mixup | 3 | 1.1 ± 0.0 | 14.2 ± 0.1 | 85.8 ± 0.1 | 13.1 ± 0.1 | 59.2 ± 0.4 | -3.9 ± 0.4 | 27.4 | n/a (no reference on same GPU) | L40S, RTX 2080 Ti |
| Data augmentation | no augmentation | 3 | 0.0 ± 0.0 | 28.1 ± 0.4 | 71.9 ± 0.4 | 28.1 ± 0.4 | 43.6 ± 0.3 | 10.0 ± 0.8 | 37.0 | 0.95x | L40S, RTX A4000 |
| Learning-rate schedule | cosine (reference) | 3 | 0.0 ± 0.0 | 18.1 ± 0.4 | 81.9 ± 0.4 | 18.1 ± 0.4 | 54.3 ± 0.2 |  | 52.8 | 1.00x | L4, RTX A4000 |
| Learning-rate schedule | constant | 3 | 13.8 ± 0.6 | 23.3 ± 0.9 | 76.7 ± 0.9 | 9.5 ± 0.3 | 46.6 ± 0.8 | 5.2 ± 1.2 | 48.4 | 1.00x | L4, RTX 2080 Ti |
| Learning-rate schedule | one-cycle | 3 | 0.1 ± 0.1 | 17.5 ± 0.2 | 82.5 ± 0.2 | 17.4 ± 0.2 | 55.5 ± 0.1 | -0.6 ± 0.5 | 28.0 | 1.04x | L40S, RTX A4000 |
| Learning-rate schedule | step (÷10 at 50%, 75%) | 3 | 0.4 ± 0.1 | 16.6 ± 0.3 | 83.4 ± 0.3 | 16.2 ± 0.2 | 55.3 ± 0.6 | -1.5 ± 0.2 | 48.7 | 1.00x | RTX 2080 Ti, RTX A4000 |
| Learning rate (SGD, cosine) | 0.05 (reference) | 3 | 0.0 ± 0.0 | 18.1 ± 0.4 | 81.9 ± 0.4 | 18.1 ± 0.4 | 54.3 ± 0.2 |  | 52.8 | 1.00x | L4, RTX A4000 |
| Learning rate (SGD, cosine) | 0.0125 | 3 | 0.1 ± 0.0 | 19.6 ± 0.4 | 80.4 ± 0.4 | 19.6 ± 0.4 | 52.7 ± 0.5 | 1.5 ± 0.5 | 38.8 | 1.04x | L40S, RTX 2080 Ti, RTX A4000 |
| Learning rate (SGD, cosine) | 0.025 | 3 | 0.0 ± 0.0 | 19.2 ± 0.2 | 80.8 ± 0.2 | 19.2 ± 0.2 | 53.4 ± 0.0 | 1.1 ± 0.4 | 27.8 | 1.03x | L40S, RTX A4000 |
| Learning rate (SGD, cosine) | 0.1 | 3 | 0.1 ± 0.0 | 16.8 ± 0.3 | 83.2 ± 0.3 | 16.7 ± 0.3 | 56.0 ± 0.2 | -1.3 ± 0.2 | 26.1 | n/a (no reference on same GPU) | L40S, RTX 2080 Ti |
| Learning rate (SGD, cosine) | 0.2 | 3 | 0.7 ± 0.1 | 16.0 ± 0.1 | 84.0 ± 0.1 | 15.3 ± 0.1 | 56.8 ± 0.2 | -2.1 ± 0.5 | 27.5 | n/a (no reference on same GPU) | L40S, RTX 2080 Ti |
| Learning rate (SGD, cosine) | 0.4 | 3 | 3.1 ± 0.2 | 15.8 ± 0.4 | 84.2 ± 0.4 | 12.8 ± 0.1 | 56.3 ± 0.4 | -2.3 ± 0.1 | 28.6 | 0.69x | L4, L40S, RTX A4000 |
| Learning rate (SGD, cosine) | 0.8 | 3 | 11.2 ± 0.3 | 18.9 ± 0.3 | 81.1 ± 0.3 | 7.7 ± 0.1 | 52.4 ± 0.2 | 0.8 ± 0.7 | 25.1 | n/a (no reference on same GPU) | L40S, RTX 2080 Ti |
| Optimizer | SGD, lr 0.05 (reference) | 3 | 0.0 ± 0.0 | 18.1 ± 0.4 | 81.9 ± 0.4 | 18.1 ± 0.4 | 54.3 ± 0.2 |  | 52.8 | 1.00x | L4, RTX A4000 |
| Optimizer | Adam, lr 0.0003 | 3 | 0.6 ± 0.1 | 18.7 ± 0.1 | 81.3 ± 0.1 | 18.1 ± 0.1 | 53.5 ± 0.8 | 0.6 ± 0.5 | 38.4 | 1.05x | L40S, RTX 2080 Ti, RTX A4000 |
| Optimizer | Adam, lr 0.001 | 3 | 7.4 ± 0.2 | 18.3 ± 0.4 | 81.7 ± 0.4 | 10.9 ± 0.2 | 53.3 ± 0.3 | 0.2 ± 0.4 | 47.7 | n/a (no reference on same GPU) | RTX 2080 Ti |
| Optimizer | Adam, lr 0.003 | 3 | 19.5 ± 0.4 | 24.0 ± 0.8 | 76.0 ± 0.8 | 4.5 ± 0.6 | 44.9 ± 0.4 | 5.9 ± 0.6 | 26.7 | n/a (no reference on same GPU) | L40S, RTX 2080 Ti |
| Optimizer | AdamW, lr 0.0003 | 3 | 0.2 ± 0.1 | 20.3 ± 0.5 | 79.7 ± 0.5 | 20.1 ± 0.5 | 51.2 ± 0.5 | 2.2 ± 0.5 | 38.3 | 1.03x | L40S, RTX 2080 Ti, RTX A4000 |
| Optimizer | AdamW, lr 0.001 | 3 | 0.0 ± 0.0 | 21.0 ± 0.4 | 79.0 ± 0.4 | 21.0 ± 0.4 | 51.7 ± 0.1 | 2.9 ± 0.4 | 27.7 | 1.01x | L40S, RTX A4000 |
| Optimizer | AdamW, lr 0.003 | 3 | 0.0 ± 0.0 | 20.8 ± 0.3 | 79.2 ± 0.3 | 20.8 ± 0.3 | 52.7 ± 0.3 | 2.7 ± 0.4 | 38.2 | 1.02x | L40S, RTX 2080 Ti, RTX A4000 |
