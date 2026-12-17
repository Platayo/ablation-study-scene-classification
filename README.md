# Ablation study for scene classification

Stat 766 final project, Kansas State University (Fall 2026).
**Authors:** Rutendo Mhangami and Gideon Oke

**Live demo:** https://huggingface.co/spaces/Platayo/scene-classifier

We trained residual networks from scratch on 90,000 images of 100 scene categories (128 × 128 pixels,
the MiniPlaces subset of Places) and measured which training choices matter, changing **one setting at a
time** from a fixed reference and repeating every setting with **three seeds**.

## Main results (top-5 error on 5,000 held-out validation images)

| Setting | Top-5 error (%) | Change vs reference |
|---|---|---|
| Reference: ResNet-18, flip + crop + colour, cosine schedule, SGD, lr 0.05 | 18.1 ± 0.4 | – |
| + CutMix | 13.4 ± 0.4 | −4.7 |
| No augmentation | 28.1 ± 0.4 | +10.0 |
| Plain-34 (no shortcuts) vs ResNet-34 | 20.9 vs 17.1 | 3.8 apart |
| Step schedule | 16.6 ± 0.3 | −1.5 |
| Best learning rates (0.2–0.4) | 15.8–16.0 | about −2.2 |
| Adam / AdamW (best of three learning rates each) | 18.3 / 20.3 | +0.2 / +2.2 |

- Grid search, random search and TPE (Optuna) with an equal 96-epoch budget were within 0.4 points of each other.
- Combining the best settings did not beat CutMix alone.
- **Final model:** an ensemble of six networks (3 × ResNet-34 and 3 × ResNet-18, all with CutMix, 90 epochs), averaged
  over each image and its mirror image: **89.5% top-5 accuracy** (64.6% top-1).

Full tables and figures are in `results/`.

## Repository layout

| Folder | Contents |
|---|---|
| `experiments/` | Training and analysis code run on the Beocat cluster (Slurm) |
| `results/` | Tables and figures produced by `analyze.py` and `predict.py` |
| `demo/` | Gradio web app and prediction tools for the final ensemble |

### experiments/

| File | What it does |
|---|---|
| `common.py` | Network, data loading, augmentation (flip/crop/colour, CutMix, mixup), schedules, training loop |
| `prepare.py` | Decodes all images once and fixes the validation split (tuning half / reporting half) |
| `train.py` | Trains one configuration; resumes if stopped |
| `search.py` | One hyperparameter search (grid, random or TPE) with a fixed epoch budget |
| `make_jobs.py` | Writes the job list in priority order |
| `run_task.sh`, `submit.sh`, `prepare.sh` | Slurm scripts for Beocat |
| `analyze.py` | Ablation tables, training curves, learning-rate sweep, search comparison, GPU cost |
| `predict.py` | Final ensemble: validation accuracy, per-class accuracy, test-set predictions |
| `export_model.py` | Exports the final networks for the demo |

## Reproducing

The dataset is the course-provided MiniPlaces subset (not included). Place `train/`, `val/` and `test/` in
`~/stat766/data`, then on a Slurm cluster:

```bash
cd experiments
python make_jobs.py          # writes jobs.txt
bash submit.sh 6             # data preparation + all runs, at most 6 GPUs at once
python analyze.py            # tables and figures
python predict.py            # final ensemble and test predictions
```

Model weights are not stored here (391 MB); they are hosted with the demo on Hugging Face.

## References

He et al. (2016), Deep residual learning; Yun et al. (2019), CutMix; Zhang et al. (2018), mixup;
Akiba et al. (2019), Optuna; Zhou et al. (2018), Places. See the report for the full list.
