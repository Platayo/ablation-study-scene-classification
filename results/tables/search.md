| Strategy | Repeats | Best tune-half top-5 err % | Trials (pruned) | Epochs used | Best settings per repeat |
|---|---|---|---|---|---|
| Grid | 3 | 22.5 ± 0.2 | 16 (10), 16 (10), 16 (11) | 67, 74, 67 | lr 0.3, wd 5e-05, ls 0.05, aug_strength 0.75; lr 0.3, wd 0.0005, ls 0.15, aug_strength 0.75; lr 0.3, wd 0.0005, ls 0.05, aug_strength 0.75 |
| Random | 3 | 22.9 ± 0.6 | 18 (12), 23 (19), 23 (16) | 91, 92, 93 | lr 0.431, wd 3.08e-05, ls 0.0364, aug_strength 0.683; lr 0.0931, wd 0.000454, ls 2.29e-05, aug_strength 0.802; lr 0.724, wd 1.82e-05, ls 0.0627, aug_strength 0.542 |
| TPE | 3 | 22.8 ± 0.4 | 18 (10), 19 (8), 20 (10) | 91, 96, 93 | lr 0.333, wd 8.43e-05, ls 0.109, aug_strength 1.36; lr 0.728, wd 2.39e-05, ls 0.107, aug_strength 0.718; lr 0.407, wd 1.01e-05, ls 0.125, aug_strength 0.51 |
