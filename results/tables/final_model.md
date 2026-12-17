| Model | Top-5 acc % | Top-1 acc % | Top-5 acc % with mirror averaging |
|---|---|---|---|
| final__all_s1 | 86.9 | 59.3 | 87.3 |
| final__all_s2 | 87.3 | 60.7 | 87.2 |
| final__all_s42 | 86.5 | 60.0 | 86.7 |
| final__cutmix_s1 | 86.6 | 59.9 | 86.9 |
| final__cutmix_s2 | 85.6 | 60.0 | 86.7 |
| final__cutmix_s42 | 86.3 | 59.7 | 86.5 |
| Ensemble of 6, with mirror averaging | 89.5 | 64.6 | (included) |

Per-class top-5 accuracy: lowest 70% (bridge), median 90%, highest 100% (bus_interior)

Most common top-1 mistakes:
- valley -> mountain: 12
- classroom -> kindergarden_classroom: 11
- shower -> bathroom: 11
- bathroom -> shower: 10
- monastery -> church: 10
- volcano -> mountain: 9
- canyon -> mountain: 8
- monastery -> palace: 8
- palace -> church: 8
- rainforest -> swamp: 8
