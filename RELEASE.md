# PlayFormer — released checkpoints

Pretrained weights for the best 2-model ensemble.

## Results (NFL 2024 full-season test set)

| Setup | Val macro F1 | Test macro F1 |
| --- | --- | --- |
| `best_seed42.pt` (single) | 0.8567 | 0.8595 |
| `best_seed43.pt` (single) | 0.8445 | 0.8472 |
| **Ensemble (probability average)** | **0.8590** | **0.8618** |

All numbers are macro F1 over the 4 classes `{pass, run, punt, field_goal}`. Ensembling is a softmax-probability average over the two checkpoints.

## Files

| File | Size | Contents |
| --- | --- | --- |
| `checkpoints/best_seed42.pt` | 9.5 MB | Model weights, seed 42 |
| `checkpoints/best_seed43.pt` | 9.5 MB | Model weights, seed 43 |
| `demo_drives.pt` | 17 MB | Tensors for every test-set drive (`cat_feats`, `num_feats`, `padding_masks`, `seq_lens`) — for the live demo app, no preprocessing required |
| `demo_drives.json` | 6.3 MB | Per-drive metadata (team, opponent, plays, accuracy, predictions) parallel to `demo_drives.pt` |

## Reproducing the ensemble result

```bash
python ensemble.py checkpoints/best_seed42.pt checkpoints/best_seed43.pt
```

Prints per-checkpoint val/test macro F1, then the ensemble row.

## Loading a single checkpoint

```python
import torch
from config import CONFIG
from model import PlayFormer

config = {**CONFIG, "n_numerical": 25, "d_model": 256, "n_heads": 4,
          "d_ff": 1024, "head_hidden": 128, "n_layers": 3, "dropout": 0.20}
model = PlayFormer(config)
model.load_state_dict(torch.load("checkpoints/best_seed42.pt", map_location="cpu", weights_only=True))
model.eval()
```

The `n_numerical=25` override matters — the cached checkpoints were trained with the 25-feature numerical input set, not the default 23 in `config.py`.
