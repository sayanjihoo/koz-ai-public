"""Synthetic binary masks only; this is not model inference."""
import json
import numpy as np
from kozai.research.failure_analysis import measure

gt = np.zeros((32, 32), dtype=bool)
gt[5:9, 5:9] = True
prediction = np.zeros_like(gt)
prediction[20:24, 20:24] = True
result = measure(gt, prediction)
print(json.dumps({k: result[k] for k in ("primary", "tp", "fp", "fn", "dice", "iou")}, indent=2))
