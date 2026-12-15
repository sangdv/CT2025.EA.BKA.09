import json
import numpy as np

def _tolist_safe(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, tuple):
        return [_tolist_safe(i) for i in x]
    return x

def save_output(pred_output, file):
    payload = {
        "predictions": _tolist_safe(pred_output.predictions),
        "label_ids": _tolist_safe(pred_output.label_ids),
        "metrics": pred_output.metrics,
    }
    with open(file, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
