"""Diagnostic selections retain the original LIBERO episode indices and payloads."""

import hashlib
import json
import re

from .protocol import CONFIG

SCOPE = "diagnostic_subset"
FULL_DIGEST = CONFIG["panel_sha256"]["libero_all.json"]


def identity(indices):
    """Produce a canonical identity shared by the launcher, workers and scorer."""
    if not isinstance(indices, list) or not 0 < len(indices) < 2000:
        raise ValueError("Select 1 to 1,999 starts. Omit --cases for a complete panel.")
    if any(type(i) is not int or not 0 <= i < 2000 for i in indices):
        raise ValueError("Full-panel indices must be between 0 and 1999")
    if indices != sorted(set(indices)):
        raise ValueError("Selection must contain unique, ordered indices")
    spec = dict(scope=SCOPE, parent_sha256=FULL_DIGEST, case_indices=indices)
    payload = json.dumps(spec, sort_keys=True, separators=(",", ":")).encode()
    return dict(**spec, selection_sha256=hashlib.sha256(payload).hexdigest())


def select(cases, keys):
    """Resolve numeric IDs or suite:task:trial keys on a verified panel."""
    if cases is None:
        return None
    if len(keys) != 2000:
        raise ValueError("--cases requires the pinned full panel libero_all.json")
    positions = {key: i for i, key in enumerate(keys)}
    indices = []
    for part in cases.split(","):
        item = part.strip()
        if re.fullmatch("[0-9]+", item):
            i = int(item)
        else:
            match = re.fullmatch(r"([a-z0-9_]+):([0-9]+):([0-9]+)", item)
            if not match:
                raise ValueError(f"Expected an index or suite:task:trial, got {item!r}")
            suite, task, trial = match.groups()
            triple = (suite, int(task), int(trial))
            if triple not in positions:
                raise ValueError(f"Unknown LIBERO start {item!r}")
            i = positions[triple]
        indices.append(i)
    return identity(sorted(indices))


def validate(checked, parent_size):
    """Reject selections detached from the source panel or the recorded identity."""
    selection = checked.get("selection")
    if selection is None:
        return
    if (
        parent_size != 2000
        or checked.get("episodes") != FULL_DIGEST
        or not isinstance(selection, dict)
        or selection != identity(selection.get("case_indices"))
    ):
        raise ValueError("Inconsistent diagnostic selection in checked.json")
    return selection


def starts(selection, keys):
    return [
        dict(index=i, suite=keys[i][0], task_id=keys[i][1], trial_id=keys[i][2])
        for i in selection["case_indices"]
    ]
