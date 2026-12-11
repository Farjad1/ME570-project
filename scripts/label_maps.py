"""NYU raw names -> 10-class label space (bed, chair, table, sofa, desk, cabinet, door, window, pillow, tv).

Label value v in the NYU `labels` map corresponds to raw name index v-1 (verified on bedroom frames).
Only the core names below are mapped; variants such as 'tv stand', 'desk drawer', 'window frame',
'door knob', 'bed sheets', 'toy chair' are NOT mapped (treated as other / background).
"""

import numpy as np

CLASSES = ["bed", "chair", "table", "sofa", "desk", "cabinet", "door", "window", "pillow", "tv"]

RAW_TO_CLASS = {
    "bed": "bed", "bunk bed": "bed",
    "chair": "chair", "stacked chairs": "chair",
    "table": "table", "coffee table": "table",
    "sofa": "sofa",
    "desk": "desk",
    "cabinet": "cabinet",
    "door": "door",
    "window": "window",
    "pillow": "pillow",
    "television": "tv",
}


def load_nyu_names(f):
    """Raw NYU names, index i corresponds to label value i+1."""
    refs = f["names"][0]
    return [''.join(chr(c) for c in np.asarray(f[refs[i]][()]).ravel()) for i in range(len(refs))]


def label_to_class_table(names):
    """Array over label values 0..len(names): class index 0..9, or -1 for not mapped / unlabeled."""
    table = np.full(len(names) + 1, -1, dtype=np.int16)
    for i, n in enumerate(names):
        c = RAW_TO_CLASS.get(n)
        if c is not None:
            table[i + 1] = CLASSES.index(c)
    return table
