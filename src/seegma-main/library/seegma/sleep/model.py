"""
The pretrained SleepSEEG classifiers: loaded from their portable export, and predicted as MATLAB does.

    MODELS_PATH         the export shipped with seegma (models/sleepseeg_models.json)
    SleepSEEGModel      the 20 cluster centres and the 20 x 4 decision trees of one version (BEA,
                        EEA); assign_cluster, and the trees' predict

SleepSEEG_models.mat stores 80 CompactClassificationTree objects that only MATLAB can read. They were
exported once (models/export_sleepseeg_models.m, run in MATLAB): every node of every tree, and the
class scores MATLAB's predict() returns at each leaf - and at each branch where a NaN feature stops
the descent (no surrogate splits). predict() is then a walk down the tree: at a branch, the left
child when x[cutpredictor] < cutpoint, the right one otherwise.

The export holds, per version, `GC_<version>` (20 x 24 cluster centres) and `models_<version>`: the
20 x 4 grid of trees as MATLAB's jsonencode writes a cell array, flat and column by column - tree
(cluster g, model k) at index g + 20 k. Model 1 gives the posterior of the four classes 1-4 (R, W,
N2, N3 in SleepSEEG's order), models 2-4 two classes each ('false', 'true'), of which SleepSEEG
reads the first column, as here.

Provenance: seeg_automaticsleepscoring/pythonScripts/scoring/sleepseeg/model.py (port of SleepSEEG
v2.2, N. von Ellenrieder, McGill, 2025), its grid read in the order the export actually writes.

Licence: adapted from SleepSEEG v2.2, (c) Nicolás von Ellenrieder, McGill University, 2025
(https://doi.org/10.5281/zenodo.15065944), distributed under CC BY 4.0. This file and the models it
reads stay under that licence, not the MIT licence of seegma (licenses/sleepseeg-CC-BY-4.0.txt).
"""
import json
from pathlib import Path

import numpy as np

__all__ = ["MODELS_PATH", "SleepSEEGModel"]

MODELS_PATH = Path(__file__).resolve().parent / "models" / "sleepseeg_models.json"

# The models of each cluster: 1 four-class tree, then 3 two-class trees
N_MODELS = 4


class _Tree:
    """One CompactClassificationTree, as flat numpy arrays (nodes 0-based, -1 for no child)."""

    __slots__ = ("children", "cutpred", "cutpoint", "nodescore", "is_leaf", "nclasses")

    def __init__(self, d):
        children = np.array(d["children"], dtype=float)
        if children.ndim == 1:  # a tree of a single node: shape (2,)
            children = children.reshape(1, 2)
        self.children = children.astype(np.int64) - 1
        self.cutpred = np.atleast_1d(np.asarray(d["cutpredictor"], dtype=float)).astype(np.int64) - 1
        self.cutpoint = np.atleast_1d(np.asarray(d["cutpoint"], dtype=float))   # NaN at the leaves
        nodescore = np.array(d["nodescore"], dtype=float)
        if nodescore.ndim == 1:
            nodescore = nodescore.reshape(1, -1)
        self.nodescore = nodescore           # (n_nodes, n_classes): leaves, and branches a NaN stops at
        self.nclasses = int(d["nclasses"])
        self.is_leaf = self.cutpred < 0

    def predict(self, fe):
        """The class scores of each row of `fe` (n, 24), as MATLAB's predict() returns them.

        A row whose feature at a branch is NaN stops there - no surrogate split - and gets the score
        of that branch node."""
        fe = np.asarray(fe, dtype=float)
        node = np.zeros(fe.shape[0], dtype=np.int64)
        frozen = self.is_leaf[node].copy()
        while True:
            active = np.flatnonzero(~frozen & ~self.is_leaf[node])
            if not active.size:
                break
            current = node[active]
            value = fe[active, self.cutpred[current]]
            stopped = np.isnan(value)
            frozen[active[stopped]] = True
            move, current, value = active[~stopped], current[~stopped], value[~stopped]
            left = value < self.cutpoint[current]
            node[move] = np.where(left, self.children[current, 0], self.children[current, 1])
        return self.nodescore[node]


class SleepSEEGModel:
    """The cluster centres (GC, 20 x 24) and the grid of trees (models[g][k], 20 x 4) of a version."""

    def __init__(self, gc, models):
        self.GC = np.asarray(gc, dtype=float)
        self.models = models
        self.n_clusters = self.GC.shape[0]

    @classmethod
    def load(cls, path=None, version="BEA"):
        """The classifiers of `version` ('BEA', blind to epileptic activity, or 'EEA', excluding it)
        from the export at `path` (None: the one shipped with seegma, MODELS_PATH).

        >>> from seegma.sleep.model import SleepSEEGModel
        >>> model = SleepSEEGModel.load()
        >>> model.GC.shape, len(model.models), [t.nclasses for t in model.models[0]]
        ((20, 24), 20, [4, 2, 2, 2])
        """
        if version not in ("BEA", "EEA"):
            raise ValueError(f"SleepSEEG version {version!r}: expected 'BEA' or 'EEA'")
        with open(path or MODELS_PATH, "r") as fh:
            data = json.load(fh)
        gc = np.asarray(data[f"GC_{version}"], dtype=float)
        flat = data[f"models_{version}"]
        n = gc.shape[0]
        if len(flat) != n * N_MODELS:
            raise ValueError(f"{path or MODELS_PATH}: {len(flat)} trees for version {version}, "
                             f"expected {n} clusters x {N_MODELS}")
        # column by column, as jsonencode writes a MATLAB cell array: (g, k) at g + n k
        models = [[_Tree(flat[g + n * k]) for k in range(N_MODELS)] for g in range(n)]
        for g, trees in enumerate(models):
            if [t.nclasses for t in trees] != [4, 2, 2, 2]:
                raise ValueError(f"{path or MODELS_PATH}: the trees of cluster {g + 1} do not have "
                                 f"4, 2, 2, 2 classes - not the grid SleepSEEG expects")
        return cls(gc, models)

    def assign_cluster(self, featfeat):
        """The cluster (0-based) of each channel: the nearest centre to its row of `featfeat`
        (n_channels, 24)."""
        d2 = np.sum((featfeat[:, None, :] - self.GC[None, :, :]) ** 2, axis=2)
        return np.argmin(d2, axis=1)
