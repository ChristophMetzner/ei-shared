"""Derive the region table of neurolib's 80-node connectome (S2).

Names, MNI centroids, lobe and Yeo-7 network per node. neurolib's `hcp` dataset has no labels;
its node order is the cortical subset of AAL2 that
`neurolib.utils.atlases.AutomatedAnatomicalParcellation2().names()` returns. Each region is
assigned to the Yeo et al. (2011) 7-network parcellation by majority vote over its voxels.

Inputs (public, downloaded once by hand, not in git):
  aal2.nii.gz and aal2.nii.txt, from aal2_for_SPM12.tar.gz (www.gin.cnrs.fr; Rolls et al. 2015);
  Yeo2011_7Networks_N1000.split_components.FSL_MNI152_2mm.nii.gz and
  7Networks_ColorLUT_freeview.txt, from github.com/ThomasYeoLab/CBIG
  (stable_projects/brain_parcellation/Yeo2011_fcMRI_clustering/1000subjects_reference/
  Yeo_JNeurophysiol11_SplitLabels/MNI152).

usage: uv run --with nibabel python studies/s2_regions/derive_regions.py \
           <aal2.nii.gz> <aal2.nii.txt> <yeo.nii.gz> <yeo_lut.txt> <out.csv>
"""

import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from neurolib.utils.atlases import AutomatedAnatomicalParcellation2

NETWORKS = {
    "Vis": "visual",
    "SomMot": "somatomotor",
    "DorsAttn": "dorsal_attention",
    "SalVentAttn": "salience_ventral_attention",
    "Limbic": "limbic",
    "Cont": "frontoparietal",
    "Default": "default",
}


def lobe(name: str) -> str:
    n = name.lower()
    for key, lb in [
        ("cingulate", "cingulate"),
        ("hippocampus", "medial_temporal"),
        ("parahippocampal", "medial_temporal"),
        ("amygdala", "medial_temporal"),
        ("insula", "insula"),
        ("temporal", "temporal"),
        ("heschl", "temporal"),
        ("fusiform", "temporal"),
        ("precuneus", "parietal"),
        ("occipital", "occipital"),
        ("calcarine", "occipital"),
        ("cuneus", "occipital"),
        ("lingual", "occipital"),
        ("parietal", "parietal"),
        ("postcentral", "parietal"),
        ("supramarginal", "parietal"),
        ("angular", "parietal"),
        ("paracentral", "frontal"),
    ]:
        if key in n:
            return lb
    return "frontal"


def main(aal_nii, aal_txt, yeo_nii, yeo_lut, out):
    names = list(AutomatedAnatomicalParcellation2().names())
    table = pd.read_csv(aal_txt, sep=r"\s+", header=None, names=["index", "name", "code"])
    aal = nib.load(aal_nii)
    a = np.asarray(aal.dataobj).astype(int)
    yeo = nib.load(yeo_nii)
    y = np.asarray(yeo.dataobj).astype(int).squeeze()
    lut = pd.read_csv(yeo_lut, sep=r"\s+", header=None, usecols=[0, 1], names=["label", "name"])
    label_net = {
        int(r.label): NETWORKS[r.name.split("_")[2]] for r in lut.itertuples() if r.label > 0
    }
    # voxel values in aal2.nii are the codes or the indices: accept either
    values = set(np.unique(a)) - {0}
    key = "code" if values <= set(table["code"]) else "index"
    inv = np.linalg.inv(yeo.affine)
    rows = []
    for node, name in enumerate(names):
        hit = table[table["name"] == name]
        if len(hit) != 1:
            raise SystemExit(f"{name} not found once in {aal_txt}")
        vox = np.argwhere(a == int(hit[key].iloc[0]))
        world = nib.affines.apply_affine(aal.affine, vox)
        ijk = np.rint(nib.affines.apply_affine(inv, world)).astype(int)
        inside = np.all((ijk >= 0) & (ijk < np.array(y.shape)), axis=1)
        labels = y[tuple(ijk[inside].T)]
        nets = pd.Series([label_net[v] for v in labels if v > 0], dtype=object)
        counts = nets.value_counts()
        rows.append(
            {
                "node": node,
                "name": name,
                "hemisphere": name.rsplit("_", 1)[1],
                "lobe": lobe(name),
                "network": counts.index[0] if len(counts) else "none",
                "network_share": round(float(counts.iloc[0] / len(nets)), 3)
                if len(counts)
                else 0.0,
                "yeo_coverage": round(float(len(nets) / len(vox)), 3),
                "second_network": counts.index[1] if len(counts) > 1 else "",
                "n_voxels_2mm": int(len(vox)),
                "x_mni": round(float(world[:, 0].mean()), 1),
                "y_mni": round(float(world[:, 1].mean()), 1),
                "z_mni": round(float(world[:, 2].mean()), 1),
            }
        )
    df = pd.DataFrame(rows)
    df.to_csv(out, index=False, lineterminator="\n")
    print(df.to_string())
    print(df["network"].value_counts().to_string())


if __name__ == "__main__":
    main(*[Path(p) for p in sys.argv[1:6]])
