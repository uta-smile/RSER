"""Yorzoi regulatory-sequence representations: predicted RNA-seq coverage (162 tracks,
mapped back to coverage units and expanded to 1-bp resolution) over the central 3,000 bp of a
4,992-bp window centred on the ATG in the gene's sense direction, averaged over positions.

Model: tom-ellis-lab/yorzoi (Hugging Face). Requires the `yorzoi` package.
Output: <out> (n_genes, 162) float32 in the order of genes.json.
"""
import argparse
import json

import numpy as np
import torch

from genome_utils import load_gene_coords, load_genome, yorzoi_window

WINDOW, RESOLUTION = 4992, 10


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--genome", required=True, help="Saccharomyces_cerevisiae.R64-1-1.dna.toplevel.fa")
    ap.add_argument("--sgd_features", required=True, help="SGD_features.tab")
    ap.add_argument("--genes", default="data/genes.json")
    ap.add_argument("--out", default="data/embeddings/yorzoi.npy")
    ap.add_argument("--batch_size", type=int, default=16)
    a = ap.parse_args()

    from yorzoi.dataset import GenomicDataset
    from yorzoi.model.borzoi import Borzoi
    from yorzoi.utils import untransform_then_unbin
    genes = json.load(open(a.genes))
    coords = load_gene_coords(a.sgd_features, genes)
    missing = [g for g in genes if g not in coords]
    assert not missing, f"{len(missing)} genes have no ORF coordinates, e.g. {missing[:5]}"
    genome = load_genome(a.genome)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    model = Borzoi.from_pretrained("tom-ellis-lab/yorzoi").to(device).eval()

    out = []
    with torch.no_grad():
        for i in range(0, len(genes), a.batch_size):
            seqs = [yorzoi_window(genome, coords[g], WINDOW) for g in genes[i:i + a.batch_size]]
            x = torch.stack([torch.tensor(GenomicDataset.one_hot_encode(s), dtype=torch.float32)
                             for s in seqs]).to(device)
            if device.startswith("cuda"):
                with torch.autocast(device_type="cuda"):
                    cov = untransform_then_unbin(model(x).float(), resolution=RESOLUTION)
            else:
                cov = untransform_then_unbin(model(x).float(), resolution=RESOLUTION)
            cov = cov.to(torch.float32).cpu().numpy()                       # (batch, 162, 3000)
            out += [cov[b].T.mean(axis=0) for b in range(len(seqs))]       # (162,) per gene
            if (i // a.batch_size) % 50 == 0:
                print(f"{i + len(seqs)}/{len(genes)}", flush=True)
    np.save(a.out, np.stack(out).astype(np.float32))


if __name__ == "__main__":
    main()
