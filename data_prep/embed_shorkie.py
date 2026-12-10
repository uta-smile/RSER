"""Shorkie_LM DNA representations: output of the final transformer block (128 bins of 128 bp)
for a 16,384-bp forward-strand window centred on the ORF midpoint, averaged over the bins
that overlap the ORF.

Weights: shorkie_lm_model_best.h5 and shorkie_lm_params.json from
gs://seqnn-share/shorkie_models/shorkie_lm/. Requires the `baskerville` package (TensorFlow).
Output: <out> (n_genes, 384) float32 in the order of genes.json.
"""
import argparse
import contextlib
import io
import json
import os

import numpy as np

from genome_utils import load_gene_coords, load_genome, shorkie_window

WINDOW, BIN_SIZE = 16384, 128
N_SPECIES, SCEREVISIAE = 166, 114     # species-identity channels; S. cerevisiae is channel 114


def one_hot(seqs):
    lut = {"A": 0, "C": 1, "G": 2, "T": 3}
    x = np.zeros((len(seqs), len(seqs[0]), 4 + N_SPECIES), dtype=np.float32)
    for i, s in enumerate(seqs):
        for p, b in enumerate(s):
            j = lut.get(b)
            if j is not None:
                x[i, p, j] = 1.0
        x[i, :, 4 + SCEREVISIAE] = 1.0
    return x


def final_transformer_output(keras_model, n_bins):
    """The last residual Add layer with n_bins positions, i.e. the output of the final
    transformer block before the U-Net decoder."""
    adds = [l for l in keras_model.layers if l.__class__.__name__ == "Add"
            and isinstance(getattr(l, "output_shape", None), tuple)
            and len(l.output_shape) == 3 and l.output_shape[1] == n_bins]
    if not adds:
        raise RuntimeError(f"no Add layer with {n_bins} positions")
    return adds[-1]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--genome", required=True, help="Saccharomyces_cerevisiae.R64-1-1.dna.toplevel.fa")
    ap.add_argument("--sgd_features", required=True, help="SGD_features.tab")
    ap.add_argument("--weights_dir", required=True)
    ap.add_argument("--genes", default="data/genes.json")
    ap.add_argument("--out", default="data/embeddings/shorkie.npy")
    ap.add_argument("--batch_size", type=int, default=4)
    a = ap.parse_args()

    import tensorflow as tf
    from baskerville import seqnn
    genes = json.load(open(a.genes))
    coords = load_gene_coords(a.sgd_features, genes)
    missing = [g for g in genes if g not in coords]
    assert not missing, f"{len(missing)} genes have no ORF coordinates, e.g. {missing[:5]}"
    genome = load_genome(a.genome)

    params = json.load(open(os.path.join(a.weights_dir, "shorkie_lm_params.json")))
    params["model"]["num_features"] = 4 + N_SPECIES
    model = seqnn.SeqNN(params["model"])
    with contextlib.redirect_stdout(io.StringIO()):
        model.restore(os.path.join(a.weights_dir, "shorkie_lm_model_best.h5"), trunk=False, by_name=False)
    layer = final_transformer_output(model.model, WINDOW // BIN_SIZE)
    emb_model = tf.keras.Model(model.model.input, layer.output)

    out = []
    for i in range(0, len(genes), a.batch_size):
        wins = [shorkie_window(genome, coords[g], WINDOW, BIN_SIZE) for g in genes[i:i + a.batch_size]]
        emb = emb_model(one_hot([w[0] for w in wins]), training=False).numpy()
        out += [emb[b, lo:hi + 1].mean(axis=0) for b, (_, lo, hi) in enumerate(wins)]
        if (i // a.batch_size) % 50 == 0:
            print(f"{i + len(wins)}/{len(genes)}", flush=True)
    np.save(a.out, np.stack(out).astype(np.float32))


if __name__ == "__main__":
    main()
