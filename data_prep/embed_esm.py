"""ESM2-650M protein representations: mean of the final hidden states over all non-padding
tokens of the protein sequence (truncated to 1,022 residues).

Input: SGD protein sequences (orf_trans_all.fasta). Output: <out> (n_genes, 1280) float32 in the
order of genes.json.
"""
import argparse
import json

import numpy as np
import torch

MODEL = "facebook/esm2_t33_650M_UR50D"
MAX_LEN = 1022


def load_fasta(path):
    seqs, gene, buf = {}, None, []
    with open(path) as f:
        for line in f:
            line = line.rstrip("\n")
            if line.startswith(">"):
                if gene is not None:
                    seqs[gene] = "".join(buf).rstrip("*")
                gene, buf = line[1:].split()[0], []
            else:
                buf.append(line)
    if gene is not None:
        seqs[gene] = "".join(buf).rstrip("*")
    return seqs


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fasta", required=True, help="orf_trans_all.fasta")
    ap.add_argument("--genes", default="data/genes.json")
    ap.add_argument("--out", default="data/embeddings/esm.npy")
    ap.add_argument("--batch_size", type=int, default=8)
    a = ap.parse_args()

    from transformers import AutoTokenizer, EsmModel
    genes = json.load(open(a.genes))
    seqs = load_fasta(a.fasta)
    missing = [g for g in genes if g not in seqs]
    assert not missing, f"{len(missing)} genes have no protein sequence, e.g. {missing[:5]}"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = EsmModel.from_pretrained(MODEL).to(device).eval()

    out = []
    with torch.no_grad():
        for i in range(0, len(genes), a.batch_size):
            batch = [seqs[g][:MAX_LEN] for g in genes[i:i + a.batch_size]]
            enc = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=MAX_LEN + 2)
            enc = {k: v.to(device) for k, v in enc.items()}
            h = model(**enc).last_hidden_state
            mask = enc["attention_mask"].unsqueeze(-1).float()
            out.append(((h * mask).sum(1) / mask.sum(1).clamp(min=1)).cpu().numpy())
            if (i // a.batch_size) % 50 == 0:
                print(f"{i + len(batch)}/{len(genes)}", flush=True)
    np.save(a.out, np.concatenate(out).astype(np.float32))


if __name__ == "__main__":
    main()
