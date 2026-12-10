"""Genome and ORF-coordinate helpers for the DNA representations (Shorkie, Yorzoi).

Reference genome: S. cerevisiae R64-1-1 (Ensembl Fungi release 110,
Saccharomyces_cerevisiae.R64-1-1.dna.toplevel.fa). ORF coordinates: SGD_features.tab, whose
start/end are 1-based, inclusive and given in the ORF's own 5'->3' direction (for Crick-strand
ORFs start > end).
"""
import numpy as np
import pandas as pd

ARABIC_TO_ROMAN = {str(i): r for i, r in enumerate(
    ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI", "XII", "XIII", "XIV", "XV", "XVI"], start=1)}
_COMPLEMENT = str.maketrans("ACGTN", "TGCAN")


def revcomp(seq):
    return seq.translate(_COMPLEMENT)[::-1]


def load_genome(path):
    """{chromosome (roman numeral): upper-case sequence}."""
    genome, chrom, buf = {}, None, []
    with open(path) as f:
        for line in f:
            line = line.rstrip("\n")
            if line.startswith(">"):
                if chrom is not None:
                    genome[chrom] = "".join(buf).upper()
                chrom, buf = line[1:].split()[0], []
            else:
                buf.append(line)
    if chrom is not None:
        genome[chrom] = "".join(buf).upper()
    return genome


def load_gene_coords(sgd_features, genes):
    """gene -> dict(chrom, atg_pos, orf_end, strand) for nuclear ORFs."""
    sgd = pd.read_csv(sgd_features, sep="\t", header=None, dtype=str,
                      names=["sgdid", "type", "qualifier", "name", "gene_name", "alias", "c6", "c7", "chrom",
                             "start", "end", "strand", "c12", "date1", "date2", "desc"])
    orf = sgd[sgd["type"] == "ORF"].set_index("name")
    coords = {}
    for g in genes:
        if g not in orf.index:
            continue
        row = orf.loc[g]
        if row["chrom"] not in ARABIC_TO_ROMAN:
            continue
        coords[g] = dict(chrom=ARABIC_TO_ROMAN[row["chrom"]], atg_pos=int(row["start"]),
                         orf_end=int(row["end"]), strand=row["strand"])
    return coords


def fetch_forward(genome, chrom, start0, end0):
    """genome[chrom][start0:end0) with N-padding outside the chromosome."""
    s = genome[chrom]
    L = len(s)
    pad_l, pad_r = max(0, -start0), max(0, end0 - L)
    a, b = max(0, start0), min(L, end0)
    return ("N" * pad_l) + (s[a:b] if b > a else "") + ("N" * pad_r)


def yorzoi_window(genome, coord, window=4992):
    """Window centred on the ATG, in the gene's sense direction (Crick-strand windows are
    reverse-complemented), so that the ATG is at the same local index for every gene."""
    center = window // 2
    atg0 = coord["atg_pos"] - 1
    if coord["strand"] == "W":
        start0 = atg0 - center
        return fetch_forward(genome, coord["chrom"], start0, start0 + window)
    start0 = atg0 - (window - 1 - center)
    return revcomp(fetch_forward(genome, coord["chrom"], start0, start0 + window))


def shorkie_window(genome, coord, window=16384, bin_size=128):
    """Forward-strand window centred on the ORF midpoint, and the first and last 128-bp bins
    that overlap the ORF."""
    g0 = min(coord["atg_pos"], coord["orf_end"]) - 1
    g1 = max(coord["atg_pos"], coord["orf_end"])
    start0 = (g0 + g1) // 2 - window // 2
    seq = fetch_forward(genome, coord["chrom"], start0, start0 + window)
    n_bins = window // bin_size
    bin_lo = max(0, (g0 - start0) // bin_size)
    bin_hi = min(n_bins - 1, (g1 - 1 - start0) // bin_size)
    return seq, int(bin_lo), int(bin_hi)
