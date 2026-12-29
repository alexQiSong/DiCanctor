"""Download raw TCGA data from UCSC Xena into data/raw (git-ignored).

Usage: python scripts/download_data.py [out_dir]
"""
import sys
import urllib.request
from pathlib import Path

TOIL = "https://toil.xenahubs.net/download"
PANCAN = "https://pancanatlas.xenahubs.net/download"
FILES = {
    # Ensembl ID -> gene symbol map
    "gencode.v23.annotation.gene.probemap": f"{TOIL}/probeMap/gencode.v23.annotation.gene.probemap",
    # TCGA-CDR: OS/PFI endpoints, cancer type, age, gender, stage
    "TCGA_CDR_survival.tsv": f"{PANCAN}/Survival_SupplementalTable_S1_20171025_xena_sp",
    # log2(TPM+0.001) RSEM expression, genes x samples (Toil recompute)
    "tcga_RSEM_gene_tpm.gz": f"{TOIL}/tcga_RSEM_gene_tpm.gz",
}
# Sample type (01 primary, 03 primary blood, 06 metastatic ...) is read from the barcode, chars 14-15.


def download(url: str, dest: Path) -> None:
    """Fetch url to dest (follows Xena's redirect to S3); skip if already present."""
    if dest.exists():
        print(f"skip {dest.name}")
        return
    print(f"get  {dest.name}")
    urllib.request.urlretrieve(url, dest.with_suffix(dest.suffix + ".part"))
    dest.with_suffix(dest.suffix + ".part").rename(dest)


if __name__ == "__main__":
    out = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent / "data" / "raw")
    out.mkdir(parents=True, exist_ok=True)
    for name, url in FILES.items():
        download(url, out / name)
    print("done ->", out)
