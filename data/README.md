# Data

Raw data is public, open-access TCGA data from UCSC Xena. It is git-ignored (`data/` is in `.gitignore`).
`scripts/download_data.py` downloads the two small files. The expression file was downloaded manually in a browser, because the Xena hub rate-limited the script.

## `raw/`

### `tcga_RSEM_gene_tpm.gz` (740 MB)
- **What:** gene expression, one column per TCGA sample, from the UCSC Toil RNA-seq recompute (RSEM). It has 10,535 samples and 60,498 genes.
- **Source:** Xena hub `toil.xenahubs.net`, dataset `tcga_RSEM_gene_tpm`.
  - Page: https://xenabrowser.net/datapages/?dataset=tcga_RSEM_gene_tpm&host=https%3A%2F%2Ftoil.xenahubs.net
  - File: https://toil.xenahubs.net/download/tcga_RSEM_gene_tpm.gz
- **Format:** gzipped tab-separated text, genes × samples.
  - The first column `sample` holds Ensembl gene IDs with version numbers (for example `ENSG00000242268.2`).
  - The other columns are sample barcodes (for example `TCGA-19-1787-01`).
  - Values are **log2(TPM + 0.001)**, so zero expression is -9.9658. Convert to log2(TPM + 1) with `log2(2**x - 0.001 + 1)`.
- **Notes:** the matrix is transposed relative to model input (patients × genes). Samples include all types (primary, metastatic, normal). The sample type is characters 14-15 of the barcode (`01` primary, `03` primary blood, `06` metastatic, `11` solid normal).

### `TCGA_CDR_survival.tsv` (2.4 MB)
- **What:** TCGA Clinical Data Resource (TCGA-CDR) from the TCGA PanCanAtlas, with curated survival endpoints and clinical variables. It has 12,591 samples from 11,081 patients and 33 cancer types.
- **Source:** Xena hub `pancanatlas.xenahubs.net`, file `Survival_SupplementalTable_S1_20171025_xena_sp`.
  - File: https://pancanatlas.xenahubs.net/download/Survival_SupplementalTable_S1_20171025_xena_sp
  - Original publication: Liu et al., Cell 2018, "An Integrated TCGA Pan-Cancer Clinical Data Resource to Drive High-Quality Survival Outcome Analytics".
- **Format:** tab-separated text, one row per sample (barcode in `sample`, patient in `_PATIENT`).
- **Key columns:**
  - `cancer type abbreviation` (ACC, BRCA, ...).
  - Covariates: `age_at_initial_pathologic_diagnosis`, `gender`, `ajcc_pathologic_tumor_stage`.
  - Survival endpoints: `OS`/`OS.time`, `PFI`/`PFI.time` (event flag 0/1 and time in days). `DSS` and `DFI` are also present but not planned for use.
- **Notes:** event counts vary a lot by cancer type, and several types have fewer than 50 OS events. LAML has no PFI events (0). Stage is missing or not applicable for some cancer types.

### `gencode.v23.annotation.gene.probemap` (3.2 MB)
- **What:** map from Ensembl gene ID to gene symbol and genomic location for the 60,498 genes in the expression matrix (GENCODE v23 annotation).
- **Source:** Xena hub `toil.xenahubs.net`, file `probeMap/gencode.v23.annotation.gene.probemap`.
  - File: https://toil.xenahubs.net/download/probeMap/gencode.v23.annotation.gene.probemap
- **Format:** tab-separated text with columns `id` (Ensembl ID with version), `gene` (symbol), `chrom`, `chromStart`, `chromEnd`, `strand`.
- **Notes:** gene symbols are not unique, so key on `id`.

## `processed/` (built by `scripts/build_patient_table.py`)

One primary tumor per patient (barcode type `01`, or `03` for LAML) with both expression and clinical data: 9,337 patients, 33 cancer types. Rows are indexed by patient ID in both files, in the same order.

- **`expression.parquet`** (705 MB): patients x 60,498 genes (Ensembl IDs with versions), float32, **log2(TPM + 1)**. Gene selection and z-scoring are not applied here, because they use training-split statistics only.
- **`clinical.parquet`**: `sample` (barcode), `cancer_type`, `age`, `gender`, `stage`, `site` (tissue source site, from the barcode), `OS`, `OS.time`, `PFI`, `PFI.time`.

## Joining the files
Expression columns and CDR `sample` share the same TCGA barcode. Keep primary tumors only (`01`, plus `03` for LAML) and one sample per patient, as set out in the project plan.
