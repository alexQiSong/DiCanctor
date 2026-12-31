# DiCanctor
DiCanctor stands for "digital cancer detector". DiCanctor is a transformer-based tool for classifying cancer types and predicting patient survival outcomes, using tissue specific expression data.    
This repository is under active development. The instructions below might not be applicable as new updates come in. 

## Setup

Needs [uv](https://docs.astral.sh/uv/) and an NVIDIA GPU with a driver that supports CUDA 13.2.
Tested on Windows 11 with an RTX 5080 Laptop GPU (16 GB), driver 617.42.

```
uv sync --locked
uv run python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

PyTorch is held at 2.15 because `torchsurv` 0.2.0 does not import with 2.16.
If `uv` reports `invalid peer certificate`, set the environment variable `UV_SYSTEM_CERTS=1`.

## Data

```
uv run python scripts/download_data.py
uv run python scripts/build_patient_table.py
```

See `data/README.md` for the sources. If the expression download is rate-limited, download that file in a browser into `data/raw/`.
