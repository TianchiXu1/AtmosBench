# Data and model assets

Use the [latest camera-ready source release](https://github.com/TianchiXu1/AtmosBench/releases/latest). Download the paired arrays from the [AtmosBench dataset release v1.0.0](https://github.com/TianchiXu1/AtmosBench/releases/tag/v1.0.0) and the three PhysicalSDC checkpoints from the [weight release v1.1.3](https://github.com/TianchiXu1/AtmosBench/releases/tag/v1.1.3). The [reproducibility guide](code/REPRODUCIBILITY.md) maps experiments to the released inputs and paper results.

| Asset | Release | Contents | Local destination |
| --- | --- | --- | --- |
| AtmosBench native arrays | v1.0.0 | `E01.tar` through `E48.tar`, containing 36,288 ATB–BC pairs in 72,576 NumPy files | Download to `atmosbench/data/<split>/` and extract in `atmosbench/` |
| AtmosBench archive metadata | v1.0.0 | `archives.csv` and `checksums.csv`, with archive paths, byte sizes and SHA-256 hashes | `atmosbench/` |
| Model weights | v1.1.3 | Three PhysicalSDC `.pt` files listed in the [checkpoint roster](code/assets/checkpoints.csv) | `code/checkpoints/` |
| Checkpoint integrity | v1.1.3 | `checkpoint_checksums.csv`, with byte sizes and SHA-256 hashes for the released inference checkpoints | `code/checkpoints/` |
| Independent observational data | Provider archives | Provider products and granule rosters | See the [source and acquisition guide](atmosbench/SOURCES.md) |

## Stream a pair from Hugging Face

The [Hub dataset](https://huggingface.co/datasets/abiesssssss/AtmosBench) groups the same ATB and BC arrays by item ID. The default Parquet tables contain one row per pair. The `json` field gives the original input and target paths. The [WebDataset archives](https://huggingface.co/datasets/abiesssssss/AtmosBench/tree/main/data) preserve the native NPY files. Install `datasets` and `numpy` to stream one pair.

```python
from datasets import load_dataset
import numpy as np

pairs = load_dataset("abiesssssss/AtmosBench", split="test", streaming=True)
example = next(iter(pairs))
atb = np.asarray(example["atb.npy"], dtype=np.float32)
bc = np.asarray(example["bc.npy"], dtype=np.float32)
print(example["json"]["item_id"], atb.shape, bc.shape)
```

Expect `E02_355_0000 (200, 200) (200, 200)`. For the native file layout used by the training and evaluation scripts, follow the archive instructions below.

## Download and verify test data

Run from the repository root. This selects the four test events. Set `atmosbench_split=train` for training, `atmosbench_split=validation` for validation or `atmosbench_split=all` for all 48 events. Test-only downloads are about 1 GB. A complete download plus extraction needs about 24 GB of storage.

```bash
(
  set -eu
  cd atmosbench
  atmosbench_url=https://github.com/TianchiXu1/AtmosBench/releases/download/v1.0.0
  atmosbench_split=test
  curl -fL --retry 3 -O "$atmosbench_url/archives.csv"
  curl -fL --retry 3 -O "$atmosbench_url/checksums.csv"

  while IFS=, read -r event split path bytes sha256; do
    [ "$event" = EID ] && continue
    if [ "$atmosbench_split" = all ] || [ "$split" = "$atmosbench_split" ]; then
      mkdir -p "$(dirname "$path")"
      curl -fL --retry 3 -o "$path.part" "$atmosbench_url/$event.tar"
      mv "$path.part" "$path"
    fi
  done < archives.csv

  python verify_dataset.py --archives archives.csv --split "$atmosbench_split"
  while IFS=, read -r event split path bytes sha256; do
    [ "$event" = EID ] && continue
    if [ "$atmosbench_split" = all ] || [ "$split" = "$atmosbench_split" ]; then
      tar -xf "$path"
    fi
  done < archives.csv
  python verify_dataset.py --arrays arrays --split "$atmosbench_split" --checksums checksums.csv
)
```

The [data card](atmosbench/README.md) describes the array format. The [paired-file inventory](atmosbench/pair_inventory.csv) lists the canonical ATB and BC paths.

## Download PhysicalSDC weights

The three PhysicalSDC weights correspond to the three matched seeds in Table 1. Each run uses the epoch with the lowest validation macro log MAE. Use the listed IDs for evaluation. The command line also accepts the original release filenames.

| Model ID | Seed | Selected epoch | Local file |
| --- | ---: | ---: | --- |
| `physicalsdc_run1` | 20260710 | 9 | [`physicalsdc_run1.pt`](https://github.com/TianchiXu1/AtmosBench/releases/download/v1.1.3/physicalsdc_run1.pt) |
| `physicalsdc_run2` | 20260714 | 8 | [`physicalsdc_run2.pt`](https://github.com/TianchiXu1/AtmosBench/releases/download/v1.1.3/physicalsdc_run2.pt) |
| `physicalsdc_run3` | 20260718 | 7 | [`physicalsdc_run3.pt`](https://github.com/TianchiXu1/AtmosBench/releases/download/v1.1.3/physicalsdc_run3.pt) |

Run from the repository root to download and verify the three checkpoints.

```bash
(
  set -eu
  mkdir -p code/checkpoints
  cd code/checkpoints
  atmosbench_url=https://github.com/TianchiXu1/AtmosBench/releases/download/v1.1.3
  curl -fL --retry 3 -O "$atmosbench_url/checkpoint_checksums.csv"
  while IFS=, read -r model checkpoint bytes digest original_digest seed epoch; do
    [ "$model" = model_id ] && continue
    curl -fL --retry 3 -o "$checkpoint.part" "$atmosbench_url/$checkpoint"
    printf '%s  %s\n' "$digest" "$checkpoint.part" | shasum -a 256 -c -
    mv "$checkpoint.part" "$checkpoint"
  done < checkpoint_checksums.csv
)
```

The release files contain the selected trained state dictionaries and inference metadata. `checkpoint_checksums.csv` gives the SHA-256 of each download and, where recorded, the SHA-256 of the original training file. The [checkpoint roster](code/assets/checkpoints.csv) identifies the three available models. The additional model configurations in `code/configs/evaluation.json` document paper experiments and can be evaluated with a compatible checkpoint obtained separately. See the [paper results](results/README.md) for reported baseline and ablation summaries, the [code guide](code/README.md) for inference and evaluation, and the [data and weights license](atmosbench/LICENSE-DATA.md) for reuse terms.
