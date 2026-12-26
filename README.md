# AtmosBench & PhysicalSDC

**The Floor Is Not the Limit: Representing Physics-Aligned Weak LiDAR Returns**

KDD 2027 · AI for Sciences

Tianchi Xu, Yuanpeng He, Jintao Xu, Kang He, Linyu Li, Huanyao Zhang, Dongming Jin, Bohan Zhou, Wenpin Jiao, and Zhi Jin.

[Paper](https://tianchixu1.github.io/papers/PhysicalSDC.pdf) · [arXiv](https://arxiv.org/abs/2507.11085) · [Dataset](atmosbench/README.md) · [Downloads](ASSETS.md) · [Results](results/README.md) · [Citation](CITATION.cff)

How much structure can lidar recover beneath a cloud? Weak returns can still carry information. **PhysicalSDC** encodes how far a positive return falls below the nominal signal floor on a log scale. This adds one input channel and no trainable parameters to the encoding.

**AtmosBench** pairs attenuated lidar measurements with unattenuated backscatter from the same simulated atmosphere. It contains 36,288 pairs at 355 and 532 nm across 48 events. In the three matched seeds reported in Table 1, PhysicalSDC reduces log MAE by 12.45% relative to RawLog. On 12 PACE-PAX flight-days, it reduces layer-base MAE by 27.29% without fine-tuning.

**Hugging Face** · [Stream AtmosBench](https://huggingface.co/datasets/abiesssssss/AtmosBench) · PhysicalSDC [Run 1](https://huggingface.co/abiesssssss/PhysicalSDC-run1) / [Run 2](https://huggingface.co/abiesssssss/PhysicalSDC-run2) / [Run 3](https://huggingface.co/abiesssssss/PhysicalSDC-run3)

## CPU quickstart

Use Python 3.10 or 3.11 and run these commands from the repository root. The [retrieval network](code/src/retrieval_backbone.py) is included. On Linux, use the PyTorch CPU index for the first command by appending `--index-url https://download.pytorch.org/whl/cpu`. The standard wheel works on macOS.

```bash
python -m pip install torch==2.5.1
python -m pip install -r code/requirements.txt
python examples/quickstart.py
```

The quickstart evaluates `physicalsdc_run1`, one of the three released PhysicalSDC checkpoints, on eight canonical AtmosBench pairs (one per test event and wavelength). The ~2 MB sample is included, and the script downloads and verifies the ~116 MB checkpoint. Run with `--checkpoint /path/to/physicalsdc_run1.pt` to reuse a verified local copy. Expect `8 pairs, log-MAE 0.01836 dex` and a score report in `outputs/quickstart.json`. The full test split contains 3,024 pairs.

## Evaluate or train

| Task | Guide |
| --- | --- |
| Run PhysicalSDC on a curtain or all 3,024 test pairs | [Retrieval and evaluation](code/README.md#run-inference) |
| Score predictions from your own model | [Prediction format and scoring](code/PREDICTIONS.md) |
| Train PhysicalSDC or a matched baseline | [Training guide](code/README.md#train-physicalsdc) |
| Recompute supported paper tables from reported scores | [Paper results](results/README.md) |
| Prepare WRF–COSP inputs or render paired curtains | [Dataset generation](code/generation/README.md) |
| Trace a paper result to its data and configuration | [Reproducibility](code/REPRODUCIBILITY.md) |

The fixed event split contains 40 training, four validation and four reserved test events. Download the [latest camera-ready source](https://github.com/TianchiXu1/AtmosBench/releases/latest), [AtmosBench data (v1.0.0)](https://github.com/TianchiXu1/AtmosBench/releases/tag/v1.0.0), and [three PhysicalSDC checkpoints (v1.1.3)](https://github.com/TianchiXu1/AtmosBench/releases/tag/v1.1.3). The [reproducibility guide](code/REPRODUCIBILITY.md) specifies the settings and inputs for each comparison.

To recompute the supported tables from the released scores with only the Python standard library, run this command from the repository root.

```bash
python code/scripts/reproduce_tables.py --output reproduced_results
```

See [Paper results](results/README.md) for the underlying records and the scope of this calculation. Share questions or report issues through [GitHub Issues](https://github.com/TianchiXu1/AtmosBench/issues).

## Figures from the paper

<img src="figures/figure1_earthcare.png" alt="EarthCARE lidar input, PhysicalSDC (Ours) estimate, and co-orbiting radar reflectivity for orbit 02963C" width="550">

**Figure 1. Retrieval beneath cloud.** On EarthCARE orbit 02963C, co-orbiting radar provides a structural reference for the lidar-based estimate. The estimate shows structure beneath the cloud deck where the measured lidar return weakens. The radar panel uses a linear reflectivity scale, and Appendix A.1 gives the discrete lidar backscatter intervals. [PDF](figures/figure1_earthcare.pdf)

![AtmosBench generation from reanalysis and a regional weather model through paired lidar-simulator renderings](figures/figure2_atmosbench.png)

**Figure 2. AtmosBench data generation.** Two renderings of the same atmosphere produce pixel-aligned attenuated returns and unattenuated backscatter at 355 and 532 nm. The layered views illustrate the two renderings. The square thumbnails show representative 532 nm backscatter curtains. [PDF](figures/figure2_atmosbench.pdf)

![PhysicalSDC retrieval pipeline with a parameter-free encoding module, a retrieval backbone, and masked reconstruction loss](figures/figure3_physicalsdc.png)

**Figure 3. PhysicalSDC retrieval pipeline.** The parameter-free encoding supplies the seventh channel to the retrieval backbone. We train the [retrieval network](code/src/retrieval_backbone.py) from scratch on AtmosBench. See [architecture credits](code/THIRD_PARTY.md). The paired backscatter target supervises the prediction through the masked reconstruction loss. [PDF](figures/figure3_physicalsdc.pdf)

## Licenses

Original software uses the [MIT license](LICENSE). The authors' benchmark arrays and trained weights use [CC BY 4.0](atmosbench/LICENSE-DATA.md). [Upstream software](code/THIRD_PARTY.md) and [provider products](atmosbench/SOURCES.md) retain their source terms.
