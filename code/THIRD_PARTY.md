# Third-party restoration architectures

## Main experiment

The [PhysicalSDC encoding](src/atb_encoding.py) adds the log deficit of a positive lidar return below the signal floor. The [PyTorch retrieval network](src/retrieval_backbone.py) implements the multiscale architecture adapted from [AdaIR](https://arxiv.org/abs/2403.14614) by Yuning Cui and colleagues. It uses channel-wise attention, spectral conditioning and a normalized backscatter readout. The authors trained the released weights from scratch on AtmosBench.

The network is self-contained. It preserves the checkpoint parameter names, initialization order and six- or seven-channel input layouts used for the matched comparisons. The standalone AdaIR baseline in Table 3 uses its own input configuration. The optional PromptIR and DATPRL-IR comparisons use external code.

## Source revisions

| Architecture | Source revision | License and use |
|---|---|---|
| AdaIR | [c-yn/AdaIR](https://github.com/c-yn/AdaIR/tree/ccb8b98e49614e07badd0641e5163fa7635c2f02) | MIT. Architecture reference for the bundled retrieval network. See the notice below. |
| PromptIR | [va1shn9v/PromptIR at `106159a`](https://github.com/va1shn9v/PromptIR/tree/106159a) | Academic Public License. Obtain the original source under its noncommercial terms. |
| DATPRL-IR | [GuangluDong0728/DATPRL-IR at `5de5764`](https://github.com/GuangluDong0728/DATPRL-IR/tree/5de5764) | Obtain the original source and keep its license with it. Verify the architecture files against their retained SHA-256 values. |

To obtain the PromptIR and DATPRL-IR source for training or evaluation, run these commands from `code/`.

```bash
git clone https://github.com/va1shn9v/PromptIR.git third_party/PromptIR
git -C third_party/PromptIR checkout --detach 106159ab809101f2e25b6714195cd6fa9a938d36
(cd third_party/PromptIR && shasum -a 256 -c ../../assets/promptir_source.sha256)

git clone https://github.com/GuangluDong0728/DATPRL-IR.git third_party/DATPRL-IR
git -C third_party/DATPRL-IR checkout --detach 5de5764
(cd third_party/DATPRL-IR && shasum -a 256 -c ../../assets/datprl_source.sha256)
```

Upstream image-restoration weights target a different task. Use the [PhysicalSDC checkpoints](../ASSETS.md#download-physicalsdc-weights) for lidar retrieval.

## AdaIR license notice

MIT License

Copyright (c) 2024 Yuning Cui

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
