# QIBNet for histology patch classification

This binary classifier represents the same image at two complex bases, `2i` and `0.5i`. The question is whether complementary digit representations can carry useful spatial information into separate convolutional branches.

## Archived QIB histology runs

Three historical QIB histology logs preserve aggregate epoch metrics. The two timestamped series are from June 4, 2025. The table uses the final recorded test accuracy in each series.

| Series | Epochs | Last logged accuracy |
|---|---:|---:|
| [Undated series](results/histology/metrics_qib_histology.csv) | 35 | 80.51% |
| [030531](results/histology/metrics_qib_histology_20250604_030531.csv) | 50 | 84.63% |
| [172433](results/histology/metrics_qib_histology_20250604_172433.csv) | 50 | 85.05% |

The logs lack a model revision, split manifest and patient-level evaluation protocol. They cannot be attributed to the specific dual-branch implementation below or to CAMELYON17. In the 35-epoch file the loss column appears to track the error fraction. Avoid comparing loss across files or treating these figures as clinical performance.

### Trace one patch

1. [qib_utils.py](qib_utils.py) applies a Hann window and takes a two-dimensional Fourier transform of the first image channel.
2. Each branch encodes the coefficients as four-way digit indicators. The default branches use eight and sixteen digit positions.
3. [QIBNetDualBranch](qib_mnist_model.py) learns weights over the digit positions and combines the two feature maps before predicting two log probabilities.

The model expects **128 × 128 RGB input**. Although it accepts three channels, the current encoder uses the first channel and repeats its representation. That matters when interpreting color or stain sensitivity.

### Check the model with synthetic data

```python
import torch
from qib_mnist_model import QIBNetDualBranch

model = QIBNetDualBranch("cpu").eval()
with torch.no_grad():
    scores = model(torch.rand(2, 3, 128, 128))
print(scores.shape, scores.exp().sum(dim=1))
```

The output has shape `[2, 2]`. Each row of probabilities should sum to one.

### Use an existing CAMELYON17 installation

[camelyon17.py](camelyon17.py) is a new WILDS adapter for the earlier classifier. It uses the dataset's training and validation partitions and saves the checkpoint with the lowest validation loss.

```sh
python -m pip install -r requirements.txt
python camelyon17.py /path/to/wilds --batch-size 4 --epochs 1
```

The loader disables downloads. No patient images or trained weights are distributed. The synthetic check verifies dimensions and normalization only.
