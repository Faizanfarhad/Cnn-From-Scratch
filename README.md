## From-Scratch CNN Experiments (PyTorch)

This repo contains my experiments building **convolutional neural networks from scratch in PyTorch**, including a manual convolution layer and training on datasets like CIFAR‑10.

### Project structure

- `from_scratch/cnn_torch.py`  
  Custom `CNN` layer that implements 2D convolution using `unfold`, manual kernel parameters, and matrix multiplication (no `nn.Conv2d` inside).

- `from_scratch/test_cnn.ipynb`  
  Jupyter notebook where I:
  - Load and inspect datasets (e.g. CIFAR‑10).
  - Wire up my `CNN` layer into a small CNN model.
  - Train and evaluate the model (including plotting loss curves and accuracy).
  - Compare behavior against standard PyTorch layers.

- `from_scratch/poollingLayer.py`  
  (Optional) pooling layer experiments.

- `requirments.txt`  
  Python dependencies used across experiments.

### Requirements

Install Python packages (preferably in a virtualenv or conda env):

```bash
pip install -r requirments.txt
```

Key libraries:

- `torch` / `torchvision` – core deep learning and vision datasets
- `numpy`, `pandas`,  `scikit-learn`
- `matplotlib`
`pytorch-ignite`, `pytorch-optimizers` for other experiments

### Running the notebook

1. Start Jupyter (or open the notebook directly in Cursor/VS Code):

   ```bash
   jupyter notebook from_scratch/test_cnn.ipynb
   ```

2. In the notebook you can:
   - Configure `device = 'cuda' if torch.cuda.is_available() else 'cpu'`.
   - Build models using the custom `CNN` layer from `cnn_torch.py`.
   - Train on CIFAR‑10 (or other datasets), and inspect shapes, feature maps, and training curves.

### Notes on performance

The custom `CNN` implementation is intentionally **not as fast** as cuDNN’s `nn.Conv2d`, because it is written in Python and uses higher‑level tensor operations. It is meant for:

- Learning how convolution works internally.
- Debugging shapes and gradients on small batches.

For faster large‑scale training, you can:

- Keep the from‑scratch `CNN` for learning and small tests.
- Add a parallel model that uses `nn.Conv2d` with the same architecture when you want to train quickly on full datasets.

### Goals

- Understand CNNs beyond the black‑box `nn.Conv2d`.
- Experiment with:
  - Manual weight initialization.
  - Custom feature map calculation (`unfold` + matmul + reshape).
  - Training dynamics (loss curves, overfitting, generalization).

This is a **learning playground**, not a production model zoo. Expect the code to prioritize clarity and experimentation over maximum speed.

