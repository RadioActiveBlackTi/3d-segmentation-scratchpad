
## 🚀 Quick Start 

```bash
# 1. Env Creation
conda create -n segmentation python=3.10 -y
conda activate segmentation

# 2. Install Torch for CUDA 12.4
pip install torch==2.5.1 torchvision torchaudio --index-url [https://download.pytorch.org/whl/cu124](https://download.pytorch.org/whl/cu124)

# 3. Install spconv
pip install spconv-cu124

# 4. Some utilities
pip install fvcore iopath open3d trimesh numpy scipy pandas scikit-learn tqdm pyyaml tensorboard matplotlib
```