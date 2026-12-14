import torch

# Avoid oversubscribing a laptop CPU for tiny test tensors.
torch.set_num_threads(1)
