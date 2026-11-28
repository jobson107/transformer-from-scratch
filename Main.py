import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.optim import Adam
from torch.utils.data import TensorDataset, DataLoader

import lightning as L


# class InputEmbeddings(nn.Module):
#   def __init__(self, *args, **kwargs):
#     super().__init__(*args, **kwargs)
from Data.Dataset import load_all_datasets

train_data, val_data, test_data = load_all_datasets()

print("Training samples:", len(train_data))
print("Validation samples:", len(val_data))
print("Testing samples:", len(test_data))

print("First training sample:", train_data[0])

