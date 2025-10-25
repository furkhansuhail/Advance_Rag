import torch
print("torch:", torch.__version__)
print("cuda in build:", torch.version.cuda)   # should NOT be None
print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print(torch.cuda.get_device_name(0))