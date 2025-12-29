import torch
try:
    print("CUDA available:", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))
        print("CUDA Version:", torch.version.cuda)
        print("PyTorch Version:", torch.__version__)
    else:
        print("No CUDA device found.")
except Exception as e:
    print(f"Error: {e}")
