print("FILE UTILS")

def check_environment():
    import torch
    import monai
    import SimpleITK as sitk
    import numpy as np

    print("PyTorch version:", torch.__version__)
    print("MONAI version:", monai.__version__)
    print("SimpleITK version:", sitk.Version())
    print("NumPy version:", np.__version__)
    print("CUDA available:", torch.cuda.is_available())


if __name__ == "__main__":
    print("ENTER MAIN")
    check_environment()