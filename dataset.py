import torch
from torch.utils.data import Dataset, DataLoader

class CustomDataset(Dataset):
    def __init__(self):
        # TODO: Add implemention
        pass

    def __len__(self):
        # TODO: Add implemention
        return 42
    
    def __getitem__(self, index):
        # TODO: Add implemention
        return 42, 42


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("batch_size", type=int, default=1)
    args = parser.parse_args()

    dataset = CustomDataset()
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
    )

    print(f"\nDataset length: {len(dataset)}\n")

    print("Sample batch:")
    for inputs, targets in dataloader:
        print(f" Inputs: shape {inputs.shape}, dtype {inputs.dtype}, device {inputs.device}")
        print(f"Targets: shape {targets.shape}, dtype {targets.dtype}, device {targets.device}")
        break
    print()