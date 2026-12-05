import os
import torch

from dataset import KalantariHDRDataset
from train import train
from test import test

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Rodando em: {device}")
    
    srcDir = os.path.dirname(os.path.abspath(__file__))
    baseDir = os.path.dirname(srcDir)
    
    trainDir = os.path.join(baseDir, "dataset", "Training")
    patchesDir = os.path.join(baseDir, "dataset", "patches")
    
    if not os.path.exists(os.path.join(patchesDir, "ldrs.npy")):
        ds = KalantariHDRDataset(trainDir)
        ds.prepare_patches(patchesDir, patchSize=40, stride=20, threshold=0.5)
        print(f"Total de cenas encontradas: {len(ds)}")
    else:
        print("Patches já encontrados em disco, pulando preparação.")
    
    train()
    test()