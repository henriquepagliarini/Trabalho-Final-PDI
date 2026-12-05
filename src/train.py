import torch
import os
from torch.utils.data import DataLoader
import time

from dataset import KalantariHDRDataset
from model import HDRWeightEstimator
from losses import uLaW2Loss

def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Treinando em: {device}")
    
    srcDir = os.path.dirname(os.path.abspath(__file__))
    baseDir = os.path.dirname(srcDir)
    patchesDir = os.path.join(baseDir, "dataset", "patches")
    ckptDir = os.path.join(baseDir, "checkpoints")
    os.makedirs(ckptDir, exist_ok=True)
    
    epochs = 50
    batchSize = 128
    lr = 1e-4
    patchSize = 40
    
    trainDs = KalantariHDRDataset(patchesDir, patchSize=patchSize, isTrain=True)
    trainLoader = DataLoader(
        trainDs,
        batch_size=batchSize,
        shuffle=True,
        num_workers=4,
        persistent_workers=True,
        pin_memory=(device.type == "cuda")
    )
    
    model = HDRWeightEstimator().to(device)
    criterion = uLaW2Loss(u=5000.0)
    optmizer = torch.optim.Adam(model.parameters(), lr=lr)
    
    bestLoss = float("inf")
    startTime = time.time()
    
    for epoch in range(1, epochs + 1):
        model.train()
        runningLoss = 0.0
        epochStart = time.time()
        
        for inp, hdr in trainLoader:
            inp = inp.to(device)
            hdr = hdr.to(device)
            
            optmizer.zero_grad()
            pred = model(inp)
            loss = criterion(pred, hdr)
            loss.backward()
            optmizer.step()
            
            runningLoss += loss.item() * inp.size(0)
        
        epochLoss = runningLoss / len(trainDs)
        elapsed = time.time() - epochStart
        print(f"Época {epoch:3d}/{epochs} | Loss: {epochLoss:.6f} | Tempo: {elapsed:.1f}s")
        
        if epochLoss < bestLoss:
            bestLoss = epochLoss
            torch.save(model.state_dict(), os.path.join(ckptDir, "hdr_we_best.pth"))
    
    torch.save(model.state_dict(), os.path.join(ckptDir, "hrd_we_last.pth"))
    totalTime = time.time() - startTime
    print(f"\nTreino concluído em {totalTime:.1f}s | Melhor Loss: {bestLoss:.6f}")
    
if __name__ == "__main__":
    train()