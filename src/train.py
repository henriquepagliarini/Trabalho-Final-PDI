import torch
import os
from torch.utils.data import DataLoader
import time
import gc

from dataset import KalantariHDRDataset
from model import HDRWeightEstimator
from losses import uLaW2Loss

def train(patchesDir, ckptDir, device, estimateExposure, ckptName):
    epochs = 30
    batchSize = 128
    lr = 1e-4
    patchSize = 40
    
    estimar = "COM estimativa de exposição" if estimateExposure else "SEM estimativa (exposição real)"
    print(f"\n=== Iniciando treino: {estimar} ===")
    
    trainDs = KalantariHDRDataset(patchesDir, patchSize=patchSize, estimateExposure=estimateExposure)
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
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    
    bestLoss = float("inf")
    startTime = time.time()
    
    for epoch in range(1, epochs + 1):
        model.train()
        runningLoss = 0.0
        epochStart = time.time()
        
        for inp, hdr in trainLoader:
            inp = inp.to(device)
            hdr = hdr.to(device)
            
            optimizer.zero_grad()
            pred = model(inp)
            loss = criterion(pred, hdr)
            loss.backward()
            optimizer.step()
            
            runningLoss += loss.item() * inp.size(0)
        
        epochLoss = runningLoss / len(trainDs)
        elapsed = time.time() - epochStart
        print(f"Época {epoch:3d}/{epochs} | Loss: {epochLoss:.6f} | Tempo: {elapsed:.1f}s")
        
        if epochLoss < bestLoss:
            bestLoss = epochLoss
            torch.save(model.state_dict(), os.path.join(ckptDir, ckptName))
    
    totalTime = time.time() - startTime
    print(f"Treino ({estimar}) concluído em {totalTime:.1f}s | Melhor Loss: {bestLoss:.6f}")
    del model, optimizer, trainLoader, trainDs
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    srcDir = os.path.dirname(os.path.abspath(__file__))
    baseDir = os.path.dirname(srcDir)

    trainDir = os.path.join(baseDir, "dataset", "Training")
    patchesDir = os.path.join(baseDir, "dataset", "patches")
    ckptDir = os.path.join(baseDir, "checkpoints")
    os.makedirs(ckptDir, exist_ok=True)
    
    hasPatches = (
        os.path.exists(os.path.join(patchesDir, "times.npy"))
        and os.path.exists(os.path.join(patchesDir, "times_est.npy"))
    )
    
    if not hasPatches:
        ds = KalantariHDRDataset(trainDir)
        ds.prepare_patches(patchesDir, patchSize=40, stride=20, threshold=0.5, numAugs=10)
        print(f"Total de cenas encontradas: {len(ds)}")
        del ds
        gc.collect()
    else:
        print("Patches já encontrados em disco, pulando preparação.")

    train(patchesDir, ckptDir, device, estimateExposure=False, ckptName="hdr_we_sem_estimar_best.pth")
    train(patchesDir, ckptDir, device, estimateExposure=True, ckptName="hdr_we_estimar_best.pth")