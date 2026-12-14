import torch
import os
import numpy as np
import cv2 as cv

from dataset import KalantariHDRDataset
from model import HDRWeightEstimator

def tonemapDisplay(tensor):
    hdr = tensor.squeeze(0).detach().cpu().clamp(min=0.0).numpy()
    hdr = np.transpose(hdr, (1, 2, 0)).astype(np.float32)
    hdrBgr = cv.cvtColor(hdr, cv.COLOR_RGB2BGR)

    tonemap = cv.createTonemapReinhard(gamma=1.4, intensity=1.0, light_adapt=1.0, color_adapt=0.0)
    ldr = tonemap.process(hdrBgr)
    ldr = np.nan_to_num(ldr, nan=0.0, posinf=1.0, neginf=0.0)
    return (np.clip(ldr, 0.0, 1.0) * 255.0).round().astype(np.uint8)

def saveHdr(tensor, path):
    hdr = tensor.squeeze(0).detach().cpu().clamp(min=0.0).numpy()
    hdr = np.transpose(hdr, (1, 2, 0)).astype(np.float32)
    cv.imwrite(path, cv.cvtColor(hdr, cv.COLOR_RGB2BGR))

def runTest(testDir, ckptPath, outDir, estimateExposure, device):
    os.makedirs(outDir, exist_ok=True)
    testDs = KalantariHDRDataset(testDir, estimateExposure=estimateExposure)

    model = HDRWeightEstimator().to(device)
    model.load_state_dict(torch.load(ckptPath, map_location=device, weights_only=True))
    model.eval()

    with torch.no_grad():
        for idx in range(len(testDs)):
            sceneName = os.path.basename(testDs.sceneDirs[idx])
            sceneOutDir = os.path.join(outDir, sceneName)
            os.makedirs(sceneOutDir, exist_ok=True)

            inp, trueHdr = testDs[idx]
            inpBatch = inp.unsqueeze(0).to(device)
            predHdr = model(inpBatch)

            saveHdr(predHdr, os.path.join(sceneOutDir, "pred.hdr"))
            cv.imwrite(os.path.join(sceneOutDir, "pred.png"), tonemapDisplay(predHdr))
            cv.imwrite(os.path.join(sceneOutDir, "groundtruth.png"), tonemapDisplay(trueHdr))

            print(f"[{idx + 1:2d}/{len(testDs)}] {sceneName} salvo em {sceneOutDir}")
            
def test():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Testando em: {device}")

    srcDir = os.path.dirname(os.path.abspath(__file__))
    baseDir = os.path.dirname(srcDir)
    testDir = os.path.join(baseDir, "dataset", "Test", "EXTRA")
    ckptDir = os.path.join(baseDir, "checkpoints")
    resultsDir = os.path.join(baseDir, "results")
    
    configs = [
        ("sem_estimar", False, "hdr_we_sem_estimar_best.pth"),
        ("estimar", True, "hdr_we_estimar_best.pth")
    ]

    for folderName, estimateExposure, ckptName in configs:
        print(f"\n=== Testando: {folderName} ===")
        ckptPath = os.path.join(ckptDir, ckptName)
        outDir = os.path.join(resultsDir, folderName)
        runTest(testDir, ckptPath, outDir, estimateExposure, device)

            
    print(f"\nTodos os resultados salvos em: {resultsDir}")
            
if __name__ == "__main__":
    test()