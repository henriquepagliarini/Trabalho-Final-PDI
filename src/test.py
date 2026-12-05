import torch
import os
import numpy as np
import cv2 as cv

from dataset import KalantariHDRDataset
from model import HDRWeightEstimator

def tensorToUint8Bgr(tensor):
    img = tensor.squeeze(0).detach().cpu().clamp(0.0, 1.0).numpy()
    img = np.transpose(img, (1, 2, 0))
    img = (img * 255.0).round().astype(np.uint8)
    return cv.cvtColor(img, cv.COLOR_RGB2BGR)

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
    
def test():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Testando em: {device}")

    srcDir = os.path.dirname(os.path.abspath(__file__))
    baseDir = os.path.dirname(srcDir)
    testDir = os.path.join(baseDir, "dataset", "Test", "EXTRA")
    ckptPath = os.path.join(baseDir, "checkpoints", "hdr_we_best.pth")
    outDir = os.path.join(baseDir, "results")
    os.makedirs(outDir, exist_ok=True)

    testDs = KalantariHDRDataset(testDir, isTrain=False)

    model = HDRWeightEstimator().to(device)
    model.load_state_dict(torch.load(ckptPath, map_location=device, weights_only=True))
    model.eval()
    
    with torch.no_grad():
        for idx in range(len(testDs)):
            sceneName = os.path.basename(testDs.sceneDirs[idx])
            inp, trueHdr = testDs[idx]
            
            inpBatch = inp.unsqueeze(0).to(device)
            trueHdrBatch = trueHdr.unsqueeze(0).to(device)
            
            predHdr = model(inpBatch)

            saveHdr(predHdr, os.path.join(outDir, f"{sceneName}_pred.hdr"))
            
            refLdr = inpBatch[:, 3:6, :, :]
            imgRef = tensorToUint8Bgr(refLdr)
            imgPred = tonemapDisplay(predHdr)
            hdr = tonemapDisplay(trueHdrBatch)

            comparison = np.hstack([imgRef, imgPred, hdr])
            cv.imwrite(os.path.join(outDir, f"{sceneName}_comp.png"), comparison)
            print(f"[{idx + 1:2d}/{len(testDs)}] {sceneName} salva.")
            
    print(f"Imagens salvas em: {outDir}")
            
if __name__ == "__main__":
    test()