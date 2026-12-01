import glob
import os
import cv2 as cv
import numpy as np
import random
import itertools
from torch.utils.data import Dataset

COLORS_PERMS = list(itertools.permutations([0, 1, 2]))

class KalantariHDRDataset(Dataset):
    def __init__(self, dataDir='./', patchSize=40, isTrain=True):
        self.dataDir = dataDir;
        self.sceneDirs = sorted([d for d in glob.glob(os.path.join(dataDir, "*")) if os.path.isdir(d)])
        self.isTrain = isTrain
        
        if not self.sceneDirs:
            raise ValueError(f"Nenhuma pasta encontrada em {dataDir}.")
    
    def __len__(self):
        return len(self.sceneDirs)
    
    def _readTif(self, path):
        img = cv.imread(path, cv.IMREAD_UNCHANGED)
        
        if img is None:
            raise FileNotFoundError(f"Erro ao abrir TIF: {path}")
        
        img = cv.cvtColor(img, cv.COLOR_BGR2RGB)
        
        if img.dtype == np.uint16:
            img = img.astype(np.float32) / 65535.0
        else:
            img = img.astype(np.float32) / 255.0
        
        return np.clip(img, 0.0, 1.0)
    
    def _readExposure(self, path):
        with open(path, "r") as f:
            evs = [float(line.strip()) for line in f if line.strip()]
        return [2.0 ** (ev - evs[0]) for ev in evs]
    
    def _readHdr(self, path):
        hdr = cv.imread(path, cv.IMREAD_ANYDEPTH | cv.IMREAD_COLOR)
        if hdr is None:
            raise FileNotFoundError(f"Erro ao abrir HDR: {path}")
        
        hdr = cv.cvtColor(hdr, cv.COLOR_BGR2RGB).astype(np.float32)
        return np.maximum(hdr, 0.0)
    
    def _augment(self, ldrs, trueHdr):
        
        flip = False
        dgr = 0
        # 0, 90, 180 e 270 graus
        k = random.randint(0, 3)
        if k > 0:
            ldrs = [np.rot90(img, k) for img in ldrs]
            trueHdr = np.rot90(trueHdr, k)
            dgr = k
        
        # 50% de chande de flipar horizontal
        if random.random() < 0.5:
            ldrs = [np.fliplr(img) for img in ldrs]
            trueHdr = np.fliplr(trueHdr)
            flip = True
            
        # Escolhe uma permutação para trocar os canais rgb
        perm = random.choice(COLORS_PERMS)
        ldrs = [img[:, :, perm].copy() for img in ldrs]
        trueHdr = trueHdr[:, :, perm].copy()
        
        return ldrs, trueHdr, flip, dgr
        
    def __getitem__(self, idx):
        sceneDir = self.sceneDirs[idx]
        
        tifPaths = sorted(glob.glob(os.path.join(sceneDir, "*.tif")))
        txtPath = glob.glob(os.path.join(sceneDir, "*.txt"))[0]
        hdrPath = glob.glob(os.path.join(sceneDir, "*.hdr"))[0]
        
        ldrs = [self._readTif(i) for i in tifPaths[:3]]
        times = self._readExposure(txtPath)
        trueHdr = self._readHdr(hdrPath)
        
        if self.isTrain:
            ldrs, trueHdr, flip, dgr = self._augment(ldrs, trueHdr)
            
        # Lineariza as 3 exposições: H_i = (I_i ^ 2.2) / t_i
        hdrInputs = [(img ** 2.2) / t for img, t in zip(ldrs, times)]
        
        inp = np.concatenate(ldrs + hdrInputs, axis=2)
        
        return inp, trueHdr, flip, dgr