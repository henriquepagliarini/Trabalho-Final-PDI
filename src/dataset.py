import glob
import os
import cv2 as cv
import numpy as np
import random
import itertools
from torch.utils.data import Dataset
import torch

COLORS_PERMS = list(itertools.permutations([0, 1, 2]))

class KalantariHDRDataset(Dataset):
    def __init__(self, dataDir='./', patchSize=40, isTrain=True):
        self.dataDir = dataDir
        self.isTrain = isTrain
        self.patchSize = patchSize
        
        self.usePatches = os.path.exists(os.path.join(dataDir, "ldrs.npy"))
        if self.usePatches:
            self.ldrs = np.load(os.path.join(dataDir, "ldrs.npy"), mmap_mode="r")
            self.hdrs = np.load(os.path.join(dataDir, "hdrs.npy"), mmap_mode="r")
            self.times = np.load(os.path.join(dataDir, "times.npy"))
            self.sceneDirs = []
        else:
            self.sceneDirs = sorted([d for d in glob.glob(os.path.join(dataDir, "*")) if os.path.isdir(d)])
            if not self.sceneDirs:
                raise ValueError(f"Nenhuma pasta encontrada em {dataDir}.")
    
    def __len__(self):
        return len(self.times) if self.usePatches else len(self.sceneDirs)
    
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
        if not self.usePatches and self.patchSize is not None:
            h, w, _= trueHdr.shape
            x = random.randint(0, h - self.patchSize)
            y = random.randint(0, w - self.patchSize)
            ldrs = [img[x:x + self.patchSize, y:y + self.patchSize] for img in ldrs]
            trueHdr = trueHdr[x:x + self.patchSize, y:y + self.patchSize]
            
        # 0, 90, 180 e 270 graus
        k = random.randint(0, 3)
        if k > 0:
            ldrs = [np.rot90(img, k) for img in ldrs]
            trueHdr = np.rot90(trueHdr, k)
        
        # 50% de chande de flipar horizontal
        if random.random() < 0.5:
            ldrs = [np.fliplr(img) for img in ldrs]
            trueHdr = np.fliplr(trueHdr)
            
        # Escolhe uma permutação para trocar os canais rgb
        perm = random.choice(COLORS_PERMS)
        ldrs = [img[:, :, perm].copy() for img in ldrs]
        trueHdr = trueHdr[:, :, perm].copy()
        
        return ldrs, trueHdr
    
    def prepare_patches(self, outDir, patchSize=40, stride=20, threshold=0.5):
        if self.usePatches:
            raise ValueError("Patches já estão criados.")
        
        os.makedirs(outDir, exist_ok=True)
        allLdrs, allHdrs, allTimes = [], [] ,[]
        
        for idx, sceneDir in enumerate(self.sceneDirs, start=1):
            tifPaths = sorted(glob.glob(os.path.join(sceneDir, "*.tif")))
            txtPath = glob.glob(os.path.join(sceneDir, "*.txt"))[0]
            hdrPath = glob.glob(os.path.join(sceneDir, "*.hdr"))[0]
            
            ldrs = [self._readTif(i) for i in tifPaths[:3]]
            times = np.array(self._readExposure(txtPath), dtype=np.float32)
            trueHdr = self._readHdr(hdrPath)
            
            ref = ldrs[1]
            ldrStack = np.concatenate(ldrs, axis=2)
            h, w, _ = trueHdr.shape
            
            kept = 0
            for y in range(0, h - patchSize + 1, stride):
                for x in range(0, w - patchSize + 1, stride):
                    refPatch = ref[y:y + patchSize, x:x + patchSize]
                    
                    under_over_exposed = np.mean((refPatch < 0.1) | (refPatch > 0.9))
                    if under_over_exposed > threshold:
                        ldrPatch = (
                            ldrStack[y:y + patchSize, x:x + patchSize] * 65535.0
                        ).round().astype(np.uint16)
                        hdrPatch = trueHdr[y:y + patchSize, x:x + patchSize].copy()
                        
                        allLdrs.append(ldrPatch)
                        allHdrs.append(hdrPatch)
                        allTimes.append(times)
                        kept += 1
            
            print(f"[{idx:2d}/{len(self.sceneDirs)}] {os.path.basename(sceneDir)} -> {kept} patches")

        print(f"\nTotal de patches selecionados: {len(allLdrs)}")
        print("Salvando arquivos .npy...")

        np.save(os.path.join(outDir, "ldrs.npy"), np.stack(allLdrs, axis=0))
        del allLdrs
        np.save(os.path.join(outDir, "hdrs.npy"), np.stack(allHdrs, axis=0))
        del allHdrs
        np.save(os.path.join(outDir, "times.npy"), np.stack(allTimes, axis=0))

        print(f"Concluído! Patches salvos em: {outDir}")
        
    def __getitem__(self, idx):
        if self.usePatches:
            ldrStack = self.ldrs[idx].astype(np.float32) / 65535.0
            ldrs = [ldrStack[:, :, 0:3], ldrStack[:, :, 3:6], ldrStack[:, :, 6:9]]
            trueHdr = self.hdrs[idx].astype(np.float32).copy()
            times = self.times[idx]
        else:
            sceneDir = self.sceneDirs[idx]
            
            tifPaths = sorted(glob.glob(os.path.join(sceneDir, "*.tif")))
            txtPath = glob.glob(os.path.join(sceneDir, "*.txt"))[0]
            hdrPath = glob.glob(os.path.join(sceneDir, "*.hdr"))[0]
            
            ldrs = [self._readTif(i) for i in tifPaths[:3]]
            times = self._readExposure(txtPath)
            trueHdr = self._readHdr(hdrPath)
        
        if self.isTrain:
            ldrs, trueHdr = self._augment(ldrs, trueHdr)
            
        # Transforma as imagens ldrs no domínio hdr: Hj(p) = (Ij ^ Y) / tj, onde Y = 2.2 é uma correção gamma
        hdrDomainLdrs = [(img ** 2.2) / t for img, t in zip(ldrs, times)]
        
        inp = np.concatenate(ldrs + hdrDomainLdrs, axis=2)
        
        inpTensor = torch.from_numpy(inp.transpose(2, 0, 1)).float()
        hdrTensor = torch.from_numpy(trueHdr.transpose(2, 0, 1)).float()
        return inpTensor, hdrTensor