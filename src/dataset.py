import glob
import os
import cv2 as cv
import numpy as np
import random
from numpy.lib.format import open_memmap
import itertools
from torch.utils.data import Dataset
import torch

COLORS_PERMS = list(itertools.permutations([0, 1, 2]))
ALL_AUGS = list(itertools.product(range(4), [False, True], COLORS_PERMS))

class KalantariHDRDataset(Dataset):
    def __init__(self, dataDir='./', patchSize=40, estimateExposure=False):
        self.dataDir = dataDir
        self.patchSize = patchSize
        self.estimateExposure = estimateExposure
        
        timesFile = "times_est.npy" if estimateExposure else "times.npy"
        timesPath = os.path.join(dataDir, timesFile)
        self.usePatches = os.path.exists(os.path.join(dataDir, timesPath))
        
        if self.usePatches:
            self.ldrsPath = os.path.join(dataDir, "ldrs.npy")
            self.hdrsPath = os.path.join(dataDir, "hdrs.npy")
            self.ldrs = None
            self.hdrs = None
            
            self.times = np.load(timesPath)
            self.sceneDirs = []
        else:
            self.sceneDirs = sorted([d for d in glob.glob(os.path.join(dataDir, "*")) if os.path.isdir(d)])
            if not self.sceneDirs:
                raise ValueError(f"Nenhuma pasta encontrada em {dataDir}.")
    
    def __len__(self):
        return len(self.times) if self.usePatches else len(self.sceneDirs)
    
    def _readImage(self, path):
        img = cv.imread(path, cv.IMREAD_UNCHANGED)
        if img is None:
            raise FileNotFoundError(f"Erro ao abrir TIF: {path}")
        
        if img.ndim == 3 and img.shape[2] == 4:
            img = cv.cvtColor(img, cv.COLOR_BGRA2RGB)
        else:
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
    
    def _estimateExposure(self, ldrs, gamma=2.2):
        def pairRatio(dark, bright):
            mask = (dark > 0.1) & (dark < 0.9) & (bright > 0.1) & (bright < 0.9)
            if np.count_nonzero(mask) < 100:
                mask = (dark > 0.05) & (dark < 0.95) & (bright > 0.05) & (bright < 0.95)
                if np.count_nonzero(mask) < 100:
                    return 4.0

            ratios = (bright[mask] / dark[mask]) ** gamma
            return float(max(np.median(ratios), 1.0))

        t1 = 1.0
        t2 = pairRatio(ldrs[0], ldrs[1])
        t3 = t2 * pairRatio(ldrs[1], ldrs[2])
        return [t1, t2, t3]
    
    def _augment(self, patch, k, flip, perm, isStack=False):
        if k > 0:
            patch = np.rot90(patch, k)

        if flip:
            patch = np.fliplr(patch)
        
        if isStack:
            perm = list(perm) + [c + 3 for c in perm] + [c + 6 for c in perm]
        return patch[:, :, perm]
    
    def prepare_patches(self, outDir, patchSize=40, stride=20, threshold=0.5, numAugs=10):
        if self.usePatches:
            raise ValueError("Patches já estão criados.")
        
        os.makedirs(outDir, exist_ok=True)
        
        print("Contando patches válidos...")
        totalBase = 0
        for sceneDir in self.sceneDirs:
            tifPaths = sorted(glob.glob(os.path.join(sceneDir, "*.tif")))
            ref = self._readImage(tifPaths[1])
            h, w, _ = ref.shape
            for y in range(0, h - patchSize + 1, stride):
                for x in range(0, w - patchSize + 1, stride):
                    refPatch = ref[y:y + patchSize, x:x + patchSize]
                    if np.mean((refPatch < 0.1) | (refPatch > 0.9)) > threshold:
                        totalBase += 1

        totalPatches = totalBase * numAugs
        print(f"Patches base: {totalBase} | Com {numAugs} augmentations: {totalPatches} amostras")
        
        print("Gerando e gravando direto no disco...")
        ldrsMem = open_memmap(
            os.path.join(outDir, "ldrs.npy"),
            mode="w+",
            dtype=np.uint16,
            shape=(totalPatches, patchSize, patchSize, 9),
        )
        
        hdrsMem = open_memmap(
            os.path.join(outDir, "hdrs.npy"),
            mode="w+",
            dtype=np.float32,
            shape=(totalPatches, patchSize, patchSize, 3),
        )
        timesArr = np.empty((totalPatches, 3), dtype=np.float32)
        timesEstArr = np.empty((totalPatches, 3), dtype=np.float32)
        
        writeIdx = 0
        for idx, sceneDir in enumerate(self.sceneDirs, start=1):
            tifPaths = sorted(glob.glob(os.path.join(sceneDir, "*.tif")))
            txtPath = glob.glob(os.path.join(sceneDir, "*.txt"))[0]
            hdrPath = glob.glob(os.path.join(sceneDir, "*.hdr"))[0]
            
            ldrs = [self._readImage(i) for i in tifPaths[:3]]
            times = np.array(self._readExposure(txtPath), dtype=np.float32)
            timesEst = np.array(self._estimateExposure(ldrs), dtype=np.float32)
            trueHdr = self._readHdr(hdrPath)
            
            ref = ldrs[1]
            ldrStack = np.concatenate(ldrs, axis=2)
            h, w, _ = trueHdr.shape
            
            # Sorteia 10 das 48 combinações para esta cena
            sceneAugs = random.sample(ALL_AUGS, numAugs)
            
            kept = 0
            for y in range(0, h - patchSize + 1, stride):
                for x in range(0, w - patchSize + 1, stride):
                    refPatch = ref[y:y + patchSize, x:x + patchSize]
                    
                    if np.mean((refPatch < 0.1) | (refPatch > 0.9)) > threshold:
                        baseLdr = (
                            ldrStack[y:y + patchSize, x:x + patchSize] * 65535.0
                        ).round().astype(np.uint16)
                        baseHdr = trueHdr[y:y + patchSize, x:x + patchSize]
                        
                        for k, flip, perm in sceneAugs:
                            ldrsMem[writeIdx] = self._augment(baseLdr, k, flip, perm, isStack=True)
                            hdrsMem[writeIdx] = self._augment(baseHdr, k, flip, perm, isStack=False)
                            timesArr[writeIdx] = times
                            timesEstArr[writeIdx] = timesEst
                            writeIdx += 1
                            kept += 1
            
            print(f"[{idx:2d}/{len(self.sceneDirs)}] {os.path.basename(sceneDir)} -> {kept} patches")

        del ldrsMem, hdrsMem
        np.save(os.path.join(outDir, "times.npy"), timesArr)
        np.save(os.path.join(outDir, "times_est.npy"), timesEstArr)
        print(f"\nConcluído! {writeIdx} patches salvos em: {outDir}")
        
    def __getitem__(self, idx):
        if self.usePatches:
            if self.ldrs is None:
                self.ldrs = np.load(self.ldrsPath, mmap_mode="r")
                self.hdrs = np.load(self.hdrsPath, mmap_mode="r")
                
            ldrStack = self.ldrs[idx].astype(np.float32) / 65535.0
            ldrs = [ldrStack[:, :, 0:3], ldrStack[:, :, 3:6], ldrStack[:, :, 6:9]]
            trueHdr = self.hdrs[idx].astype(np.float32).copy()
            times = self.times[idx]
        else:
            sceneDir = self.sceneDirs[idx]
            exts = ("*.tif", "*.tiff", "*.png", "*.jpg", "*.jpeg")
            imgPaths = sorted(p for ext in exts for p in glob.glob(os.path.join(sceneDir, ext)))
            
            ldrs = [self._readImage(p) for p in imgPaths[:3]]
            ldrs.sort(key=lambda img: float(np.mean(img)))
            
            if self.estimateExposure:
                times = self._estimateExposure(ldrs)
            else:
                txtPath = glob.glob(os.path.join(sceneDir, "*.txt"))[0]
                times = self._readExposure(txtPath)
            
            hdrPath = glob.glob(os.path.join(sceneDir, "*.hdr"))
            trueHdr = self._readHdr(hdrPath[0]) if hdrPath else None
        
        # Transforma as imagens ldrs no domínio hdr: Hj(p) = (Ij ^ Y) / tj, onde Y = 2.2 é uma correção gamma
        hdrDomainLdrs = [(img ** 2.2) / t for img, t in zip(ldrs, times)]
        inp = np.concatenate(ldrs + hdrDomainLdrs, axis=2)
        
        inpTensor = torch.from_numpy(inp.transpose(2, 0, 1)).float()
        hdrTensor = (
            torch.from_numpy(trueHdr.transpose(2, 0, 1)).float()
            if trueHdr is not None else None
        )
        return inpTensor, hdrTensor