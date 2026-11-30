import os
from dataset import KalantariHDRDataset

if __name__ == "__main__":
    srcDir = os.path.dirname(os.path.abspath(__file__))
    baseDir = os.path.dirname(srcDir)
    
    datasetType = "Training"
    ds = KalantariHDRDataset(f"{baseDir}/dataset/{datasetType}")
    print(f"Total de cenas encontradas: {len(ds)}")

    inp, gt = ds[0]
    print(f"Input  -> shape: {inp.shape} | min: {inp.min():.4f} | max: {inp.max():.4f}")
    print(f"Target -> shape: {gt.shape} | min: {gt.min():.4f} | max: {gt.max():.4f}")