import torch
import math
import torch.nn as nn

def tonemappedULaw(hdr, u=5000.0):
    hdr = torch.clamp(hdr, min=0)
    return torch.log(1.0 + u * hdr) / math.log(1.0 + u)

class uLaW2Loss(nn.Module):
    def __init__(self, u=5000.0):
        super().__init__()
        self.u = u
        self.mse = nn.MSELoss()
        
    def forward(self, predHdr, trueHdr):
        predT = tonemappedULaw(predHdr, self.u)
        trueHdrT = tonemappedULaw(trueHdr, self.u)
        return self.mse(predT, trueHdrT)