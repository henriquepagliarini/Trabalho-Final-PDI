import torch.nn as nn

class HDRWeightEstimator(nn.Module):
    def __init__(self):
        super().__init__()
        
        self.cnn = nn.Sequential(
            nn.Conv2d(18, 100, kernel_size=7, padding=3),
            nn.ReLU(inplace=True),
            
            nn.Conv2d(100, 100, kernel_size=5, padding=2),
            nn.ReLU(inplace=True),
            
            nn.Conv2d(100, 50, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            
            nn.Conv2d(50, 9, kernel_size=1),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        weights = self.cnn(x)
        
        a1 = weights[:, 0:3, :, :]
        a2 = weights[:, 3:6, :, :]
        a3 = weights[:, 6:9, :, :]
        
        h1 = x[:, 9:12, :, :]
        h2 = x[:, 12:15, :, :]
        h3 = x[:, 15:18, :, :]
        
        num = a1 * h1 + a2 * h2 + a3 * h3
        den = a1 + a2 + a3 + 1e-8
        predHdr = num / den
        
        return predHdr