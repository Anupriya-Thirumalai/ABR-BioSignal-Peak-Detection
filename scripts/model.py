import torch.nn as nn

class Model(nn.Module):
    """
    1D CNN for ABR peak detection and latency estimation.
    Input:  (batch, 4, 550) — [ABR mean, even mean, odd mean, time vector]
    Output: (batch, 3, 550) — logits for Gaussian peak masks (Waves 1, 2, 3)
    """
     
    def __init__(self):
        super().__init__()
        self.conv1=nn.Conv1d(in_channels=4,out_channels=32,kernel_size=7,padding=7//2)
        self.conv2=nn.Conv1d(in_channels=32, out_channels=32,kernel_size=7,padding=7//2)
        self.conv3=nn.Conv1d(in_channels=32,out_channels=32,kernel_size=7,padding=7//2)

        self.relu=nn.ReLU()
        self.proj=nn.Conv1d(in_channels=32,out_channels=3,kernel_size=1)

    def forward(self,x):
        x=self.conv1(x)
        x=self.relu(x)
        x=self.conv2(x)
        x=self.relu(x)
        x=self.conv3(x)
        x=self.relu(x)
        x=self.proj(x)
        return x