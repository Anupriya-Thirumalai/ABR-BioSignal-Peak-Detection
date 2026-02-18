# Input X: (B, 4, 550) = [abr, even, odd, t_ms]
# Target Y: (B, 3, 550) = 3 Gaussian masks
# Model output: logits (B, 3, 550) (no sigmoid inside model)
# Loss: BCEWithLogitsLoss(logits, Y)

import torch
import torch.nn as nn
from dotenv import load_dotenv
import os

load_dotenv()
path=(os.environ.get('MYPATH'))
torch.manual_seed(42)


class Model(nn.Module):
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
    

# initializing my CNN model
cnn_net=Model()

# loading my data for small sample overfit
data = torch.load(path[:-4]+"train.pt", map_location="cpu")
X = data["X"].float()
Y = data["Y"].float()
meta = data["meta"]
Xb=X[:10]
Yb=Y[:10]
# i think im iitiating the loss and optimizer here
loss_fn=nn.BCEWithLogitsLoss()
opt=torch.optim.Adam(cnn_net.parameters(),lr=0.001) 

for step in range(1000):
   #computing predictions as logits and loss:
   opt.zero_grad()
   # this is forward:
   logits=cnn_net(Xb)
   assert logits.shape==Yb.shape, "logits dont match"
   #this is loss?
   loss=loss_fn(logits,Yb)
   #Backpropagation/backward
   loss.backward()
   #step
   opt.step()
   if step%100==0:
        print(f"loss at step {step}="+str(loss.item()))



for i in range(10):
     #i=4  #5,6,7,8
     for w in range(3):
        #w=2
        target_idx =torch.argmax(Yb[i,w,:])  #tensor808
        print(f"target_idx is {target_idx} for sample {i} and wave {w}")
        if target_idx==0:
            probs=torch.sigmoid(logits)
            max_prob= probs[i, w, :].max() 
            mean_prob = probs[i, w, :].mean()
            print(f"max_prob= {max_prob}")
            print(f"mean_prob={mean_prob}")
        else:
            pred_idx = torch.argmax(torch.sigmoid(logits)[i,w,:])
            print(f"pred_idx is {pred_idx} for sample {i} and wave {w}")
            print('difference in latency='+ f'for sample{i} wave {w} is '+ str(abs(pred_idx - target_idx)*0.02)+' ms')
            max_prob=torch.sigmoid(logits).max()
            print(f"max_prob= {max_prob}")
            print(f"peak probab at target index= {torch.sigmoid(logits)[i,w,target_idx]}")

probs=torch.sigmoid(logits)
probs_i = probs[i]        # (3, 550) # i is the sample index
pred_idx_wave1 = torch.argmax(probs_i[0])
torch.sigmoid(logits).max()