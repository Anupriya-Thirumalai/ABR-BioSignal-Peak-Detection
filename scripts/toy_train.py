
# Intentional overfit on 10 samples to verify model convergence before full training

# Input X: (B, 4, 550) = [abr, even, odd, t_ms]
# Target Y: (B, 3, 550) = 3 Gaussian masks
# Model output: logits (B, 3, 550) (no sigmoid inside model)
# Loss: BCEWithLogitsLoss(logits, Y)


import torch
import torch.nn as nn
from dotenv import load_dotenv
import os

from model import Model

load_dotenv()
path=(os.environ.get('MYPATH'))
torch.manual_seed(42)

# loading my data for small sample overfit
data = torch.load(path[:-4]+"train.pt", map_location="cpu")
X = data["X"].float()
Y = data["Y"].float()
Xb=X[:10]
Yb=Y[:10]

# initializing my CNN model
cnn_net=Model()

# overfitting the model now
# initializing loss function and optimizer
loss_fn=nn.BCEWithLogitsLoss()
opt=torch.optim.Adam(cnn_net.parameters(),lr=0.001) 

for step in range(1000):
      #computing predictions as logits and loss:
      opt.zero_grad()
      # this is forward:
      logits=cnn_net(Xb)
      assert logits.shape==Yb.shape, "logits dont match"

      loss=loss_fn(logits,Yb)
      #Backpropagation/backward
      loss.backward()
      #step
      opt.step()
      if step%100==0:
         print(f"loss at step {step}="+str(loss.item()))


# now validating and checking the extent of error
probs = torch.sigmoid(logits)
for i in range(10):
          for w in range(3):
             target_idx =torch.argmax(Yb[i,w,:])  
             print(f"target_idx is {target_idx} for sample {i} and wave {w}")
             if target_idx==0:
                max_prob= probs[i, w, :].max() 
                mean_prob = probs[i, w, :].mean()
                print(f"max_prob= {max_prob}")
                print(f"mean_prob={mean_prob}")
             else:
                pred_idx = torch.argmax(probs[i,w,:])
                print(f"pred_idx is {pred_idx} for sample {i} and wave {w}")
                print('difference in latency='+ f'for sample{i} wave {w} is '+ str(abs(pred_idx - target_idx)*0.02)+' ms')
                max_prob=probs.max()
                print(f"max_prob= {max_prob}")
                print(f"peak probab at target index= {probs[i,w,target_idx]}")


