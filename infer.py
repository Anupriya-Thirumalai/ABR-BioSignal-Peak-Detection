import torch
import torch.nn as nn
from torch.utils.data import DataLoader,TensorDataset
import matplotlib.pyplot as plt
from dotenv import load_dotenv
import os
import dotenv
from model import Model
load_dotenv()
path=(os.environ.get('MYPATH'))

#Set_to_test: do you want to test the test or validation sets?
test=0

if test==0:
   #data= torch.load(path[:-4]+"val.pt", map_location="cpu")
   data= torch.load(path[:-4]+"val+with_sigma_0_1.pt", map_location="cpu")  
elif test==1:
   #data= torch.load(path[:-4]+"test.pt", map_location="cpu")
   data= torch.load(path[:-4]+"test+with_sigma_0_1.pt", map_location="cpu")
X = data["X"]
Y = data["Y"]
meta = data["meta"]
# Create a tensordataset out of the data and create batches using DataLoader 
batch_s = 16
data_tds = TensorDataset(X, Y)
data_loader   = DataLoader(data_tds,batch_size=batch_s, shuffle=False, num_workers=0)

model = Model()
#model.load_state_dict(torch.load("best_model.pth"))  )  
model.load_state_dict(torch.load("best_model+with_sigma_0_1.pth")) 
model.eval()
all_probs = []

for batch_X, _ in data_loader:
    with torch.no_grad():
        logits = model(batch_X)
        probs = torch.sigmoid(logits)
        #print(probs.shape)
    all_probs.append(probs)
      

final_probs = torch.cat(all_probs, dim=0)
print(final_probs.shape)

to_save={ "probs": final_probs, "meta": meta}      

if test==0:
    torch.save(to_save, "val_preds+with_sigma_0_1.pt")
else:
    torch.save(to_save, "test_preds+with_sigma_0_1.pt")    
                    

