
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader,TensorDataset
from dotenv import load_dotenv
import os
from model import Model

torch.manual_seed(42)
load_dotenv()
path=(os.environ.get('MYPATH'))

# initiating train and validation sets
#data_train = torch.load(path[:-4]+"train.pt", map_location="cpu")
data_train = torch.load(path[:-4]+"test+with_sigma_0_1.pt", map_location="cpu")
X_train = data_train["X"]
Y_train = data_train["Y"]
meta_train = data_train["meta"]

#data_val= torch.load(path[:-4]+"val.pt", map_location="cpu")
data_val = torch.load(path[:-4]+"val+with_sigma_0_1.pt", map_location="cpu")
X_val = data_val["X"]
Y_val = data_val["Y"]
meta_val = data_val["meta"]

# Create a tensordataset out of the data and create batches using DataLoader 
batch_s = 16
train_ds = TensorDataset(X_train, Y_train)
val_ds   = TensorDataset(X_val, Y_val)
train_loader = DataLoader(train_ds, batch_size=batch_s, shuffle=True,  num_workers=0)
val_loader   = DataLoader(val_ds,   batch_size=batch_s, shuffle=False, num_workers=0)


cnn_net=Model()
loss_fn=nn.BCEWithLogitsLoss()
opt=torch.optim.Adam(cnn_net.parameters(),lr=0.001) 

def run_epoch(model, data_loader,loss_fn, opt,train):
  if train==True:
      model.train()
      opt !=None
  else:
      model.eval()        
  running_loss = 0.0 
  for batch_X, batch_y in data_loader:  
    if train==True:
        opt.zero_grad()
        logits = model(batch_X)
        loss = loss_fn(logits, batch_y)
        loss.backward()
        opt.step()
    else:
        with torch.no_grad():
           logits = model(batch_X)
           loss = loss_fn(logits, batch_y)               
    #print(f'Batch Loss: {loss.item():.4f}')
    running_loss += loss.item() * batch_X.size(0)  
  epoch_loss = running_loss / len(data_loader.dataset)
  return epoch_loss
   

num_epochs=20

train_losses = []
val_losses=[]
best_epoch=int
best_val_loss=float("inf")
for epoch in range(num_epochs):
    train_epoch_loss= run_epoch(cnn_net,train_loader,loss_fn, opt,train=True)
    print(f'Epoch [{epoch+1}/{num_epochs}] Average Loss for training data: {train_epoch_loss:.4f}')
    train_losses.append(train_epoch_loss)
 
    val_epoch_loss=run_epoch(cnn_net,val_loader,loss_fn, opt=None,train=False) 
    print(f'Epoch [{epoch+1}/{num_epochs}] Average Loss for validation: {val_epoch_loss:.4f}')
    if best_val_loss>val_epoch_loss:
        best_val_loss=val_epoch_loss  
        best_epoch=epoch
        torch.save(cnn_net.state_dict(), "best_model+with_sigma_0_1.pth")  
    val_losses.append(val_epoch_loss)  
print("Train losses= ", [f"{n:.4f}" for n in train_losses])
print("validation losses= ",[f"{n:.4f}" for n in val_losses])

training_log = {
    "train_losses": train_losses,
    "val_losses": val_losses,
    "best_val_loss": best_val_loss,
    "best_epoch": best_epoch,
    "batch_size": batch_s,
    "learning_rate": 0.001,
    "num_epochs": num_epochs }
torch.save(training_log, "training_log+with_sigma_0_1.pt.pt")

plt.figure()
plt.plot(train_losses,label='train')
plt.plot(val_losses,label='val')
plt.xlabel("epoch")
plt.ylabel("loss")
plt.title("Learning curves")
plt.legend()

plt.savefig(f"learning_curves_with_{num_epochs}_epochs+with_sigma_0_1.pt.png", dpi=300, bbox_inches="tight")

plt.show()