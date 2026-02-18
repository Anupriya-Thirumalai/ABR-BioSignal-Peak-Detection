
""" GOAL:
Correct peak presence detection
Correct latency estimation
Later amplitude estimation """

import torch
import torch.nn as nn
from torch.utils.data import DataLoader,TensorDataset
import matplotlib.pyplot as plt
from dotenv import load_dotenv
from sklearn import metrics
import os
import dotenv
load_dotenv()
path=(os.environ.get('MYPATH'))

def metric_before_postprocessing(Y, Y_pred):
    true_label=[]; pred_max_prob=[]
    absent_probs=[]; present_probs=[]
    for ii in range(len(Y)):
       for ww in range(3):
          pred_max_prob.append(Y_pred[ii,ww,:].max())
          if Y[ii, ww, :].max() == 0:
             true_label.append(0)
             absent_probs.append(pred_max_prob[-1])
          else:
             true_label.append(1)
             present_probs.append(pred_max_prob[-1])               
    
    #plotting the probabilities to estimate the threshold
    plt.figure()
    plt.title('Probabilites of peak occurrence from validation set')
    plt.hist(present_probs, bins=50, alpha=0.5, label="present in true_label")
    plt.hist(absent_probs, bins=50, alpha=0.5, label="absent in true_label")
    plt.legend()         
    plt.savefig('Peak_Probability_of_validation_set.png',dpi=300, bbox_inches="tight")
    plt.show()
    
    # 0.2 seems like a good point. now calculating metrics:
    Threshold_for_pred= 0.2
    pred_label=[1 if pmax>=Threshold_for_pred else 0 for pmax in pred_max_prob]
    recall = metrics.recall_score(true_label, pred_label)
    confusion_matrix = metrics.confusion_matrix(true_label, pred_label) 
    accuracy=metrics.accuracy_score(true_label,pred_label)
    f1 = metrics.f1_score(true_label, pred_label) 
    precision = metrics.precision_score(true_label, pred_label) 
    return confusion_matrix, recall, precision, f1


def regression_matrix():

        






# load data here:
# loading original data:
data= torch.load(path[:-4]+"val.pt", map_location="cpu")
Y=data["Y"]
X = data["X"]
# Now loading the prediction probabilites:
data_pred= torch.load(path[:-4]+"val_results.pt", map_location="cpu")
Y_pred = data_pred["probs"]
meta = data_pred["meta"]


# correct peak presence detection:
for ii in range(len(Y)):
   for ww in range(3):
       if Y[ii][ww].mean()==0: #then take the corresponding prob and plot it
           plt.plot(Y_pred[ii][ww].mean())
plt.show()


