
"""
Evaluates model performance on peak detection (classification) 
and latency estimation (regression).
Amplitude estimation is planned as a future postprocessing step.
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
from dotenv import load_dotenv
from sklearn import metrics
import os


def metric_before_postprocessing(Y, Y_pred):
    """Computes classification metrics (recall, precision, F1) using a 
    threshold of 0.2 on max predicted peak probability."""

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
    return confusion_matrix, recall, precision, f1,accuracy


def regression_matrix(X,Y,Y_pred):
    """Computes mean, median, and 90th percentile latency error in ms 
    for each of the three ABR waves, using only samples where a peak is present."""
    # metric to determine latency error
    t_ms=X[0,3,:]
    error_ms_lat1,error_ms_lat2,error_ms_lat3=[],[],[]
    lat1_err_mean,lat1_err_median,lat1_err_90_prcntile=[],[],[] 
    lat2_err_mean,lat2_err_median,lat2_err_90_prcntile= [],[],[]
    lat3_err_mean,lat3_err_median,lat3_err_90_prcntile= [],[],[]
    for ii in range(len(Y)):
       for ww in range(3):
          target_idx =torch.argmax(Y[ii,ww,:])  
         
          if Y[ii, ww, :].max() > 0:
             pred_idx = torch.argmax(Y_pred[ii,ww,:])
             if ww==0:
                error_ms_lat1.append(abs(t_ms[pred_idx] - t_ms[target_idx]))
               
             elif ww==1:
                error_ms_lat2.append(abs(t_ms[pred_idx] - t_ms[target_idx]))
                
             elif ww==2:
                error_ms_lat3.append(abs(t_ms[pred_idx] - t_ms[target_idx]))
    lat1_err_mean= np.mean(error_ms_lat1)
    lat1_err_median= np.median(error_ms_lat1)      
    lat1_err_90_prcntile= np.percentile(error_ms_lat1,90)  
    lat2_err_mean= np.mean(error_ms_lat2)
    lat2_err_median= np.median(error_ms_lat2)      
    lat2_err_90_prcntile= np.percentile(error_ms_lat2,90)   
    lat3_err_mean= np.mean(error_ms_lat3)
    lat3_err_median= np.median(error_ms_lat3)      
    lat3_err_90_prcntile= np.percentile(error_ms_lat3,90)  
    return {
    "wave1": {"mean": lat1_err_mean, "median": lat1_err_median, "p90": lat1_err_90_prcntile},
    "wave2": {"mean": lat2_err_mean, "median": lat2_err_median, "p90": lat2_err_90_prcntile},
    "wave3": {"mean": lat3_err_mean, "median": lat3_err_median, "p90": lat3_err_90_prcntile},
     }  





if __name__ == "__main__":
    load_dotenv()
    path=(os.environ.get('MYPATH'))

    # load data here:
    # Set test=0 for validation, test=1 for test set.
    test=0

    if test==0:
       data= torch.load(path[:-4]+"val.pt", map_location="cpu")
       data_pred= torch.load(path[:-4]+"val_results.pt", map_location="cpu")
    elif test==1:
       data= torch.load(path[:-4]+"test.pt", map_location="cpu")    
       data_pred= torch.load(path[:-4]+"test_results.pt", map_location="cpu")

    # loading original data:
    Y=data["Y"]
    X = data["X"]
    # Now loading the prediction probabilites:
    Y_pred = data_pred["probs"]
    meta = data_pred["meta"]


    # getting results
    confusion_matrix, recall, precision, f1,accuracy= metric_before_postprocessing(Y, Y_pred)

    reg_results = regression_matrix(X, Y, Y_pred)
    
    print(f'Mean latency error for wave 1 = {reg_results["wave1"]["mean"]:.4f} ms')
    print(f'Median latency error for wave 1 = {reg_results["wave1"]["median"]:.4f} ms')
    print(f'90th percentile error for wave 1 = {reg_results["wave1"]["p90"]:.4f} ms')

    print(f'Mean latency error for wave 2 = {reg_results["wave2"]["mean"]:.4f} ms')
    print(f'Median latency error for wave 2 = {reg_results["wave2"]["median"]:.4f} ms')
    print(f'90th percentile error for wave 2 = {reg_results["wave2"]["p90"]:.4f} ms')

    print(f'Mean latency error for wave 3 = {reg_results["wave3"]["mean"]:.4f} ms')
    print(f'Median latency error for wave 3 = {reg_results["wave3"]["median"]:.4f} ms')
    print(f'90th percentile error for wave 3 = {reg_results["wave3"]["p90"]:.4f} ms')



