"""
Builds the master index CSV from raw MATLAB data directories.
Performs animal-level train/val/test split (70/15/15) and records
waveform paths, latency and amplitude annotations, stimulus type, and split assignment.
Output: make_index_peaks.csv (excluded from version control)
"""

import os
import pandas as pd
from scipy.io import loadmat
from sklearn.model_selection import train_test_split
from dotenv import load_dotenv
load_dotenv()
# get animal_id, path_mat, stim_type, lat_1,lat_2,lat_3, split 

path=(os.environ.get('MYPATH'))

animal_id,stim_type,path_mat_waveform=[],[],[]
lat_w1_ms,lat_w2_ms,lat_w3_ms,split=[],[],[],[]
amp_w1,amp_w2,amp_w3=[],[],[]

full_paths=[path,os.path.join(path,'oABR_Negative')]

for full_p in full_paths:
    # 70% train, 30% temp
    train, temp = train_test_split([a for a in os.listdir(full_p) if a.startswith('GAT')],
                                   test_size=0.30, random_state=108,shuffle=True)
    # 15% val, 15% test
    val, test = train_test_split(temp,test_size=0.50, random_state=42,shuffle=True)
    for anim in os.listdir(full_p):
         if anim.startswith('GAT'):              
              for path_mat in os.listdir(os.path.join(full_p,anim)):
                 if 'WaveDetection' not in path_mat and path_mat.endswith('.mat'):
                     path_mat_waveform.append(os.path.join(full_p,anim,path_mat))
                     animal_id.append(anim)                     
                 if path_mat.endswith('WaveDetection.mat'):  
                     data=loadmat(os.path.join(full_p,anim,path_mat))
                     lat_w1_ms.append(data['Lat'][0][:])
                     lat_w2_ms.append(data['Lat'][1][:])
                     lat_w3_ms.append(data['Lat'][2][:])
                     amp_w1.append(data['Amp'][0][:])
                     amp_w2.append(data['Amp'][1][:])
                     amp_w3.append(data['Amp'][2][:])
                     if 'Acoustic' in path_mat:  
                         stim_type.append('Acoustic')
                     else:
                         stim_type.append('Opto')
                     if anim in train:
                         split.append('train')
                     elif anim in val:
                         split.append('val')
                     else:
                         split.append('test')
                        
make_index_df = pd.DataFrame({"animal_id": animal_id,"path_mat_waveform": path_mat_waveform,
                              "stim_type": stim_type,"lat_w1_ms": lat_w1_ms,"lat_w2_ms": lat_w2_ms,
                              "lat_w3_ms": lat_w3_ms,"amp_w1":amp_w1,"amp_w2":amp_w2,
                              "amp_w3":amp_w3,"split": split,})

make_index_df.to_csv(path[:-4]+"make_index_peaks.csv",index=False)                       
                        
