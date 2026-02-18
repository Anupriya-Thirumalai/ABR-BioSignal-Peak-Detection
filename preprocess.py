import torch
import os
import numpy as np
import pandas as pd
from scipy.io import loadmat
from dotenv import load_dotenv


# this is the rms function:
def rms_normalize(waveform, epsilon=1e-8):
   """ this does rms normalization. It has a very small epsilon value. 
   If the RMS value is lower than epsilon, then the waves are just too small. it just sends out 0s.
   If RMS values are above the epsilon, it normalises the wave by / by its RMS and returns it"""
   waveform=waveform.astype(np.float32)
   x_rms= np.sqrt(np.mean(waveform**2))
   if x_rms < epsilon:
       return np.zeros(waveform.shape).astype(np.float32)
   else:
      x_norm=waveform/x_rms
      return x_norm.astype(np.float32)


def create_gaussian_mask(t_ms,latency, sigma=0.2):
    """ This creates the gaussian mask. if the latency passed is nan, it sends out all zeros.
    if the latency passed is a number, it creates a gaussian bump at latency"""
    if np.isnan(latency):
        mask=np.zeros(len(t_ms))
    else:
        #mask=math.exp(-(((t_ms-latency)**2)/2*sigma**2))
        dt = t_ms.astype(np.float32) - np.float32(latency)
        mask = np.exp(-0.5 * (dt / np.float32(sigma)) ** 2).astype(np.float32)
    return mask

def check_sample(x,y):
    """ This function simply performs a couple of assertions 
    and raises error if conditions not met """
    assert x.shape == (4, 550), f"x shape {x.shape} does not satisfy (4,550)" # check that x should definitely have 4,550 shape before including
    assert np.isfinite(x).all(), "non-finite values in x "  #check that there are no infitie values in x
    tol= 1e-2   
    for channel in range (2):         
        r = np.sqrt(np.mean(x[channel]**2)) 
        if r > 0:
           assert abs(r - 1) < tol, f"rms was not properly for channel {channel}"
    assert y.shape == (3, 550), f"y shape {y.shape} does not satisfy (3,550)" # check that x should definitely have 3,550 shape before including
    assert np.isfinite(y).all(), "non-finite values in y"  #check that there are no infitie values in x


def preprocess_mat_files(df):
    """ takes in the path of the mat file and does this: 
      - load mat
      - extract time vector (+ convert from sec to ms)
      - extract latency array
      - extract waveform arrays
           - for each waveform index i:
               - extract as np.float32 = [all, even, odd]
               - x_norm = rms_normalize per channel
               - add time_vector in ms as the fourth channel of x so x has [4,550] indices
               - build y = gaussian masks from latencies
               - append to list 
      - returns list of samples"""
    data=loadmat(df['path_mat_waveform'])    
    time_vector=data['t'][0].astype(np.float32)
    time_vector=time_vector*1000 # converting from secs to ms
    assert time_vector.ndim == 1, f"time_vector should be 1D, got {time_vector.shape}" #assert if time vector has 1 dim
    assert len(time_vector) == 550, f"time_vector length {len(time_vector)} != 550"  #assert if the length is 550 
    #extracting latencies as arrays:
    lat1 = df['lat_w1_ms'].strip('[]')
    lat1=np.fromstring(lat1, sep=' ').astype(np.float32)
    lat2=df['lat_w2_ms'].strip('[]')
    lat2=np.fromstring(lat2, sep=' ').astype(np.float32)
    lat3=df['lat_w3_ms'].strip('[]') 
    lat3= np.fromstring(lat3, sep=' ').astype(np.float32)
    #extracting waveform arrays and looping:
    no_intensities=data['ABR'].shape[0]
    assert len(lat1) == len(lat2)== len(lat3)== no_intensities, f" shape mismatch: lengths of lat1/lat2/lat3 and no_intensities"
    x_list,y_list,meta_list=[],[],[]
    for n in range(no_intensities):
        abr=rms_normalize(data['ABR'][n]) # its getting converted to float 32 already within that function
        even=rms_normalize(data['ABReven'][n])
        odd=rms_normalize(data['ABRodd'][n])         
        x=np.vstack([abr,even,odd,time_vector])
        
        y_lat1 = create_gaussian_mask(time_vector, lat1[n],sigma=0.2)
        y_lat2 = create_gaussian_mask(time_vector, lat2[n],sigma=0.2)
        y_lat3 = create_gaussian_mask(time_vector, lat3[n],sigma=0.2)
        y=np.vstack([y_lat1,y_lat2,y_lat3])

        check_sample(x,y)
        x_list.append(x)
        y_list.append(y)               
        meta={ "animal_id": df['animal_id'], "mat_path": df['path_mat_waveform'],
              "wave_index": n, "intensity_value": float(data['Intensity'][0][n]),
              "n_intensities": no_intensities,"latencies_ms": [lat1[n],lat2[n],lat3[n]],
              "rep_rate":float(data['RepRate'][0][n]),"duration":float(data['Duration'][0][n]),
              "stim_type": df['stim_type'], "split": df['split'] }
        meta_list.append(meta)

    return x_list, y_list,meta_list


def preprocess_split(stim_type, animal_list_df):
    """ - filters CSV rows (split + stim_type)
        - loop animals
        - loop their mat files
        - call preprocess_one_mat
        - aggregates samples
        - stacks tensors
    - save everything to train.pt / val.pt / test.pt """

    x_all,y_all,meta_all=[],[],[]
    anim_list=animal_list_df['animal_id'].unique().tolist()
    for anim in anim_list:
         df_to_loop= animal_list_df.loc[(animal_list_df['animal_id']==anim) & (animal_list_df['stim_type']==stim_type)]
         for items in range(len(df_to_loop)):
              x_list,y_list,meta_list= preprocess_mat_files(df_to_loop.iloc[items])
              x_all.extend(x_list)
              y_all.extend(y_list)
              meta_all.extend(meta_list)
    
    x_np = np.stack(x_all, axis=0).astype(np.float32)  # to store as (N, 3, 550)
    y_np = np.stack(y_all, axis=0).astype(np.float32)  # to store as (N, 3, 550)

    # to convert to torch tensors
    X = torch.from_numpy(x_np)  # torch.float32
    Y = torch.from_numpy(y_np)

    # Final assertion checks
    assert X.ndim == 3 and X.shape[1:] == (4, 550)
    assert Y.ndim == 3 and Y.shape[1:] == (3, 550)
    assert X.shape[0] == Y.shape[0] == len(meta_all)
    assert torch.isfinite(X).all()
    assert torch.isfinite(Y).all()

    # the final dataset to save
    dataset = { "X": X, "Y": Y,
               "meta": meta_all}     
       
    return dataset


if __name__ == "__main__":
    load_dotenv()
    # get animal_id, path_mat, stim_type, lat_1,lat_2,lat_3, split 
    path=(os.environ.get('MYPATH'))
    
    index_file=pd.read_csv(path[:-4]+'make_index_peaks.csv')

    split_name='train'    
    stim_type='Acoustic'    

    animal_list_df= index_file.loc[(index_file['split']==split_name) & (index_file['stim_type']==stim_type)].copy()

    dataset=preprocess_split(stim_type, animal_list_df)


    out_path = path[:-4]+ f"{split_name}.pt"
    #out_path = path[:-4]+ f"{split_name}+with_sigma_0_1.pt"
    torch.save(dataset, out_path)
 