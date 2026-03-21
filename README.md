# ABR BioSignal Peak Detection

A 1D convolutional neural network for automated detection and latency estimation of auditory brainstem response (ABR) wave peaks in gerbils. The model simultaneously detects the presence and predicts the latency of all three ABR waves from a single forward pass, using multi-channel averaged waveforms as input.

---

## Background

Auditory brainstem responses are short-latency electrophysiological signals recorded from the scalp in response to acoustic stimuli. In gerbils, ABRs characteristically show three distinct waves, each reflecting sequential activation of auditory brainstem nuclei. Precise identification of wave peak latencies is essential for assessing auditory function and hearing thresholds. However manual annotation is time-consuming, subjective, and difficult to scale across large preclinical datasets.

This project builds an automated, data-driven alternative: a lightweight 1D CNN trained on real gerbil ABR recordings that detects peak presence and estimates latency for all three waves simultaneously.

---

## Model Architecture

The model takes a 4-channel input of shape `(batch, 4, timepoints)`:

- Channel 1: Mean ABR waveform (all 500 repetitions)
- Channel 2: Mean of odd repetitions
- Channel 3: Mean of even repetitions
- Channel 4: Time vector

The three input averages allow the model to implicitly assess response consistency and reduce stimulus artefact sensitivity. The time vector is included as an explicit positional channel to help the model learn timing relationships directly.

The network consists of three 1D convolutional layers (kernel size 7, 32 features each, ReLU activations) followed by a projection layer. There is no max pooling, preserving temporal resolution throughout. The model outputs three sets of logits, one per wave, each encoding both peak presence probability and predicted latency.

---

## Data and Preprocessing

Training data consists of acoustic ABR recordings from gerbils, combining published data (Thirumalai et al., Theranostics 2025) with additional unpublished recordings from the same lab.

`make_index.py` reads all animal folders from the data directory, extracts waveform file paths and manually annotated latency and amplitude values for Waves 1, 2, and 3 from accompanying MATLAB WaveDetection files, and performs a fixed animal-level train/val/test split (70/15/15) using a seeded random split. Split assignments are recorded in the index CSV alongside file paths, stimulus type (Acoustic or Opto), and all annotation values. The CSV is excluded from version control as it contains local file paths.

`preprocess.py` reads the index CSV, loads each MATLAB waveform file, and for each stimulus intensity level:
- Extracts the mean ABR waveform, odd-repetition mean, and even-repetition mean and RMS normalizes each independently
- Appends the time vector (converted from seconds to milliseconds) as a fourth input channel, giving X shape (4, 550)
- Generates Gaussian probability masks centered at annotated peak latencies  (sigma = 0.2 ms) as regression targets, giving Y shape (3, 550)
- Runs shape and finite-value assertions on every sample before including it

Each split is saved as a single `.pt` file containing stacked X and Y tensors and a metadata list with animal ID, intensity value, stimulus type, repetition rate, and annotated latencies per sample.


`toy_train.py` intentionally overfits the model on 10 training samples to verify convergence before running full training.

---

## Training

`train_full.py` trains the model on the full training set for 20 epochs. Learning curves are saved to `figures/learning_curves_with_20_epochs.png`.

`infer.py` runs inference on the validation and test sets, saves the best checkpoint to `model/best_model.pth`, and stores model parameters separately.

---

## Results

### Peak Detection (Is the wave present?)

A classification threshold of 0.2 was derived empirically by plotting the distribution of max predicted probabilities for true positive and true negative cases and identifying a separation point from the validation set.
(see `figures/Val_classification_output.png`)

**Validation set:**

| Metric | Value |
|--------|-------|
| Recall | 0.977 |
| Precision | 0.772 |
| F1 Score | 0.862 |

**Test set:**

| Metric | Value |
|--------|-------|
| Recall | 0.937 |
| Precision | 0.766 |
| F1 Score | 0.843 |

The model prioritizes high recall, as missing a real peak is more costly than a false positive in the context of auditory threshold estimation.

### Latency Estimation (Where is the peak?)

Latency error is reported as the difference between predicted and annotated peak time in milliseconds.

**Validation set:**

| Wave | Mean Error (ms) | Median Error (ms) | 90th Percentile (ms) |
|------|-----------------|-------------------|----------------------|
| Wave 1 | 0.150 | 0.060 | 0.28 |
| Wave 2 | 0.082 | 0.060 | 0.15 |
| Wave 3 | 0.177 | 0.070 | 0.30 |

**Test set:**

| Wave | Mean Error (ms) | Median Error (ms) | 90th Percentile (ms) |
|------|-----------------|-------------------|----------------------|
| Wave 1 | 0.123 | 0.040 | 0.21 |
| Wave 2 | 0.256 | 0.060 | 0.70 |
| Wave 3 | 0.190 | 0.040 | 0.52 |

Median latency errors of 0.04 to 0.07 ms across all three waves indicate sub-millisecond precision in the majority of predictions. Wave 2 shows a wider error tail on the test set, which is consistent with Wave 2 being the most variable across animals in this dataset.

### Example Predictions

The figure below shows predicted (blue) and true (red) peak labels overlaid on 
example gerbil ABR waveforms across a range of stimulus intensities. At higher 
intensities (top), all three wave peaks are clearly visible and predictions closely 
match manual annotations. At lower intensities (bottom), where wave peaks are 
physiologically small or absent, the model occasionally predicts peaks that are 
not present — a known limitation discussed in the Limitations section.

![Example predicted vs true peak labels](figures/example_true_vs_predicted_label.png)

---

## Limitations and Future Work

- At low stimulus intensities (20-30 dB), where wave peaks are physiologically absent or very small, the model occasionally predicts a peak. A signal-to-noise ratio based postprocessing step is planned to handle these edge cases more robustly.
- Amplitude extraction (e.g. P1-N1) is not yet implemented. A planned postprocessing step will use predicted peak latency as an anchor and search for the subsequent local minimum within a fixed window to estimate wave amplitude.
- The current model was trained and evaluated on gerbil acoustic ABR data only. The model has not yet been tested on optogenetically evoked ABR data, which differs in waveform morphology from acoustic ABR. Cross-paradigm generalization is a planned future evaluation.

---

## Trained Model

The trained model checkpoint (`best_model.pth`) is not included in this repository as it was trained on partially unpublished data. It is available on request. Please reach out via [LinkedIn](https://www.linkedin.com/in/anupriya-thirumalai) or open a GitHub issue.

---

## Repository Structure

```
ABR-BioSignal-Peak-Detection/
├── scripts/
│   ├── model.py            # 1D CNN architecture
│   ├── preprocess.py       # Data loading, normalization, Gaussian mask generation
│   ├── train_full.py       # Full training run
│   ├── toy_train.py        # Convergence check on small subset
│   ├── infer.py            # Inference and prediction saving
│   ├── evaluate.py         # Classification threshold + regression error metrics
│   └── make_index.py       # CSV index generation from MATLAB data folders
├── figures/
│   ├── learning_curves_with_20_epochs.png
│   ├── Val_classification_output.png
|   └── example_true_vs_predicted_label.png
├── README.md
├── .gitignore
└── LICENSE
```

---

## Dependencies

- Python 3.x
- PyTorch
- NumPy
- SciPy
- pandas
- matplotlib
- scikit-learn

---

## Author

Anupriya Thirumalai
PhD in Neuroscience, University of Göttingen
[LinkedIn](https://www.linkedin.com/in/anupriyathirumalai) | [GitHub](https://github.com/Anupriya-Thirumalai)

---

## Reference

Thirumalai et al. (2025). Theranostics. https://doi.org/10.7150/thno.104474

