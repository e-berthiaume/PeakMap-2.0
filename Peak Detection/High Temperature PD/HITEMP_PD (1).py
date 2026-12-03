#!/usr/bin/env python
# coding: utf-8

# In[1]:


# IMPORTANT: This file takes hours to converge. Run on HPC cluster or external server if possible.
# find peaks
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks
from scipy.signal import find_peaks
from sklearn.model_selection import train_test_split
import warnings
import os

warnings.filterwarnings('ignore')

plt.rcParams['figure.figsize'] = (12, 5)

# Load Data
date = "11_22"
data = np.load(f'hitemp_methane_dataset_{date}.npz', allow_pickle=True) # input generated HITEMP data 

# deleted line that loaded the denoiser data

X_noisy = data['noisy']          # (N, WINDOW_POINTS)
Y_clean = data['clean']          # (N, WINDOW_POINTS)
params  = data['params']         # (N, 5) → [spec_idx, T, P, scale, center]

COL_SPEC_IDX = 0
COL_T        = 1
COL_P        = 2
COL_SCALE    = 3
COL_CENTER   = 4  

DX           = 0.01                        # cm^-1 per point
WINDOW_POINTS = Y_clean.shape[1]           # e.g. 2048
HALF_WIDTH    = (WINDOW_POINTS // 2) * DX  # half-width in cm^-1

print(f"Dataset : {X_noisy.shape[0]} windows, {WINDOW_POINTS} points/window")
print(f"Half-width : {HALF_WIDTH:.2f} cm^-1")
print(f"params columns : spec_idx | T | P | scale | center")


def window_wavenumber(sample_idx):
    """Return the wavenumber array for window sample_idx."""
    center = params[sample_idx, COL_CENTER]
    return np.linspace(center - HALF_WIDTH, center + HALF_WIDTH, WINDOW_POINTS)


# Peak Probability Target Generation

# Load HITRAN-grounded peak offsets saved during data generation
peak_offsets = data['peak_offsets']  # object array, variable length per chunk

def positions_to_probability_target(offsets, n_points=WINDOW_POINTS,
                                     window_width=20.48, sigma_cm=0.02):
    """
    Convert HITRAN peak offsets (cm^-1 relative to chunk center) to a
    smooth probability target. sigma_cm should match your Voigt HWHM (~0.05 cm^-1).
    """
    target = np.zeros(n_points, dtype=np.float32)
    if len(offsets) == 0:
        return target

    x_cm = np.linspace(-window_width/2, window_width/2, n_points)
    for offset in offsets:
        target += np.exp(-0.5 * ((x_cm - offset) / sigma_cm) ** 2)

    return np.clip(target / (target.max() + 1e-8), 0, 1)

print("Generating HITRAN-grounded peak probability targets...")
Y_peak_targets = np.zeros((len(Y_clean), WINDOW_POINTS), dtype=np.float32)
for i in range(len(Y_clean)):
    if i % 5000 == 0:
        print(f"  {i}/{len(Y_clean)}")
    Y_peak_targets[i] = positions_to_probability_target(peak_offsets[i])


X_peak_input = np.expand_dims(X_noisy, axis=-1).astype(np.float32)
Y_peak_targets = np.expand_dims(Y_peak_targets, axis=-1).astype(np.float32)

print(f"X_peak_input   shape : {X_peak_input.shape}")
print(f"Y_peak_targets shape : {Y_peak_targets.shape}")
assert X_peak_input.shape == Y_peak_targets.shape, \
    f"Shape mismatch: {X_peak_input.shape} vs {Y_peak_targets.shape}"
assert X_peak_input.shape[-1] == 1, "Missing channel dimension"
print("Shape check passed – ready for training.")


# Target Sanity Plot
idx = 1
wn_idx = window_wavenumber(idx)

plt.figure(figsize=(14, 6))

plt.subplot(1, 2, 1)
plt.plot(wn_idx, Y_clean[idx], label='Clean spectrum')
plt.plot(wn_idx, X_noisy[idx], label='Noisy spectrum')
plt.title(f'Clean and Noisy Spectra #{idx}')
plt.xlabel('Wavenumber (cm⁻¹)')
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(wn_idx, Y_peak_targets[idx].squeeze(), color='purple',
         label='Peak probability target')
plt.title('Ground-truth peak probability density')
plt.xlabel('Wavenumber (cm⁻¹)')
plt.legend()

plt.tight_layout()
plt.savefig(f"Noisy and clean spectra {date}")
plt.show()



# Model Definition

def build_peak_detector(n_points, filters=32, kernel_size=7, n_blocks=6): # changed n_blocks from 4 to 6 since denoiser removed...need more information
    """
    Lightweight 1-D CNN that maps a denoised spectrum → peak probability density.
    Architecture: stacked dilated conv blocks with a sigmoid output.
    """
    inputs = layers.Input(shape=(n_points, 1))
    x = inputs
    skip_outputs = []

    # Encoder: dilated convolutions to capture features at multiple scales
    for i in range(n_blocks):
        dilation = 2 ** i          # 1, 2, 4, 8, 16, 32
        residual = x
        h = layers.Conv1D(
            filters=filters,
            kernel_size=kernel_size,
            padding='same', # was casual
            dilation_rate=dilation,
            activation='relu')(x)
        h = layers.BatchNormalization()(h)
        h = layers.Conv1D(
            filters=filters,
            kernel_size=kernel_size,
            padding='same', # was casual
            dilation_rate=dilation,
            activation='relu')(h)
        h = layers.BatchNormalization()(h)
       # Project the residual to match filter count on the first block
        # (input has 1 channel, blocks have `filters` channels)
        if residual.shape[-1] != filters:
            residual = layers.Conv1D(filters, 1, padding='same')(residual)
 
        x = layers.Add()([residual, h])
        skip_outputs.append(x)
 
    # Multi-scale skip fusion: combine every dilation scale, not just the last
    x = layers.Concatenate()(skip_outputs) if len(skip_outputs) > 1 else skip_outputs[0]
 
    # Wider context / bottleneck layer
    x = layers.Conv1D(filters * 2, kernel_size=1, activation='relu')(x)
    x = layers.Dropout(0.1)(x)
 
    # Output: one probability value per point, bounded [0, 1]
    outputs = layers.Conv1D(1, kernel_size=1, activation='sigmoid')(x)
 
    return models.Model(inputs, outputs, name='peak_detector')
 

peak_model = build_peak_detector(WINDOW_POINTS)
#=-=-=--=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-==-=-=-=-=-=-=-=-=--=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-==-=-=-=-=-=-=-=-=--=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-==-=-=-=-=-=-
# Weighted MSE: penalise errors near peaks much more than baseline errors
# def weighted_mse(y_true, y_pred):
#     weight = 1.0 + 9.0 * y_true   # peak regions weighted 10x over baseline
#     return tf.reduce_mean(weight * tf.keras.losses.Huber(y_true - y_pred)) # swapped tf.square for tf.keras.losses.Huber()

# peak_model.compile(optimizer='adam', loss=weighted_mse, metrics=['mae'])
# peak_model.summary()
#=-=-=--=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-==-=-=-=-=-=-=-=-=--=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-==-=-=-=-=-=-
# Weighted Huber Loss
def weighted_huber_loss(delta=0.05, peak_weight_scale=20.0):
    def loss_fn(y_true, y_pred):
        error = y_true - y_pred 
        abs_error = tf.abs(error)
 
        quadratic = tf.minimum(abs_error, delta)
        linear = abs_error - quadratic
        huber = 0.5 * tf.square(quadratic) + delta * linear   # element-wise Huber
        weight = 1.0 + peak_weight_scale * y_true             
        weighted = weight * huber
 
        return tf.reduce_mean(weighted)
    return loss_fn

peak_model.compile(
    optimizer='adam',# remove nested function --- instead, try defineing weighted huber loss with y_true, y_pred --> 
    loss=weighted_huber_loss(delta=0.05, peak_weight_scale=20.0), # increase peak_weight_scale if still underdetecting
    metrics=['mae']
)
peak_model.summary()

# Training
es  = callbacks.EarlyStopping(patience=15, restore_best_weights=True, verbose=1)
rlp = callbacks.ReduceLROnPlateau(patience=8, factor=0.5, verbose=1)

history = peak_model.fit(
    X_peak_input, Y_peak_targets,
    validation_split=0.2,
    epochs=150,
    batch_size=32,
    callbacks=[es, rlp],
    verbose=1
)

peak_model.save(f'peak_probability_model_{date}.h5')
print("Peak model saved →", os.path.abspath(f'peak_probability_model_{date}.h5'))


# Training History Plot 
plt.figure()
plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title('Peak Detector Training History')
plt.xlabel('Epoch')
plt.ylabel('Weighted Huber Loss')
plt.legend()
plt.grid(True)
plt.savefig(f"Training History Plot {date}")
plt.show()

#----
#WINDOW_WIDTH = 20.48

plot_idx = 15 # window
actual_center = params[plot_idx, COL_CENTER] # identify window center
actual_T = params[plot_idx, COL_T] 
actual_P = params[plot_idx, COL_P]
wn = window_wavenumber(plot_idx) 

hitran_offsets = peak_offsets[plot_idx] # holds merged NITRAN line posiitions, stored as offsetes relative to the window center -- from data generation
hitran_positions = actual_center + np.asarray(hitran_offsets, dtype=float) # find the hitran positions from the offsets and the window center

cnn_input = X_noisy[plot_idx][np.newaxis, :, np.newaxis].astype(np.float32) # noisy data that we fed the model
cnn_prob = peak_model.predict(cnn_input, verbose=0).squeeze() # output probabilities 

detected_idx, _ = find_peaks(cnn_prob, height=0.3, distance=5) # now use find peaks to identify the peaks past threshold height. Required minimal horizontal distance (>= 1) in samples between neighbouring peaks.
# you can vary distance to distinguish between neighboring peaks here
cnn_positions = wn[detected_idx] # the wavenumbers for the peaks. We will use this to plot vertical lines where a peak is found

print(f"  HITRAN sticks   : {len(hitran_positions)}") # number of hitran positions in window
print(f"  CNN-detected sticks : {len(cnn_positions)}") # number of CNN detected peaks in the window


fig, (ax_spec, ax_prob) = plt.subplots( 
    2, 1, figsize=(14, 8), sharex=True,
    gridspec_kw={'height_ratios': [3, 1]}
)

# Spectra
ax_spec.plot(wn, X_noisy[plot_idx], label='Noisy spectrum', color='lightgray', alpha=0.8, lw=1)
ax_spec.plot(wn, Y_clean[plot_idx], label='Clean spectrum', color='black', lw=1.5)

spec_ymax = max(np.max(Y_clean[plot_idx]), np.max(X_noisy[plot_idx])) * 1.15

# HITRAN ground-truth sticks (green)
if len(hitran_positions) > 0:
    ax_spec.vlines(
        hitran_positions, 0, spec_ymax,
        color='lightblue', linestyle='solid', linewidth=1.5, alpha=0.8,
        label='HITRAN peak (ground truth)'
    )

# CNN-detected sticks (red), offset slightly in style so overlaps are visible
if len(cnn_positions) > 0:
    ax_spec.vlines(
        cnn_positions, 0, spec_ymax,
        color='red', linestyle='--', linewidth=1.5, alpha=0.8,
        label='CNN detected peak'
    )

ax_spec.set_ylabel('Absorption (arb. units)')
ax_spec.set_title(
    f'CH4 window @ center={actual_center:.2f} cm⁻¹  '
    f'(T={actual_T:.1f} K, P={actual_P:.3f} atm)'
)
ax_spec.legend(loc='upper right')
ax_spec.grid(True, alpha=0.3)

# Predicted probability curve underneath, for reference
ax_prob.plot(wn, cnn_prob, color='red', lw=1.5, label='CNN peak probability')
if len(hitran_positions) > 0:
    ax_prob.vlines(hitran_positions, 0, 1, color='green', linestyle=':', alpha=0.6)
if len(cnn_positions) > 0:
    ax_prob.vlines(cnn_positions, 0, 1, color='red', linestyle='--', alpha=0.4)
ax_prob.set_ylim(0, 1.05)
ax_prob.set_xlabel('Wavenumber (cm⁻¹)')
ax_prob.set_ylabel('P(peak)')
ax_prob.legend(loc='upper right')
ax_prob.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(f'Predicted probability {date}')
plt.show()
#plt.savefig('name.png')

val_start_idx = int(len(X_peak_input) * 0.8)

X_val = X_peak_input[val_start_idx:]
params_val = params[val_start_idx:]
offsets_val = peak_offsets[val_start_idx:]


def evaluate_peak_matching_f1(model, X_in, params_in, offsets_in, 
                               prob_thresh=0.3, tolerance_cm=0.05):
    y_pred_probs = model.predict(X_in, batch_size=32, verbose=0).squeeze()
    
    total_tp, total_fp, total_fn = 0, 0, 0

    for i in range(len(X_in)):
        center = params_in[i, COL_CENTER]
        wn = np.linspace(center - HALF_WIDTH, center + HALF_WIDTH, WINDOW_POINTS)
        
        gt_positions = center + np.asarray(offsets_in[i], dtype=float)
        
        det_idx, _ = find_peaks(y_pred_probs[i], height=prob_thresh, distance=5)
        pred_positions = wn[det_idx]
        
        matched_gt = set()
        fp = 0
        
        for p in pred_positions:
            if len(gt_positions) > 0:
                distances = np.abs(gt_positions - p)
                min_idx = np.argmin(distances)
                if distances[min_idx] <= tolerance_cm:
                    matched_gt.add(min_idx)
                else:
                    fp += 1
            else:
                fp += 1
                
        tp = len(matched_gt)
        fn = len(gt_positions) - tp
        
        total_tp += tp
        total_fp += fp
        total_fn += fn

    precision = total_tp / (total_tp + total_fp + 1e-8)
    recall = total_tp / (total_tp + total_fn + 1e-8)
    f1 = 2 * (precision * recall) / (precision + recall + 1e-8)

    print("\n--- Validation Peak Matching Metrics ---")
    print(f"True Positives  : {total_tp}")
    print(f"False Positives : {total_fp}")
    print(f"False Negatives : {total_fn}")
    print(f"Precision       : {precision:.4f}")
    print(f"Recall          : {recall:.4f}")
    print(f"Peak Matching F1: {f1:.4f}")
    
    return f1


val_f1 = evaluate_peak_matching_f1(peak_model, X_val, params_val, offsets_val)


# In[ ]:




