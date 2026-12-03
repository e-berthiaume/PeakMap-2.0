#!/usr/bin/env python
# coding: utf-8

# In[ ]:


#%pip install --upgrade --force-reinstall numpy scipy pandas h5py matplotlib pyarrow

import os
import time
import hapi
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# --- PARAMETERS ---
OMEGA_STEP = 0.01  # cm^-1 step size
WINDOW_WIDTH = 20.48  # cm^-1
N_POINTS = int(WINDOW_WIDTH / OMEGA_STEP)  # 2048
thedate= "11_22"

NUMIN = 5900.0
NUMAX = 6000.0

NUM_SAMPLES = 100  # About 50 minutes per sample
SNR = 300  # Signal to noise ratio
PATH_LENGTH = 1000.0  # Simulated path length in cm

par_filename = "06_HITEMP2020.par"
table_name = "CH4"
wing = 50.0

# --- CONVERT LOCAL PAR FILE TO HAPI DATA & HEADER (NO JSON/OS IMPORTS) ---
matching_lines = []
with open(par_filename, "r", encoding="utf-8") as f_in:
    for line in f_in:
        if len(line) >= 15:
            try:
                nu = float(line[3:15])
                if (NUMIN - wing) <= nu <= (NUMAX + wing):
                    matching_lines.append(line)
            except ValueError:
                continue

with open(f"{table_name}.data", "w", encoding="utf-8") as f_out:
    f_out.writelines(matching_lines)

header_content = f"""{{
  "table_name": "{table_name}",
  "number_of_rows": {len(matching_lines)},
  "order": [
    "molec_id", "local_iso_id", "nu", "sw", "a", "gamma_air", "gamma_self", 
    "elower", "n_air", "delta_air", "global_upper_id", "global_lower_id", 
    "local_upper_id", "local_lower_id", "ierr", "iref", "line_mixing_flag", "gp", "gpp"
  ],
  "format": {{
    "molec_id": "%2d",
    "local_iso_id": "%1d",
    "nu": "%12.6f",
    "sw": "%10.3e",
    "a": "%10.3e",
    "gamma_air": "%5.4f",
    "gamma_self": "%5.4f",
    "elower": "%10.4f",
    "n_air": "%4.2f",
    "delta_air": "%8.6f",
    "global_upper_id": "%15s",
    "global_lower_id": "%15s",
    "local_upper_id": "%15s",
    "local_lower_id": "%15s",
    "ierr": "%6s",
    "iref": "%12s",
    "line_mixing_flag": "%1s",
    "gp": "%7.2f",
    "gpp": "%7.2f"
  }},
  "type": {{
    "molec_id": "int",
    "local_iso_id": "int",
    "nu": "float",
    "sw": "float",
    "a": "float",
    "gamma_air": "float",
    "gamma_self": "float",
    "elower": "float",
    "n_air": "float",
    "delta_air": "float",
    "global_upper_id": "str",
    "global_lower_id": "str",
    "local_upper_id": "str",
    "local_lower_id": "str",
    "ierr": "str",
    "iref": "str",
    "line_mixing_flag": "str",
    "gp": "float",
    "gpp": "float"
  }},
  "default": {{
    "molec_id": 0,
    "local_iso_id": 0,
    "nu": 0.0,
    "sw": 0.0,
    "a": 0.0,
    "gamma_air": 0.0,
    "gamma_self": 0.0,
    "elower": 0.0,
    "n_air": 0.0,
    "delta_air": 0.0,
    "global_upper_id": "",
    "global_lower_id": "",
    "local_upper_id": "",
    "local_lower_id": "",
    "ierr": "",
    "iref": "",
    "line_mixing_flag": "",
    "gp": 0.0,
    "gpp": 0.0
  }}
}}"""

with open(f"{table_name}.header", "w", encoding="utf-8") as f_out:
    f_out.write(header_content)

# Initialize HAPI local engine
hapi.db_begin(".")


# --- LOAD PAR FILE FOR HITRAN PEAK LABELING ---
def load_hitran_par(filepath, nu_min, nu_max):
    colspecs = [
        (0, 2),  # molec_id
        (2, 3),  # local_iso_id
        (3, 15),  # nu (wavenumber)
        (15, 25),  # sw (line intensity)
        (25, 35),  # A (Einstein A coefficient)
        (35, 40),  # gamma_air
        (40, 45),  # gamma_self
        (45, 55),  # elower
        (55, 59),  # n_air
        (59, 67),  # delta_air
    ]
    colnames = [
        "molec_id",
        "local_iso_id",
        "nu",
        "sw",
        "a",
        "gamma_air",
        "gamma_self",
        "elower",
        "n_air",
        "delta_air",
    ]
    print(f"Loading line parameters from {filepath}...")
    df = pd.read_fwf(filepath, colspecs=colspecs, names=colnames, header=None)
    df = df[
        (df["nu"] >= nu_min - 10.0) & (df["nu"] <= nu_max + 10.0)
    ].reset_index(drop=True)
    print(
        f"Loaded {len(df)} spectral lines between {nu_min} and {nu_max} cm^-1."
    )
    return df


lines_df = load_hitran_par(par_filename, NUMIN, NUMAX)


# --- HAPI GENERATE SPECTRUM ---
def generate_spectrum(params):
    T_rand, P_rand = params

    nu, S_clean = hapi.absorptionCoefficient_Voigt(
        SourceTables=table_name,
        OmegaStep=OMEGA_STEP,
        HITRAN_units=False,
        OmegaWing=wing,
        Environment={"T": T_rand, "p": P_rand},
        GammaL="gamma_self",
    )
    valid_mask = (nu >= NUMIN) & (nu <= NUMAX)
    nu = nu[valid_mask]
    S_clean = S_clean[valid_mask] * PATH_LENGTH

    # Normalize GLOBALLY before chunking
    S_clean_norm, global_scale = normalize_spectrum(S_clean)

    S_noisy = add_realistic_noise(
        S_clean,
        snr=SNR,
        baseline_drift=False,
        shot_noise=True,
        spike_probability=0.0005,
        T_rand=T_rand,
    )
    S_noisy_norm = S_noisy / global_scale

    # Slice AFTER global normalization
    clean_windows, centers = slice_and_resample(
        nu, S_clean_norm, WINDOW_WIDTH, N_POINTS
    )
    noisy_windows, _ = slice_and_resample(
        nu, S_noisy_norm, WINDOW_WIDTH, N_POINTS
    )

    scales = [global_scale] * len(clean_windows)

    return clean_windows, noisy_windows, scales, centers
# --- NOISE AND RESAMPLING ---
def normalize_spectrum(S):
    scale = np.max(np.abs(S)) + 1e-8
    return S / scale, scale

def add_realistic_noise(S_clean, snr=30, baseline_drift=False, shot_noise=True, spike_probability=0.001, T_rand=296):
    S_noisy = S_clean.copy()
    peak_signal = np.max(S_clean)
    
    gaussian_std = peak_signal / snr
    S_noisy += np.random.normal(0, gaussian_std, S_clean.shape)
    
    if shot_noise and peak_signal > 0:
        TEF = (T_rand / 296.0)**2
        shot_noise_scale = (peak_signal * TEF) / (snr * 2.0)
        poisson_noise = np.random.poisson(np.abs(S_clean) / shot_noise_scale) * shot_noise_scale - S_clean
        S_noisy += poisson_noise * 0.3
    
    if baseline_drift:
        x = np.linspace(0, 2 * np.pi, len(S_clean))
        drift_scale_factor = T_rand / 296.0
        drift = drift_scale_factor * peak_signal * 0.02 * (
            np.random.randn() * np.sin(x * np.random.uniform(0.5, 2)) +
            np.random.randn() * np.cos(x * np.random.uniform(0.5, 2))
        )
        S_noisy += drift
    
    if spike_probability > 0:
        n_spikes = np.random.binomial(len(S_clean), spike_probability)
        spike_positions = np.random.choice(len(S_clean), n_spikes, replace=False)
        spike_amplitudes = np.random.uniform(0.5, 3) * peak_signal / snr 
        S_noisy[spike_positions] += spike_amplitudes * np.random.choice([-1, 1], n_spikes)
    
    return S_noisy

def slice_and_resample(nu, S, window_width=WINDOW_WIDTH, n_points=N_POINTS):
    windows = []
    centers_out = []

    start = nu.min()
    stop  = nu.max()
    step  = window_width / 2.0
    
    centers = np.arange(
        start + window_width / 2.0,
        stop  - window_width / 2.0,
        step
    )

    for c in centers:
        mask = (nu >= c - window_width / 2.0) & (nu < c + window_width / 2.0)
        S_win = S[mask]

        if len(S_win) >= n_points:
            S_win = S_win[:n_points]
        else:
            continue

        windows.append(S_win)
        centers_out.append(c)

    return windows, centers_out

def merge_hitran_lines(nu_peaks, sw_peaks, resolution=0.05):
    if len(nu_peaks) == 0:
        return np.array([]), np.array([])

    sort_idx = np.argsort(nu_peaks)
    nu_sorted = nu_peaks[sort_idx]
    sw_sorted = sw_peaks[sort_idx]

    merged_nu, merged_sw = [], []
    current_nu, current_sw = [nu_sorted[0]], [sw_sorted[0]]

    for nu, sw in zip(nu_sorted[1:], sw_sorted[1:]):
        if nu - current_nu[-1] < resolution:
            current_nu.append(nu)
            current_sw.append(sw)
        else:
            total_sw = np.sum(current_sw)
            merged_nu.append(np.dot(current_nu, current_sw) / total_sw)
            merged_sw.append(total_sw)
            current_nu, current_sw = [nu], [sw]

    total_sw = np.sum(current_sw)
    merged_nu.append(np.dot(current_nu, current_sw) / total_sw)
    merged_sw.append(total_sw)

    return np.array(merged_nu), np.array(merged_sw)

def get_hitran_peak_positions(nu_min, nu_max, T_rand, strength_threshold=0.01):
    mask = lines_df['nu'].between(nu_min, nu_max)
    filtered = lines_df.loc[mask]
    boltzmann = np.exp(-1.43877*filtered['elower'].to_numpy() * (1.0/T_rand - 1.0/296.0))
    sw_scaled = filtered['sw'].to_numpy() * boltzmann
    keep = sw_scaled >= (strength_threshold * np.max(sw_scaled))
    return filtered['nu'].to_numpy()[keep], sw_scaled[keep]


def label_chunk_from_hitran(chunk_center, chunk_width, T_rand, strength_threshold=0.01, resolution=0.05): # were strength threshold is the relative strength threshold multiply by it so 0.01 is 1% of strongest line in window
    nu_min = chunk_center - chunk_width / 2.0
    nu_max = chunk_center + chunk_width / 2.0
    nu_peaks, sw_peaks = get_hitran_peak_positions(nu_min, nu_max, T_rand, strength_threshold)
    nu_peaks, sw_peaks = merge_hitran_lines(nu_peaks, sw_peaks, resolution)

    n_peaks = len(nu_peaks)
    if n_peaks == 0:
        return 0, np.array([])
    elif n_peaks <= 8:
        return 1, nu_peaks
    else:
        return 2, nu_peaks


# --- MAIN RUN LOOP ---
clean_spectrums, noisy_spectrums, parameters, peak_targets = [], [], [], []

print("Generating dataset...")
for i in range(NUM_SAMPLES):
    start_time = time.perf_counter()
    rand_temp = np.random.uniform(900, 1000)
    rand_pressure = 10 ** np.random.uniform(np.log10(0.1), np.log10(1.1))
    
    clean_wins, noisy_wins, scales, centers = generate_spectrum((rand_temp, rand_pressure))

    for c_win, n_win, s, center in zip(clean_wins, noisy_wins, scales, centers):
        label, nu_peaks_abs = label_chunk_from_hitran(center, WINDOW_WIDTH, rand_temp)
        offsets = nu_peaks_abs - center

        clean_spectrums.append(c_win)
        noisy_spectrums.append(n_win)
        peak_targets.append(offsets)
        parameters.append([i, rand_temp, rand_pressure, s, center, label])
    elapsed_time = (time.perf_counter()-start_time)

    print(f"Spectrum {i+1}/{NUM_SAMPLES} processed in {elapsed_time} seconds")

# --- SAVE DATASET ---
np.savez_compressed(
    f'hitemp_methane_dataset_{thedate}.npz',
    noisy=np.array(noisy_spectrums, dtype=np.float32),
    clean=np.array(clean_spectrums, dtype=np.float32),
    params=np.array(parameters, dtype=np.float32),
    peak_offsets=np.array(peak_targets, dtype=object)
)
print("...Save complete.")


# In[ ]:



data = np.load(f"hitemp_methane_dataset_{thedate}.npz", allow_pickle=True)  # load the dataset as data

params_array = data["params"]
clean_array = data["clean"]
noisy_array = data["noisy"]
peak_offsets_array = data["peak_offsets"]

chunk_idx = 9  # Change this to inspect different chunks (0 to len(params_array)-1)

sample_i, T, P, scale, center, label = params_array[chunk_idx]
c_spectrum = clean_array[chunk_idx]
n_spectrum = noisy_array[chunk_idx]
offsets = peak_offsets_array[chunk_idx]

x_grid = np.linspace(
    center - WINDOW_WIDTH / 2, center + WINDOW_WIDTH / 2, N_POINTS
)
peak_wavenumbers = center + offsets

# 5. Plotting
plt.figure(figsize=(12, 5))
plt.plot(
    x_grid,
    n_spectrum,
    label="Noisy Spectrum",
    color="gray",
    alpha=0.7,
    linewidth=0.8,
)
plt.plot(
    x_grid,
    c_spectrum,
    label="Clean Ground Truth",
    color="crimson",
    linewidth=1.5,
)

plt.xlabel("Wavenumber (cm$^{-1}$)")
plt.ylabel("Intensity")
plt.title(
    f"Window {chunk_idx} Centered at {center:.2f} cm$^{{-1}}$ @ T: {T:.1f} K, P: {P:.2f} atm"
)
plt.legend(loc="upper right")
plt.grid(True, linestyle="--", alpha=0.5)
plt.tight_layout()
plt.savefig(f'SpectraHITEMP_{thedate}.png')
plt.show()


