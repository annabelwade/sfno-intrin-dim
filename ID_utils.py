"""
ID_utils.py - Helper functions for the intrinsic dimension computation pipeline.

Provides utilities for:
- Config parsing and CUDA setup
- Initialization file management (random and sequential inits)
- Determining which inference runs / distance computations are still needed
- Computing pairwise distance matrices
- Computing 2NN intrinsic dimension estimates (3-fit: 100%, 90%, 80%)
- Multi-panel ID plotting (one panel per rollout step)
- SGE job array handling
"""

import os
import glob
import json
import gc
import time
import numpy as np
import torch
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
from scipy.stats import linregress


# ================================================================
# CONSTANTS
# ================================================================
SET1_INIT_DIR = "./intrinsic_dim/random_init_100_multilead"
SET2_INIT_DIR = "./intrinsic_dim/random_init_100_multilead_2"
BASE_ACTIVATIONS_DIR = "./intrinsic_dimension/activations"
BASE_DISTANCES_DIR = "./intrinsic_dimension/distances"
CONFIGS_DIR = "./intrinsic_dimension/configs"

# Known layer names for SFNO 8-block model (used when target_layers == "all")
ALL_SFNO_LAYERS = ["encoder"] + [f"blocks.{i}" for i in range(8)] + ["decoder"]


# ================================================================
# CONFIG AND SETUP
# ================================================================

def setup_cuda():
    """Print CUDA diagnostics and return the torch device."""
    is_available = torch.cuda.is_available()
    print(f"Is CUDA available? {is_available}")

    if is_available:
        gpu_count = torch.cuda.device_count()
        current_gpu = torch.cuda.current_device()
        gpu_name = torch.cuda.get_device_name(current_gpu)
        print(f"Number of GPUs available: {gpu_count}")
        print(f"Current GPU ID: {current_gpu}")
        print(f"Current GPU Name: {gpu_name}")
        print(f"Memory (VRAM): {torch.cuda.get_device_properties(current_gpu).total_memory / 1e9:.2f} GB")
    else:
        print("CUDA is not available. Running on CPU.")

    return torch.device('cuda' if is_available else 'cpu')


def load_experiment_config(experiment_number):
    """
    Load and parse experiment config JSON into a flat dictionary.

    Returns dict with keys: ema, leadtimes_days, n_steps_list, target_layers,
    n_samples, use_second_set, use_random_inits, data_years, distance_metric,
    fine_tuning_start_epoch, epochs_to_run, experiment_number.
    """
    config_path = os.path.join(CONFIGS_DIR, f'exp{experiment_number}.json')
    with open(config_path, 'r') as f:
        config = json.load(f)

    exp_params = config['experiment_setup']
    id_params = exp_params['intrinsic_dimension']
    model_params = config['model_parameters']

    return {
        'ema': exp_params['ema'],
        'leadtimes_days': exp_params['leadtimes_days'],
        'n_steps_list': [int(lt * 4) for lt in exp_params['leadtimes_days']],
        'target_layers': resolve_target_layers(id_params['layers_of_interest']),
        'n_samples': id_params.get('n_samples', 100),
        'use_second_set': id_params.get('use_second_set', False),
        'use_random_inits': id_params.get('use_random_inits', True),
        'data_years': id_params.get('data_years', None),
        'distance_metric': id_params.get('distance_metric', 'euclidean'),
        'fine_tuning_start_epoch': model_params['fine_tuning_start_epoch'],
        'epochs_to_run': parse_epochs(model_params['epochs_to_run']),
        'experiment_number': experiment_number,
    }


def parse_epochs(epochs_setting):
    """Convert epoch setting (string or list) to numpy array."""
    if epochs_setting == "odds":
        return np.arange(1, 90, 2)
    elif epochs_setting == "evens":
        return np.arange(2, 91, 2)
    elif epochs_setting == "all":
        return np.arange(1, 91, 1)
    elif isinstance(epochs_setting, list):
        return np.array(epochs_setting)
    else:
        raise ValueError(f"Unknown epochs_to_run setting: {epochs_setting}")


def resolve_target_layers(target_layers):
    """Resolve 'all' to the explicit SFNO layer name list, or return as-is."""
    if target_layers == "all":
        return ALL_SFNO_LAYERS
    return target_layers


def get_set_string(n_samples, use_second_set):
    """Return the sample-set identifier: 'set1', 'set2', or 'set1+2'."""
    if use_second_set and n_samples == 200:
        return "set1+2"
    elif use_second_set and n_samples == 100:
        return "set2"
    else:
        return "set1"


# ================================================================
# INITIALIZATION FILE MANAGEMENT
# ================================================================

def get_init_file_paths(n_samples, use_second_set, use_random_inits=True, data_years=None):
    """
    Get initialization file paths for the requested sample set(s).

    For random inits: loads pre-generated .nc files from SET1/SET2 directories.
    For sequential inits: generates files via get_sequential_initializations().

    Returns: list of file paths.
    """
    if use_random_inits:
        init_fps = []
        if n_samples == 200:
            # Both sets (200 total samples)
            init_fps += sorted(glob.glob(os.path.join(SET1_INIT_DIR, "Init_*.nc")))
            init_fps += sorted(glob.glob(os.path.join(SET2_INIT_DIR, "Init_*.nc")))
        elif use_second_set:
            init_fps = sorted(glob.glob(os.path.join(SET2_INIT_DIR, "Init_*.nc")))
        else:
            init_fps = sorted(glob.glob(os.path.join(SET1_INIT_DIR, "Init_*.nc")))
        return init_fps
    else:
        # Sequential initializations (imports utils.py from inference/ directory)
        from utils import get_sequential_initializations
        init_fps, _ = get_sequential_initializations(data_years, n_samples)
        return init_fps


def get_valid_times(init_fps):
    """
    Extract valid-time strings from initialization file paths.
    Used to filter activation files to only include samples from the correct set.
    """
    valid_times = []
    for fp in init_fps:
        _, valid_str, _ = parse_init_filename(fp)
        valid_times.append(valid_str)
    return valid_times


def parse_init_filename(init_fp):
    """
    Parse an initialization filename into its components.

    Handles two formats:
      Random inits:     Init_{init}_Valid_{valid}_nsteps{n}.nc
      Sequential inits: Initialize_{YYYY}_{MM}_{DD}T{HH}_nsteps{N}.nc

    Returns: (init_str, valid_str, n_steps)
    """
    filename = os.path.basename(init_fp)

    if '_Valid_' in filename:
        # Random init format: Init_{init}_Valid_{valid}_nsteps{n}.nc
        parts = filename.replace('.nc', '').split('_nsteps')
        time_parts = parts[0].split('_Valid_')
        init_str = time_parts[0].replace('Init_', '')
        valid_str = time_parts[1]
        n_steps = int(parts[1])
    else:
        # Sequential init format: Initialize_{YYYY}_{MM}_{DD}T{HH}_nsteps{N}.nc
        parts = filename.replace('.nc', '').split('_nsteps')
        init_str = parts[0].replace('Initialize_', '')
        n_steps = int(parts[1])
        # Compute valid time from init + n_steps * 6h
        init_dt = init_str_to_datetime(init_str)
        valid_dt = init_dt + timedelta(hours=6 * n_steps)
        valid_str = valid_dt.strftime('%Y_%m_%dT%H')

    return init_str, valid_str, n_steps


def init_str_to_datetime(init_str):
    """Convert init string like '2016_03_26T06' to a datetime object."""
    iso = init_str.replace('_', '-').replace('T-', 'T') + ":00:00"
    return datetime.fromisoformat(iso)


# ================================================================
# INFERENCE PLANNING
# ================================================================

def get_target_steps(n_steps):
    """Return the rollout steps to capture: step 1, midpoint, and final step."""
    if n_steps > 1:
        mid_step = n_steps // 2
        return sorted({1, mid_step, n_steps})
    return [1]


def determine_required_inference_runs(epoch, init_fps, layer_names,
                                       base_activations_dir, n_steps_list):
    """
    For a given epoch, identify which initialization files still need inference
    by checking which activation .pt files already exist on disk.
 
    A step is considered "missing" if ANY layer's activation file is absent.
    An init file only requires an inference run if it has at least one missing step.

    Args:
        epoch:                model checkpoint epoch number
        init_fps:             list of all initialization file paths for the requested set(s)
        layer_names:          list of hooked layer names (e.g. ['blocks.6', 'decoder'])
        base_activations_dir: root directory for saved activation files
        n_steps_list:         list of valid n_steps values derived from config leadtimes

    Returns: list of dicts, each containing:
        init_fp, init_str, valid_str, n_steps, leadtime_days,
        target_steps (all steps for this leadtime),
        missing_steps (only steps that still need to be captured),
        out_dir (activation output directory for this leadtime)
    """
    required_runs = []

    for init_fp in init_fps:
        init_str, valid_str, n_steps = parse_init_filename(init_fp)

        if n_steps not in n_steps_list:
            continue

        leadtime_days = n_steps / 4.0
        target_steps = get_target_steps(n_steps)
        out_dir = os.path.join(base_activations_dir, f"leadtime_{leadtime_days}d")

        # Check which steps have incomplete activation files
        missing_steps = []
        for step in target_steps:
            step_is_missing = False
            for layer_name in layer_names:
                filepath = os.path.join(
                    out_dir,
                    f"epoch{epoch}_{layer_name}_Valid{valid_str}_Init{init_str}_step{step}.pt"
                )
                if not os.path.exists(filepath):
                    step_is_missing = True
                    break  # Any missing layer means the whole step is missing
            if step_is_missing:
                missing_steps.append(step)

        if missing_steps:
            required_runs.append({
                'init_fp': init_fp,
                'init_str': init_str,
                'valid_str': valid_str,
                'n_steps': n_steps,
                'leadtime_days': leadtime_days,
                'target_steps': target_steps,
                'missing_steps': missing_steps,
                'out_dir': out_dir,
            })

    return required_runs


# ================================================================
# DISTANCE COMPUTATION
# ================================================================

def get_distances_dir(base_distances_dir, distance_metric, n_samples, use_second_set):
    """Build the full distances output directory: distances/{metric}/{set}/"""
    set_str = get_set_string(n_samples, use_second_set)
    return os.path.join(base_distances_dir, distance_metric, set_str)


def determine_required_distances(epoch, target_layers, leadtimes_days, distances_dir):
    """
    Check which distance matrices still need computing for a given epoch.

    Returns: list of dicts, each with:
        leadtime, step, layer, save_path, leadtime_dir
    """
    required = []
    n_steps_list = [int(lt * 4) for lt in leadtimes_days]

    for leadtime, n_steps in zip(leadtimes_days, n_steps_list):
        target_steps = get_target_steps(n_steps)
        leadtime_dir = os.path.join(distances_dir, f"leadtime_{leadtime}d")

        for step in target_steps:
            for layer in target_layers:
                save_name = f"dist_matrix_epoch{epoch}_{layer}_leadtime{leadtime}d_step{step}.pt"
                save_path = os.path.join(leadtime_dir, save_name)

                if not os.path.exists(save_path):
                    required.append({
                        'leadtime': leadtime,
                        'step': step,
                        'layer': layer,
                        'save_path': save_path,
                        'leadtime_dir': leadtime_dir,
                    })

    return required


def compute_and_save_distance_matrix(epoch, leadtime, step, layer, valid_times,
                                      activations_dir, save_path, distance_metric, device):
    """
    Load activation vectors for one (epoch, leadtime, step, layer) combination,
    compute the full pairwise distance matrix, and save to disk.

    Vectors are loaded to CPU RAM as individual tensors (no large stacked allocation).
    Distance computation moves exactly two vectors to GPU at a time: for each unique
    pair (i, j) with j > i, d(i,j) is computed once and written into both [i,j] and
    [j,i] of the output matrix. Peak VRAM is always 2 × vec_bytes regardless of N.

    - valid_times: list of valid-time strings to filter activation files (ensures correct sample set)

    Returns: (dist_matrix, timestamps) or (None, None) if no files found.
    """
    in_dir = os.path.join(activations_dir, f"leadtime_{leadtime}d")
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    # 1. Find activation files for this (epoch, layer, step)
    search_pattern = os.path.join(in_dir, f"epoch{epoch}_{layer}_*_step{step}.pt")
    act_files = sorted(glob.glob(search_pattern))

    if not act_files:
        print(f"  No activation files found for pattern: {search_pattern}")
        return None, None

    # 2. Extract timestamps and filter by valid_times (ensures correct sample set)
    timestamps = [
        os.path.basename(f).split(f"{layer}_")[1].replace(f'_step{step}.pt', '')
        for f in act_files
    ]
    filtered = [
        (t, f) for t, f in zip(timestamps, act_files)
        if t.split("_Init")[0][5:] in valid_times
    ]

    if not filtered:
        print(f"  No activation files remain after filtering by valid_times. Skipping.")
        return None, None

    timestamps, act_files = zip(*filtered)
    timestamps = list(timestamps); act_files = list(act_files); N = len(act_files)
    print(f"  Found {N} activation files. Loading vectors to CPU RAM...")

    # 3. Load all vectors to CPU RAM as a list of individual (1, D) tensors.
    #    Kept as a list (not stacked) to avoid one large contiguous CPU allocation.
    t_load_start = time.time()
    vectors_cpu = []
    for idx, file_path in enumerate(act_files):
        vec = torch.load(file_path, map_location='cpu', weights_only=True)
        vectors_cpu.append(vec)
        if (idx + 1) % 25 == 0:
            print(f"    Loaded {idx + 1}/{N} files to RAM...")

    D = vectors_cpu[0].shape[1]
    elem_size = vectors_cpu[0].element_size()
    vec_bytes = D * elem_size
    print(f"  Loaded {N} vectors in {time.time() - t_load_start:.1f}s. "
          f"Shape per vector: (1, {D}) | per-vector: {vec_bytes / 1024**2:.1f} MiB | "
          f"total CPU RAM: {N * vec_bytes / 1024**3:.2f} GiB")

    if torch.cuda.is_available() and device.type == "cuda":
        free_b, total_b = torch.cuda.mem_get_info(device)
        print(f"  GPU memory at start of distance compute: "
              f"{free_b / 1024**3:.2f} GiB free / {total_b / 1024**3:.2f} GiB total "
              f"({torch.cuda.get_device_name(device)})")

    # 4. Compute pairwise distances: two vectors on GPU at a time.
    #    For each unique pair (i, j) with j > i, d(i,j) is computed once and
    #    written into both dist_matrix[i,j] and dist_matrix[j,i]. The diagonal
    #    stays at zero (self-distance). Total pairs = N*(N-1)/2.
    n_pairs = N * (N - 1) // 2
    print(f"  Computing {n_pairs} unique pairs, 2 vectors on GPU at a time "
          f"(metric={distance_metric}, peak VRAM ≈ {2 * vec_bytes / 1024**2:.0f} MiB)...")

    dist_matrix = np.zeros((N, N), dtype=np.float32)
    t_calc_start = time.time()
    pairs_done = 0

    for i in range(N):
        v_i = vectors_cpu[i].to(device)  # one vector on GPU
        for j in range(i + 1, N):
            v_j = vectors_cpu[j].to(device)  # second vector on GPU
            if distance_metric == "cosine":
                d = (1.0 - torch.cosine_similarity(v_i, v_j, dim=-1)).item()
            else:
                d = torch.dist(v_i.squeeze(0), v_j.squeeze(0), p=2).item()
            dist_matrix[i, j] = d
            dist_matrix[j, i] = d
            del v_j
            pairs_done += 1
        del v_i
        if i % 20 == 0 or i == N - 1:
            elapsed = time.time() - t_calc_start
            print(f"    Row {i + 1}/{N} complete — {pairs_done}/{n_pairs} pairs ({elapsed:.1f}s elapsed)")

    del vectors_cpu
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 5. Sanity checks
    # With normalization and dot product on the same device (via torch.cosine_similarity),
    # the self-pair `1 - <x, x>/(||x||·||x||)` should be at machine precision.
    assert np.allclose(dist_matrix, dist_matrix.T, atol=1e-5), "Distance matrix is not symmetric!"
    assert np.all(np.abs(np.diag(dist_matrix)) < 1e-4), \
        "Diagonal of distance matrix is too far from zero!"

    # 6. Quick visual check
    df = pd.DataFrame(dist_matrix[:5, :5], index=timestamps[:5], columns=timestamps[:5])
    print(f"  Top-left 5x5 snapshot:\n{df.round(2)}")

    # 7. Save distance matrix with metadata
    save_data = {
        'distance_matrix': dist_matrix,
        'timestamps': timestamps,
        'n_epoch': epoch,
        'layer': layer,
        'leadtime_days': leadtime,
        'step': step,
    }
    torch.save(save_data, save_path)
    print(f"  Saved distance matrix to {save_path}")

    # 8. Cleanup
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return dist_matrix, timestamps


# ================================================================
# INTRINSIC DIMENSION COMPUTATION
# ================================================================

def compute_id_from_matrix(dist_matrix, timestamps):
    """
    Compute 2NN Intrinsic Dimension from a precomputed distance matrix
    using 3 regression fits (100%, 90%, 80% of sorted data).

    Returns dict with:
        '100', '90', '80':  tuples of (slope, r_squared, intercept)
        'N':                number of data points
        'x', 'y':          the regression data arrays (for plotting)
        'sorted_timestamps': timestamps sorted by mu = r2/r1
    """
    N = dist_matrix.shape[0]

    # 1. Get nearest neighbors
    # Mask the diagonal with -inf so the self-pair always sorts to column 0
    masked = dist_matrix.copy()
    np.fill_diagonal(masked, -np.inf)
    sorted_indices = np.argsort(masked, axis=1)
    r1 = np.take_along_axis(dist_matrix, sorted_indices[:, 1:2], axis=1).flatten()
    r2 = np.take_along_axis(dist_matrix, sorted_indices[:, 2:3], axis=1).flatten()
    r1 = np.maximum(r1, 1e-10)
    r2 = np.maximum(r2, 1e-10)

    # 2. Compute mu = r2/r1, sort, take log
    mu_sort_indices = np.argsort(r2 / r1)
    mu = (r2 / r1)[mu_sort_indices]
    x = np.log(mu)
    sorted_timestamps = np.array(timestamps)[mu_sort_indices]

    N_points = x.shape[0]

    # 3. Formulate x and y for linear regression (drop last to avoid log(0))
    k_indices = np.arange(1, N_points + 1)
    x = x[:-1]
    k_indices = k_indices[:-1]
    y = -np.log(1 - (k_indices / N_points))
    N_fit = len(x)

    # 4. Three regression fits
    slope_100, int_100, r_100, _, _ = linregress(x, y)

    idx_90 = int(0.90 * N_fit)
    slope_90, int_90, r_90, _, _ = linregress(x[:idx_90], y[:idx_90])

    idx_80 = int(0.80 * N_fit)
    slope_80, int_80, r_80, _, _ = linregress(x[:idx_80], y[:idx_80])

    return {
        '100': (slope_100, r_100**2, int_100),
        '90':  (slope_90,  r_90**2,  int_90),
        '80':  (slope_80,  r_80**2,  int_80),
        'N': N_points,
        'x': x,
        'y': y,
        'sorted_timestamps': sorted_timestamps,
    }


# ================================================================
# PLOTTING
# ================================================================

def create_multipanel_id_plot(step_results, epoch, layer, leadtime,
                               distance_metric, set_str,
                               figs_dir, job_id, task_id):
    """
    Create a multi-panel figure with one subplot per rollout step.

    Args:
        step_results: list of (step, id_results_dict) tuples
        epoch:           epoch number
        layer:           layer name
        leadtime:        leadtime in days
        distance_metric: 'euclidean' or 'cosine'
        set_str:         'set1', 'set2', or 'set1+2'
        figs_dir:        output directory for figures
        job_id:          SGE JOB_ID string (or None)
        task_id:         1-indexed task ID
    """
    n_panels = len(step_results)
    if n_panels == 0:
        return

    fig, axes = plt.subplots(1, n_panels, figsize=(7 * n_panels, 6), squeeze=False)
    axes = axes[0]  # squeeze=False gives 2D array; take the single row

    for panel_idx, (step, res) in enumerate(step_results):
        ax = axes[panel_idx]
        x = res['x']
        y = res['y']
        sorted_timestamps = res['sorted_timestamps']

        # --- Color points by initialization time ---
        init_datetimes = []
        for t in sorted_timestamps:
            init_part = t.split('Init')[1]
            iso_str = init_part.replace('_', '-').replace('T-', 'T')
            if len(iso_str) == 13:
                iso_str += ":00:00"
            init_datetimes.append(datetime.fromisoformat(iso_str))

        t_floats = [dt.timestamp() for dt in init_datetimes]
        cmap = plt.get_cmap('viridis')
        t_min, t_max = min(t_floats), max(t_floats)

        if t_min == t_max:
            colors = [cmap(0.5)] * len(x)
            norm = plt.Normalize(t_min - 1, t_max + 1)
        else:
            norm = plt.Normalize(t_min, t_max)
            colors = [cmap(norm(t)) for t in t_floats[:-1]]  # x has N-1 points

        ax.scatter(x, y, c=colors, s=15, alpha=0.5, edgecolors='none')

        # --- Plot 3 regression lines ---
        slope_100, r2_100, int_100 = res['100']
        slope_90,  r2_90,  int_90  = res['90']
        slope_80,  r2_80,  int_80  = res['80']

        ax.plot(x, int_100 + slope_100 * x, color='red', linestyle='-',
                label=f'100%: ID={slope_100:.2f}, $R^2$={r2_100:.3f}', linewidth=2)
        ax.plot(x, int_90 + slope_90 * x, color='orange', linestyle='--',
                label=f'90%: ID={slope_90:.2f}, $R^2$={r2_90:.3f}', linewidth=2)
        ax.plot(x, int_80 + slope_80 * x, color='green', linestyle=':',
                label=f'80%: ID={slope_80:.2f}, $R^2$={r2_80:.3f}', linewidth=2)

        ax.set_xlabel(r'$\ln(\mu)$')
        ax.set_ylabel(r'$-\ln(1 - k/N)$')

        data_range = (min(init_datetimes).strftime('%Y-%m-%d'),
                      max(init_datetimes).strftime('%Y-%m-%d'))
        ax.set_title(f'Step {step}\nN={res["N"]} | {data_range[0]} to {data_range[1]}',
                     fontsize=9)
        ax.legend(loc='upper left', fontsize=7)
        ax.grid(alpha=0.3)

    fig.suptitle(
        f'2NN ID: Epoch {epoch}, {layer} (Leadtime {leadtime}d)\n'
        f'Metric: {distance_metric} | Set: {set_str}',
        fontsize=11,
    )
    fig.tight_layout()

    os.makedirs(figs_dir, exist_ok=True)
    plot_name = f"id_fit_job{job_id}_task{task_id}_epoch{epoch}_leadtime{leadtime}d_{layer}.png"
    fig.savefig(os.path.join(figs_dir, plot_name), bbox_inches='tight', dpi=150)
    plt.close(fig)
    print(f"  Saved multi-panel plot: {plot_name}")


# ================================================================
# JOB ARRAY
# ================================================================

def setup_job_array(epochs_to_run):
    """
    Handle SGE job-array task splitting.

    Returns: (epochs_subset, task_id_0indexed, num_tasks, job_id)
    """
    job_id = os.environ.get('JOB_ID')
    task_id_env = os.environ.get('SGE_TASK_ID')

    if task_id_env is None or not task_id_env.isdigit():
        print("WARNING: SGE_TASK_ID not found. Defaulting to Task 1 of 1.")
        task_id = 0
        num_tasks = 1
    else:
        task_id = int(task_id_env) - 1  # Convert to 0-indexed
        task_last = os.environ.get('SGE_TASK_LAST')
        task_first = os.environ.get('SGE_TASK_FIRST')
        num_tasks = int(task_last) - int(task_first) + 1

    epochs_split = np.array_split(epochs_to_run, num_tasks)
    epochs_subset = epochs_split[task_id] if len(epochs_split) > 1 else epochs_to_run

    print(f"--- JOB ARRAY INFO ---")
    print(f"Task ID (0-indexed): {task_id} / {num_tasks - 1}")
    print(f"Total Epochs: {len(epochs_to_run)}")
    print(f"Epochs Assigned to this Task: {epochs_subset}")
    print(f"----------------------")

    return epochs_subset, task_id, num_tasks, job_id
