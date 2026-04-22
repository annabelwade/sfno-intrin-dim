#### Disable loguru and tqdm outputs globally (must be before earth2studio imports)
from loguru import logger; import sys
logger.remove()
logger.add(sys.stderr, level="ERROR")
from tqdm import tqdm; from functools import partialmethod
tqdm.__init__ = partialmethod(tqdm.__init__, disable=True)

import os
import gc
import time
import torch
import numpy as np
from datetime import datetime

# Add inference/ to path for deterministic_update, SFNO_update, and utils
sys.path.append(os.path.abspath(os.path.join(os.getcwd(), "../.")))

import earth2studio.data as data
from earth2studio.io import ZarrBackend
from earth2studio.models.auto import Package
from deterministic_update import deterministic
from SFNO_update import SFNO

from ID_utils import (
    setup_cuda, load_experiment_config, get_set_string,
    get_init_file_paths, get_valid_times, parse_init_filename, init_str_to_datetime,
    get_target_steps, determine_required_inference_runs,
    get_distances_dir, determine_required_distances,
    compute_and_save_distance_matrix, compute_id_from_matrix,
    create_multipanel_id_plot, setup_job_array,
    BASE_ACTIVATIONS_DIR, BASE_DISTANCES_DIR,
)

# ================================================================
# SETUP
# ================================================================
device = setup_cuda()

experiment_number = sys.argv[1] if len(sys.argv) > 1 else 11
cfg = load_experiment_config(experiment_number)

# Unpack config
ema                    = cfg['ema']
target_layers          = cfg['target_layers']
n_samples              = cfg['n_samples']
use_second_set         = cfg['use_second_set']
use_random_inits       = cfg['use_random_inits']
data_years             = cfg['data_years']
distance_metric        = cfg['distance_metric']
fine_tuning_start_epoch = cfg['fine_tuning_start_epoch']
leadtimes_days         = cfg['leadtimes_days']
n_steps_list           = cfg['n_steps_list']
epochs_to_run          = cfg['epochs_to_run']

set_str = get_set_string(n_samples, use_second_set)
distances_dir = get_distances_dir(BASE_DISTANCES_DIR, distance_metric, n_samples, use_second_set)

# Get all init files for the requested set(s) and extract valid times
init_fps = get_init_file_paths(n_samples, use_second_set, use_random_inits, data_years)
valid_times = get_valid_times(init_fps)

print(f"\nExperiment {experiment_number}")
print(f"Total initialization files: {len(init_fps)}")
print(f"Leadtimes: {leadtimes_days} days | Steps: {n_steps_list}")
print(f"Target layers: {target_layers}")
print(f"Distance metric: {distance_metric.upper()} | Sample set: {set_str} (N={n_samples})")

# Job array
epochs_subset, task_id, num_tasks, job_id = setup_job_array(epochs_to_run)

# Output directories
figs_dir = f"./viz/figures/Experiment{experiment_number}"
results_dir = f"./viz/results/Experiment{experiment_number}"
os.makedirs(figs_dir, exist_ok=True)
os.makedirs(results_dir, exist_ok=True)

# CSV output (same format as compute_id.py)
csv_out = os.path.join(results_dir,
    f"id_results_job{job_id}_task{task_id+1}_{set_str}_distMetric{distance_metric}.csv")
if not os.path.exists(csv_out):
    with open(csv_out, "w") as f:
        f.write("Epoch,Leadtime,Step,Layer,N,ID_100,R2_100,ID_90,R2_90,ID_80,R2_80,ComputeTime\n")


# ================================================================
# STAGE 1: SAVE ACTIVATIONS
# ================================================================
print("\n" + "=" * 60)
print("STAGE 1: SAVE ACTIVATIONS")
print("=" * 60)

for n_epoch in epochs_subset:
    t_epoch_start = time.time()

    # --- Determine which inference runs are needed ---
    required_runs = determine_required_inference_runs(
        epoch=n_epoch,
        init_fps=init_fps,
        layer_names=target_layers,
        base_activations_dir=BASE_ACTIVATIONS_DIR,
        n_steps_list=n_steps_list,
    )

    if not required_runs:
        print(f"\nEpoch {n_epoch}: All activations already exist. Skipping inference.")
        continue

    print(f"\nEpoch {n_epoch}: {len(required_runs)} inference runs needed.")

    # --- Load model (only when there are missing activations) ---
    if n_epoch < fine_tuning_start_epoch:
        src_dir = "./Checkpoints_SFNO/sfno_linear_74chq_sc3_layers8_edim384_dt6h_wstgl2/v0.1.0-seed999/"
        checkpoint_name = f'ckpt_mp0_epoch{n_epoch}.tar'
    else:
        src_dir = "./Checkpoints_SFNO/multistep_sfno_linear_74chq_sc3_layers8_edim384_dt6h_wstgl2/v0.1.0-seed999-multistep2/"
        checkpoint_name = f'ckpt_mp0_epoch{n_epoch - (fine_tuning_start_epoch - 1)}.tar'

    print(f"  Loading model: {checkpoint_name}...")
    model_package = Package(src_dir, cache=False)
    model_wrapper = SFNO.load_model(model_package, checkpoint_name=checkpoint_name, EMA=ema)

    # --- Register forward hooks ---
    activation_storage = {}
    hook_counters = {}
    hooks = []
    # This list is mutated per-sample to tell hooks which steps to capture
    target_steps_to_save = []

    def get_tracking_hook(name):
        def hook(module, input, output):
            hook_counters[name] += 1
            current_step = hook_counters[name]
            if current_step in target_steps_to_save:
                # print(f"    Capturing '{name}' at step {current_step}...")
                # print('activation vector shape: ', act_data.shape)
                act_data = output[0].detach().cpu() if isinstance(output, tuple) else output.detach().cpu() 
                activation_storage[f"{name}_step{current_step}"] = act_data.flatten().unsqueeze(0)
        return hook

    hooked_layer_names = []
    for name, module in model_wrapper.named_modules():
        for target in target_layers:
            if name.endswith(target):
                hooks.append(module.register_forward_hook(get_tracking_hook(target)))
                hooked_layer_names.append(target)
                print(f"  Registered hook: {name} -> '{target}'")
                break

    # --- Run inference for each required init file ---
    for run_idx, run in enumerate(required_runs):
        init_fp      = run['init_fp']
        init_str     = run['init_str']
        valid_str    = run['valid_str']
        n_steps      = run['n_steps']
        missing_steps = run['missing_steps']
        out_dir      = run['out_dir']
        os.makedirs(out_dir, exist_ok=True)

        # Tell hooks which steps to capture for this sample
        target_steps_to_save = missing_steps
        start_datetime = init_str_to_datetime(init_str)

        # Reset hook counters
        hook_counters = {name: 0 for name in hooked_layer_names}
        activation_storage.clear()

        # Run deterministic rollout
        initial_data = data.DataArrayFile(init_fp)
        io = ZarrBackend()
        with torch.no_grad():
            deterministic([start_datetime], n_steps, model_wrapper, initial_data, io, variables_list=[])

        # Save captured activations to disk
        for storage_key, flat_tensor in activation_storage.items():
            layer_name, step_name = storage_key.split('_step')
            save_name = f"epoch{n_epoch}_{layer_name}_Valid{valid_str}_Init{init_str}_step{step_name}.pt"
            torch.save(flat_tensor, os.path.join(out_dir, save_name))

        del io; del initial_data; gc.collect()
        if (run_idx + 1) % 10 == 0:
            print(f"  Processed {run_idx + 1}/{len(required_runs)} inference runs")

    # --- Cleanup model ---
    for h in hooks:
        h.remove()
    del model_wrapper; gc.collect(); torch.cuda.empty_cache()
    print(f"  Epoch {n_epoch} inference completed in {time.time() - t_epoch_start:.1f}s")


# ================================================================
# STAGE 2: COMPUTE DISTANCES
# ================================================================
print("\n" + "=" * 60)
print("STAGE 2: COMPUTE DISTANCES")
print("=" * 60)

for n_epoch in epochs_subset:
    t_epoch_start = time.time()

    required_distances = determine_required_distances(
        epoch=n_epoch,
        target_layers=target_layers,
        leadtimes_days=leadtimes_days,
        distances_dir=distances_dir,
    )

    if not required_distances:
        print(f"\nEpoch {n_epoch}: All distance matrices already exist. Skipping.")
        continue

    print(f"\nEpoch {n_epoch}: {len(required_distances)} distance matrices needed.")

    for dist_task in required_distances:
        leadtime = dist_task['leadtime']
        step     = dist_task['step']
        layer    = dist_task['layer']
        save_path = dist_task['save_path']

        print(f"\n>>> Epoch {n_epoch} | Leadtime {leadtime}d | Step {step} | Layer: {layer}")

        compute_and_save_distance_matrix(
            epoch=n_epoch,
            leadtime=leadtime,
            step=step,
            layer=layer,
            valid_times=valid_times,
            activations_dir=BASE_ACTIVATIONS_DIR,
            save_path=save_path,
            distance_metric=distance_metric,
            device=device,
        )

    print(f"  Epoch {n_epoch} distances completed in {time.time() - t_epoch_start:.1f}s")


# ================================================================
# STAGE 3: COMPUTE INTRINSIC DIMENSION
# ================================================================
print("\n" + "=" * 60)
print("STAGE 3: COMPUTE INTRINSIC DIMENSION")
print("=" * 60)

for n_epoch in epochs_subset:
    for leadtime, n_steps in zip(leadtimes_days, n_steps_list):
        target_steps = get_target_steps(n_steps)
        leadtime_dir = os.path.join(distances_dir, f"leadtime_{leadtime}d")

        for layer in target_layers:
            step_results = []  # Collect results across steps for multi-panel plot

            for step in target_steps:
                t_start = time.time()
                dist_name = f"dist_matrix_epoch{n_epoch}_{layer}_leadtime{leadtime}d_step{step}.pt"
                dist_file = os.path.join(leadtime_dir, dist_name)

                if not os.path.exists(dist_file):
                    print(f"  Missing distance matrix: {dist_name}. Skipping.")
                    continue

                print(f"  Computing ID: Epoch {n_epoch} | Leadtime {leadtime}d | Step {step} | Layer {layer}...")

                loaded = torch.load(dist_file, weights_only=False)
                dist_matrix = loaded['distance_matrix']
                timestamps = loaded['timestamps']

                try:
                    res = compute_id_from_matrix(dist_matrix, timestamps)
                    t_elapsed = time.time() - t_start

                    print(f"    ID(100%): {res['100'][0]:.2f} | "
                          f"ID(90%): {res['90'][0]:.2f} | "
                          f"ID(80%): {res['80'][0]:.2f} [{t_elapsed:.2f}s]")

                    # Append to CSV
                    with open(csv_out, "a") as f:
                        f.write(
                            f"{n_epoch},{leadtime},{step},{layer},{res['N']},"
                            f"{res['100'][0]:.4f},{res['100'][1]:.4f},"
                            f"{res['90'][0]:.4f},{res['90'][1]:.4f},"
                            f"{res['80'][0]:.4f},{res['80'][1]:.4f},{t_elapsed:.2f}\n"
                        )

                    step_results.append((step, res))

                except Exception as e:
                    print(f"    !!! Failed to compute ID: {e}")

            # Create multi-panel plot for this (epoch, leadtime, layer)
            if step_results:
                create_multipanel_id_plot(
                    step_results=step_results,
                    epoch=n_epoch,
                    layer=layer,
                    leadtime=leadtime,
                    distance_metric=distance_metric,
                    set_str=set_str,
                    figs_dir=figs_dir,
                    job_id=job_id,
                    task_id=task_id + 1,
                )

print("\n" + "=" * 60)
print("PIPELINE COMPLETE")
print("=" * 60)
