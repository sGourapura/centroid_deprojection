#!/usr/bin/env python
import spider_analysis as sa
import numpy as np
import os
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1 import make_axes_locatable
import random
import pickle

import copy
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import (
    RBF,
    WhiteKernel,
    ExpSineSquared,
    ConstantKernel as C,
)
import sys

np.random.seed(10)
# Weighted average the focal plane milestones; create
################################################################################
# Chunk size in minutes
chunk_size = 10
sigma_thresh = 2
fit_err_thresh = [0.05, 0.05, 1]  # in degrees
max_iter = 9
testing = False
# Are we running turn data? None if not
turn_data = None
deg_thresh = 10
# Feed estimated errors into GPR?
use_errors = True

# save_str = 'RBF'
# save_str = 'ExpSine'
save_str = "RBF_ExpSine"
version = "00"
run_tag = f"point06_delay"

save_path = (
    f"/data_fast/sureng/s2_tod/deprojection/deproj/{run_tag}/all_fpus_milestones_final"
)
plot_root = (
    f"/global_home/sureng/s2_tod/deprojection/deproj/plots/{run_tag}/remove_outliers"
)

if not os.path.exists(plot_root):
    os.makedirs(plot_root)

if turn_data is None:
    uncleaned_milestones = os.path.join(
        save_path, f"x_avg_uncleaned_{chunk_size}min_00.txt"
    )
    save_milestones = os.path.join(
        save_path, f"x_avg_gpr_{save_str}_{chunk_size}min_{version}.txt"
    )
    save_10_min_chunks = os.path.join(
        save_path, f"orange_avg_gpr_{save_str}_{chunk_size}min_{version}.txt"
    )
    plot_file = os.path.join(plot_root, f"gpr_iterfit_{save_str}_V{version}.png")
    save_gp = os.path.join(save_path, f"gpr_{save_str}_{chunk_size}min_{version}.dump")
else:
    uncleaned_milestones = os.path.join(
        save_path, f"x_avg_uncleaned_{chunk_size}min_{turn_data}_{deg_thresh}deg_00.txt"
    )
    save_milestones = os.path.join(
        save_path,
        f"x_avg_gpr_{save_str}_{chunk_size}min_{turn_data}_{deg_thresh}deg_{version}.txt",
    )
    save_10_min_chunks = os.path.join(
        save_path,
        f"orange_avg_gpr_{save_str}_{chunk_size}min_{turn_data}_{deg_thresh}deg_{version}.txt",
    )
    plot_file = os.path.join(
        plot_root, f"gpr_iterfit_{save_str}_{turn_data}_{deg_thresh}deg_V{version}.png"
    )
    save_gp = os.path.join(
        save_path, f"gpr_{save_str}_{chunk_size}min_{turn_data}_{version}.dump"
    )

################################################################################


# Ingredients for making a time array
U = sa.Unifile(flight=2, default_latest=True)
fs_hz = 20.0 / U.time_scale
sync_start, mce_len = U.get_sync_count(
    return_start=True, fpu=1
)  # Sync start is always the same for all fpus

all_lst_days_wound = U.getdata("LST", upsample=True) / 24.0
all_lst_days = sa.tod.unwind(all_lst_days_wound, 1)

# There's some weird feature past 10 days but we are not using that data anyways so cut it off
# def find_nearest(array, value):
#     array = np.asarray(array)
#     idx = (np.abs(array - value)).argmin()
#     return idx

# This takes awhile to run and it won't ever change so just hardcode
# samp_10days = find_nearest(lst_days, 10)
# print(samp_10days)
samp_10days = 106400140
all_lst_days = all_lst_days[:samp_10days]


def remove_outliers(dparams):
    # Remove simult milestones with fit errors larger than fit_err_thresh
    keep = np.zeros(dparams.shape[1]).astype(bool)
    print(dparams.shape)
    # num_dets, rms, sample, az, el, roll, daz, del, droll
    for i, (Daz, Del, Droll) in enumerate(dparams.T):
        if (
            Daz > fit_err_thresh[0]
            or Del > fit_err_thresh[1]
            or Droll > fit_err_thresh[2]
        ):
            print("Removing ", Daz, Del, Droll)
        else:
            keep[i] = True
    print(f"Removed {np.sum(~keep)} milestones")
    return keep


def load_saved_milestones(ms_path):
    with open(ms_path) as f:
        lines = (line for line in f if not line.startswith("#"))
        data = np.loadtxt(lines, delimiter=",", skiprows=1).T
    # shape (10, 801): sample, delta_AZ, delta_EL, delta_Roll,
    # sigma_delta_AZ, sigma_delta_EL, sigma_delta_Roll
    # fit_err_AZ, fit_err_EL, fit_err_Roll

    # Trim data if we are not using errors in the GPR
    if not use_errors:
        keep = remove_outliers(data[7:10])
        # We don't need the fit errors anymore
        data = data[:7, keep]
    # Convert samples to lst days
    inds = (data[0] - sync_start).astype(int)
    lst_days = all_lst_days[inds]
    # Unfortunately GPRs like mean zero datasets
    if testing:
        mean = np.mean(data[1])
        data[1] -= mean
        return np.concatenate((lst_days.reshape(1, -1), data[[0, 1, 4]])), np.array(
            [mean]
        )
    else:
        means = np.mean(data[1:4], axis=1)
        data[1:4] = (data[1:4].T - means).T
        return np.concatenate((lst_days.reshape(1, -1), data)), means


orig_ms, means_ms = load_saved_milestones(uncleaned_milestones)
print("Loaded saved milestones", np.shape(orig_ms))


################################################################################


def fit_gpr(X, y, yerr=None):
    # Build the Kernel
    if save_str == "RBF":
        const_init, const_range = 1, (1e-3, 1e3)
        ell_init, ell_range = 1, (1e-5, 1e5)
        noise_level = 1
        kernel = C(const_init, const_range) * RBF(
            length_scale=ell_init, length_scale_bounds=ell_range
        ) + WhiteKernel(noise_level=1)
    elif save_str == "ExpSine":
        period = 1
        kernel = 1.0 * ExpSineSquared(
            length_scale=0.1,
            length_scale_bounds=(0.01, 10),
            periodicity=period,
            periodicity_bounds=(period * 0.1, period * 1.1),
        ) + WhiteKernel(
            1e-1
        )  # length_scale_bounds=(0.1, 10)
    elif save_str == "RBF_ExpSine":
        # 6.69**2 * RBF(length_scale=7.16) * ExpSineSquared(length_scale=0.726, periodicity=1) + WhiteKernel(noise_level=0.024)
        kernel = 1 * RBF(length_scale=1) * ExpSineSquared(
            length_scale=1.0, periodicity=1.0, periodicity_bounds=(0.9, 1.1)
        ) + WhiteKernel(1e-1)
    # Fit with Gaussian Process Regression
    if use_errors:
        gp = GaussianProcessRegressor(
            kernel=kernel, n_restarts_optimizer=15, alpha=yerr**2
        )
    else:
        gp = GaussianProcessRegressor(kernel=kernel, n_restarts_optimizer=15)
    gp.fit(X, y)
    params = gp.kernel_.get_params()
    # print(params.items())
    return gp


def run_gpr(data, plotting_pts=False):
    # Unpack data
    # sample, delta_AZ, delta_EL, delta_Roll,
    # sigma_delta_AZ, sigma_delta_EL, sigma_delta_Roll,
    # fit_err_AZ, fit_err_EL, fit_err_Roll
    if testing:
        lst_days, _, delta_AZ, sigma_delta_AZ = data
        avg_vals, avg_errs = np.array([delta_AZ]), np.array([sigma_delta_AZ])
    else:
        print(data.shape)
        (
            lst_days,
            _,
            delta_AZ,
            delta_EL,
            delta_Roll,
            sigma_delta_AZ,
            sigma_delta_EL,
            sigma_delta_Roll,
            _,
            _,
            _,
        ) = data
        avg_vals, avg_errs = np.array([delta_AZ, delta_EL, delta_Roll]), np.array(
            [sigma_delta_AZ, sigma_delta_EL, sigma_delta_Roll]
        )

    # For each az, el, roll, fit the gaussian process
    gps = []

    for i in range(len(avg_vals)):
        gp = fit_gpr(lst_days.reshape(-1, 1), avg_vals[i], yerr=avg_errs[i])
        gps.append(gp)
        print(gp.kernel_)

    predict, predict_err = gp_predict(gps, lst_days)

    # Identify points outside of threshold
    removed = np.zeros((len(avg_vals[0]))).astype(bool)
    for i in range(len(avg_vals[0])):
        for val, err, pred, pred_err in zip(
            avg_vals[:, i], avg_errs[:, i], predict[:, i], predict_err[:, i]
        ):
            signif = np.abs(pred - val) / np.sqrt(pred_err**2 + err**2)
            if signif > sigma_thresh:
                removed[i] = True

    # If it is the last iteration, send back relevant plotting information
    if plotting_pts or np.sum(removed) < 1:
        return removed, gps
    # If it is just one of the intermediate iterations, just send back array of removed pts
    else:
        return removed


def gp_predict(gps, time, return_kernel=False):
    time = time.flatten()
    preds, pred_errs = np.zeros((len(gps), len(time))), np.zeros((len(gps), len(time)))
    kernels = []
    for g, gp in enumerate(gps):
        pred, pred_err = gp.predict(time.reshape(-1, 1), return_std=True)
        preds[g] = pred.flatten()
        pred_errs[g] = pred_err.flatten()
        kernels.append(gp.kernel_)

    if return_kernel:
        return preds, pred_errs, kernels
    else:
        return preds, pred_errs


################################################################################

# Have a version of the data that gets continuously trimmed
running_ms = copy.deepcopy(orig_ms)
removed_record = []


for i in range(max_iter):
    print(f"Starting iteration: {i}")
    if i < max_iter - 1:
        returned = run_gpr(running_ms, plotting_pts=False)
    else:
        returned = run_gpr(running_ms, plotting_pts=True)

    if len(returned) != 2:
        removed_record.append(returned)
        running_ms = np.delete(running_ms, returned, axis=1)
    else:
        print(f"Iterating complete")
        removed, gps = returned
        # Save the gaussian process
        with open(save_gp, "wb") as f:
            pickle.dump(gps, f)
        first_day, last_day = running_ms[0][0], running_ms[0][-1]
        fit_lst_days = np.linspace(first_day, last_day, 1000)
        fits, fit_errs, fit_text = gp_predict(gps, fit_lst_days, return_kernel=True)

        removed_record.append(removed)
        running_ms = np.delete(running_ms, removed, axis=1)
        break

tracker = np.arange(len(orig_ms[0])).astype(int)
removed = np.zeros((len(removed_record), len(orig_ms[0]))).astype(bool)
for i in range(len(removed_record)):
    # milestones being removed this iteration
    ith_tracker = tracker[removed_record[i]]
    tracker = np.delete(tracker, removed_record[i])

    temp_removed = np.zeros((len(orig_ms[0])))
    temp_removed[ith_tracker] = 1  # record the ones being removed this iteration
    removed[i] = temp_removed


# Add the means back in
if testing:
    orig_ms[2] += means_ms[0]
    running_ms[2] += means_ms[0]
else:
    orig_ms[2:5] = (orig_ms[2:5].T + means_ms).T
    running_ms[2:5] = (running_ms[2:5].T + means_ms).T
fits = (fits.T + means_ms).T

################################################################################
# PLOT
################################################################################
if testing:
    num_subplots = 1
else:
    num_subplots = 3

fig, axs = plt.subplots(num_subplots, 1, figsize=(14, 3 * num_subplots), sharex=True)

ylabels = ["AZ (degrees)", "EL (degrees)", "Roll (degrees)"]

for v in range(num_subplots):
    if testing:
        ax = axs
        err_offset = 3
    else:
        ax = axs[v]
        err_offset = 5

    # print(avg_days[~removed], avg_vals[i,~removed], avg_errs[i,~removed])

    for i in range(len(removed)):
        re = removed[i]

        ax.errorbar(
            orig_ms[0, re],
            orig_ms[2 + v, re],
            yerr=orig_ms[err_offset + v, re],
            label=f"iter {i+1}, removed {np.sum(re)} milestones",
            marker="o",
            ls="",
            capsize=3,
            markersize=3,
        )

    ax.errorbar(
        running_ms[0],
        running_ms[2 + v],
        yerr=running_ms[err_offset + v],
        color="k",
        label=f"kept {len(running_ms[0])} milestones",
        marker="o",
        ls="",
        capsize=3,
        markersize=3,
    )

    ax.plot(fit_lst_days, fits[v], color="tab:orange", label=f"gpr fit")
    ax.fill_between(
        fit_lst_days,
        fits[v] - fit_errs[v],
        fits[v] + fit_errs[v],
        color="tab:orange",
        alpha=0.3,
        label=r"1-$\sigma$",
    )

    ax.set_ylabel(ylabels[v], fontsize=13)
    ax.legend()
    ax.set_title(f"{fit_text[v]}")

    # If it's not the last axis, remove tick marks
    if v != 2:
        plt.setp(ax.get_xticklabels(), visible=False)
    else:
        ax.set_xlabel("LST (days)", fontsize=13)

titlestr = f"Iterating Gaussian Process Regression {save_str} fit to milestones. Thresholding at {sigma_thresh} sigma"
plt.suptitle(titlestr, fontsize=13)
plt.tight_layout()


plt.savefig(plot_file)


# print("Average AZ, EL, Roll errorbars", np.mean(avg_errs[0,~removed]*60), np.mean(avg_errs[1,~removed]*60), np.mean(avg_errs[2,~removed]*60), 'arcmin')
if not testing:
    all_samps_write = running_ms[1].astype(int)
    avg_vals_write = running_ms[2:5]
    avg_errs_write = running_ms[5:8]

    num_removed = len(orig_ms[0]) - len(running_ms[0])

################################################################################
# Write the gpr fit for every {chunk_size}-min chunk
################################################################################

# Write results
if not testing:
    with open(save_milestones, "w") as f:
        f.write(
            f"# Weighted average of fpu milestones with {chunk_size}-min chunks, trimmed {np.sum(num_removed)} milestones with iterative GPR {save_str}"
        )
        f.write(" Reported values relative to in-flight pointing. Sim based average ")
        f.write(
            f"errors: {np.mean(avg_errs_write[0]):.4f}, {np.mean(avg_errs_write[1]):.4f}, and {np.mean(avg_errs_write[2]):.4f} degrees for AZ, EL, Roll.\n"
        )
        f.write("# None, degrees, degrees, degrees, degrees, degrees, degrees\n")
        f.write(
            "# sample, delta_AZ, delta_EL, delta_Roll, sigma_delta_AZ, sigma_delta_EL, sigma_delta_Roll\n"
        )
        for samp, avg_v, avg_e in zip(
            all_samps_write, avg_vals_write.T, avg_errs_write.T
        ):
            f.write(f"{samp:d}, {avg_v[0]:.6f}, {avg_v[1]:.6f}, {avg_v[2]:.6f}, ")
            f.write(f"{avg_e[0]:.6f}, {avg_e[1]:.6f}, {avg_e[2]:.6f}\n")

################################################################################
# Write the gpr fit for every {chunk_size}-min chunk
################################################################################
# We want the gpr orange line value for each chunk_size minute chunk
if not testing:
    chunks_10min = U.event_partition(f"time_chunk_{chunk_size}min")
    start_ts = np.array([chunk["start"] for chunk in chunks_10min])
    end_ts = np.array([chunk["end"] for chunk in chunks_10min])

    # Record the sync ind values to store in array later
    sync_stamps = np.mean([start_ts, end_ts], axis=0).astype(int)

    # Have to remove chunk_size minute chunks larger than samp_10days because they won't convert to LST properly
    ind_stamps = sync_stamps - sync_start
    right_size = ind_stamps < samp_10days
    ind_stamps, sync_stamps = ind_stamps[right_size], sync_stamps[right_size]

    lst_days = all_lst_days[ind_stamps]

    fits, fit_errs = gp_predict(gps, lst_days)
    # Add the means back in
    fits = (fits.T + means_ms).T

    with open(save_10_min_chunks, "w") as f:
        f.write(
            f"# Curve of best fit with all {chunk_size}-min chunks, trimmed {np.sum(num_removed)} milestones with iterative GPR {save_str}"
        )
        f.write(" Reported values relative to in-flight pointing. Sim based average ")
        f.write(
            f"errors: {np.mean(avg_errs_write[0]):.4f}, {np.mean(avg_errs_write[1]):.4f}, and {np.mean(avg_errs_write[2]):.4f} degrees for AZ, EL, Roll.\n"
        )
        f.write("# None, degrees, degrees, degrees, degrees, degrees, degrees, \n")
        f.write(
            "# sync_index, delta_AZ, delta_EL, delta_Roll, sigma_delta_AZ, sigma_delta_EL, sigma_delta_Roll\n"
        )
        for samp, avg_v, avg_e in zip(sync_stamps, fits.T, fit_errs.T):
            f.write(f"{samp:d}, {avg_v[0]:.6f}, {avg_v[1]:.6f}, {avg_v[2]:.6f}, ")
            f.write(f"{avg_e[0]:.6f}, {avg_e[1]:.6f}, {avg_e[2]:.6f}\n")
