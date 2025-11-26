#!/usr/bin/env python
import spider_analysis as sa
import numpy as np
import os
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import patheffects
from scipy.optimize import minimize
import sys
import time

sys.path.append("../../")
import util_deproj as ud
import mapmaking_util as mu
import plot_util as pu

################################################################################
# Read the results of dp_iterate.py for all detectors in a fpu and try to fit the focal plane over time
################################################################################

fpus = [1, 2, 3, 4, 5, 6]
# U = sa.Unifile(default_latest=True, flight=2, tod_product='raw')
# Threshold of final correction to keep chunks for each channel, in arcmin
delta_thresh = 1
# Minimum number of milestones per detector to be used for fitting (must be >= 1)
milestones_thresh = 50
# Minimum distance between copointed detectors to be used for fitting (arcmin)
copoint_dist_thresh = 30
# Chunk size in minutes
chunk_size = 10

save_fig = True
run_pairs = False

run_tag = "point06_delay"
deproj_dir = f"/data_fast/sureng/s2_tod/deprojection/deproj/{run_tag}"
# Fit files save destination
fit_dest = os.path.join(deproj_dir, "skygrid_fits")
if not os.path.exists(fit_dest):
    os.makedirs(fit_dest)
# Plot save destination
save_dir = f"plots/{run_tag}/skygrid_plots/fullflight_avg/"

################################################################################
# Read every channel and record data from those that converged
################################################################################
start_time = time.time()
# Store the physical coordinates of each detector, and it's az and el location
phys_all, az_all, el_all, f_p_all, rms_all, channel_all, tags_all = (
    {},
    {},
    {},
    {},
    {},
    {},
    {},
)
# Store the fpu AZ, EL, Roll relative to boresight
fpu_locs = {}

for fpu in fpus:
    if run_pairs:
        (
            channels,
            phys_channels,
            chunk_inds,
            _,
            _,
            coords,
            _,
            _,
        ) = ud.load_and_thresh_data(
            fpu,
            deproj_dir,
            chunk_size=chunk_size,
            delta_thresh=delta_thresh,
            milestones_thresh=milestones_thresh,
            copoint_dist_thresh=copoint_dist_thresh,
            ret_all=False,
        )
        num_pairs = len(phys_channels.keys())
        print(f"Left with {num_pairs} pairs of detectors after cuts")
        tag = f"{num_pairs}_pairs_{chunk_size}min"
    else:
        (
            channels,
            phys_channels,
            chunk_inds,
            _,
            _,
            coords,
            _,
            _,
        ) = ud.load_and_thresh_data_indiv(
            fpu,
            deproj_dir,
            chunk_size=chunk_size,
            delta_thresh=delta_thresh,
            milestones_thresh=milestones_thresh,
            ret_all=False,
        )
        num_dets = len(channels)
        print(f"Left with {num_dets} detectors after cuts")
        tag = f"{num_dets}_dets_{chunk_size}min"
    tags_all[fpu] = tag
    ################################################################################
    # Need to collate data by averaging per channel
    # Get a list of all shared chunk inds

    phys_fpu, az_fpu, el_fpu = [], [], []
    channel_fpu = []

    for phys, channels in phys_channels.items():
        if run_pairs:
            for channel in channels:
                channel_fpu.append(channel)
            # Combine the coords from the two copointed detectors on this pixel
            avg_coord_tod = np.nanmean([coords[c] for c in channels], axis=0)
            # Average over chunks
            avg_coord = np.nanmean(avg_coord_tod, axis=0)
            if not np.isnan(avg_coord).any():
                phys_fpu.append(phys)
                az_fpu.append(avg_coord[0])
                el_fpu.append(avg_coord[1])

        else:
            for channel in channels:
                channel_fpu.append(channel)
                phys_fpu.append(phys)
                avg_coord = np.nanmean(coords[channel], axis=0)
                az_fpu.append(avg_coord[0])
                el_fpu.append(avg_coord[1])

    phys_all[fpu], az_all[fpu], el_all[fpu] = (
        phys_fpu,
        np.array(az_fpu),
        np.array(el_fpu),
    )
    channel_all[fpu] = channel_fpu

    ################################################################################
    # Fit the skygrid to the data
    ################################################################################

    Y_det = {1: False, 2: False, 3: True, 4: True, 5: True, 6: False}
    if Y_det[fpu]:
        if fpu == 3:
            print("Y3 det (upside down)")
            p0 = [43.5, 0, 0, 180]
        else:
            print("Y det")
            p0 = [43.5, 0, 0, 0]
    else:
        print("X det")
        p0 = [57, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]

    res = minimize(
        mu.fpu_fit_func,
        p0,
        args=(2, fpu, phys_all[fpu], az_all[fpu], el_all[fpu]),
        method="BFGS",
        tol=1e-4,
    )
    f_p = res.x
    f_p_all[fpu] = f_p

    if Y_det[fpu]:
        center, angle = mu.FPUavgCenterRot(
            2, fpu, f_p[0], tile_coords=[f_p[1], f_p[2]], tile_rots=f_p[3]
        )
        print_str = f"Found: detsep = {f_p[0]:.4f}, tile_coords = [{f_p[1]:.4f}, {f_p[2]:.4f}], tile_rot = {f_p[3]:.4f}\n"
        print_str += (
            f"inst_angle={angle:.4f}, inst_offset=[{center[0]:.4f}, {center[1]:.4f}]"
        )
        print(print_str)
    else:
        center, angle = mu.FPUavgCenterRot(
            2,
            fpu,
            f_p[0],
            tile_coords=[
                [f_p[1], f_p[2]],
                [f_p[3], f_p[4]],
                [f_p[5], f_p[6]],
                [f_p[7], f_p[8]],
            ],
            tile_rots=[f_p[9], f_p[10], f_p[11], f_p[12]],
        )
        print_str = f"Found: detsep = {f_p[0]:.4f}, tile_coords = ["
        for i in range(4):
            print_str += f"[{f_p[i+1]:.4f}, {f_p[i+2]:.4f}], "
        print_str += f"], tile_rot = [{f_p[9]:.4f}, {f_p[10]:.4f}, {f_p[11]:.4f}, {f_p[12]:.4f}]\n"
        print_str += f"Avg inst_angle={angle:.4f}, Avg inst_offset=[{center[0]:.4f}, {center[1]:.4f}]"
        print(print_str)

    fpu_locs[fpu] = [center[0], center[1]]
    rms_all[fpu] = mu.fpu_fit_func(f_p, 2, fpu, phys_fpu, az_all[fpu], el_all[fpu])
    print("RMS:", rms_all[fpu])

# Define the boresight as the average of fpus in AZ, EL, with 0 average roll
boresight = np.mean(list(fpu_locs.values()), axis=0)

# Subtract the tile_coods in each fit by the boresight
for fpu in fpus:
    if Y_det[fpu]:
        f_p_all[fpu][1] -= boresight[0]
        f_p_all[fpu][2] -= boresight[1]
    else:
        for i in range(1, 9):
            if i % 2 == 0:
                f_p_all[fpu][i] -= boresight[1]
            else:
                f_p_all[fpu][i] -= boresight[0]

    az_all[fpu] -= boresight[0]
    el_all[fpu] -= boresight[1]


################################################################################
# Plot data and write to text file
################################################################################

# Write the boresight separately
if run_pairs:
    bsight_file = os.path.join(fit_dest, f"fits_s2_bsight_paired_{chunk_size}min.txt")
else:
    bsight_file = os.path.join(fit_dest, f"fits_s2_bsight_indiv_{chunk_size}min.txt")

with open(bsight_file, "w+") as f:
    f.write("# boresight correction (correction to global/lester offset)\n")
    f.write("# AZ, EL\n")
    f.write("# deg, deg\n")
    f.write(f"{boresight[0]:.6f}, {boresight[1]:.6f}\n")

for fpu in fpus:
    title = f"Fitting X{fpu}\nFitting blue to red, RMS: {rms_all[fpu]:.3f}"
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
    if run_pairs:
        save_file = os.path.join(save_dir, f"X{fpu}_offsets_paired_{chunk_size}min.png")
    else:
        save_file = os.path.join(save_dir, f"X{fpu}_offsets_indiv_{chunk_size}min.png")
    if save_fig:
        input_dets = phys_all[fpu], az_all[fpu], el_all[fpu], []
        pu.plot_fitted(
            2,
            fpu,
            input_dets,
            f_p_all[fpu],
            title=title,
            save_file=save_file,
            label_input=True,
            label_fitted=False,
        )

    # Now write the result down in a text file for later use
    mu.write_fit(
        2,
        fpu,
        rms_all[fpu],
        phys_all[fpu],
        f_p_all[fpu],
        dest=fit_dest,
        tag=tags_all[fpu],
        overwrite=True,
    )

    # We also want to write the phys, az, el arrays into the file for sims to access later
    fit_file = os.path.join(fit_dest, f"fits_s2_x{fpu}_{tags_all[fpu]}.txt")

    with open(fit_file, "a+") as f:
        f.write("# mux coordinates\n")
        printstr = ""
        for ch in channel_all[fpu]:
            printstr += f"{ch}, "
        f.write(printstr + "\n")

        f.write("# physical coordinates\n")
        printstr = ""
        for ph in phys_all[fpu]:
            printstr += f"{ph}, "
        f.write(printstr + "\n")

        f.write("# AZ\n")
        printstr = ""
        for az in az_all[fpu]:
            printstr += f"{az:.6f}, "
        f.write(printstr + "\n")

        f.write("# EL\n")
        printstr = ""
        for el in el_all[fpu]:
            printstr += f"{el:.6f}, "
        f.write(printstr + "\n")

print(f"Script took {(time.time() - start_time)/60:.2f} minutes to execute")
