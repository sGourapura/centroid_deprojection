#!/usr/bin/env python
import os
import sys
import time
import argparse
import numpy as np
import spider_analysis as sa
import matplotlib.pyplot as plt
from scipy.interpolate import interp1d
from scipy.optimize import minimize, curve_fit
from spider_analysis.batch import JobArgumentParser

import util_deproj as ud
import mapmaking_util as mu

# Generate two sets of sims:
# 1. Vary the amount of noise in the detector positions to see relationship between measured RMS and AZ, EL, Roll error
# 2. Vary the amount of detectors in the sims for a fixed noise level

# To run on a computer in series:
# python error_est.py --run --fpus 1 2 3 4 5 6
# To run in parallel:
# mpiexec -n 10 python error_est.py --run --fpus 1 2 3 4 5 6

# To submit using slurm on a cluster:
# python error_est.py --submit --ppn 28 --fpus 1 2 3 4 5 6
# Extra submit options are available as needed. See:
# python error_est.py --help

################################################################################


# bin and calculate stdevs
def bin_data(x_arr, var, data_max_rms):
    bin_steps = 5
    max_xval = np.max(x_arr)
    # Don't bin past the maximum in the data
    if max_xval > data_max_rms:
        max_xval = data_max_rms
    bin_max = round(max_xval) - round(max_xval) % bin_steps

    bin_rng = (0, bin_max)
    num_bins = int((bin_rng[1] - bin_rng[0]) / bin_steps)

    binned_std = []
    for i in range(num_bins):
        ith_rng = (bin_rng[0] + i * bin_steps, bin_rng[0] + (i + 1) * bin_steps)
        ith_bin = []
        for j, x in enumerate(x_arr):
            if x > ith_rng[0] and x <= ith_rng[1]:
                ith_bin.append(var[j, :])
        binned_std.append(ith_bin)

    avg_std = np.ones((num_bins, 3)) * np.NAN
    standard_error_std = np.ones((num_bins, 3)) * np.NAN
    for i in range(num_bins):
        avg_var = np.mean(binned_std[i], axis=0)
        avg_std[i] = np.sqrt(avg_var)

        std_std = np.std(np.sqrt(binned_std[i]), axis=0)
        standard_error_std[i] = std_std / np.sqrt(len(binned_std[i]))

    bins = np.arange(bin_rng[0], bin_rng[1] + bin_steps, bin_steps)

    # Convert to arcmin
    avg_std *= 60.0
    standard_error_std *= 60.0

    return bins, avg_std, standard_error_std


# Load and calculate whole flight all fpu fit parameters
def load_full_flight_fit_params(args):
    # Store the full flight average fits per fpu
    fpu_fits = {}
    # Store the fpu AZ, EL, Roll relative to boresight
    fpu_locs = np.zeros((len(args.fpus), 3))

    for f, fpu in enumerate(args.fpus):
        whole_flight_fit, mux_all, phys_all, az_all, el_all = ud.read_fit_file(
            fpu,
            dp_fit_dir,
            chunk_size=args.chunk_size,
            flattened=True,
            return_dets=True,
            run_pairs=args.run_pairs,
        )
        fpu_fits[fpu] = {
            "fit": whole_flight_fit,
            "mux_all": mux_all,
            "phys_all": phys_all,
            "az_all": az_all,
            "el_all": el_all,
        }
        detsep = whole_flight_fit[0]
        if fpu in [3, 4, 5]:
            tile_coords = whole_flight_fit[1:3]
            tile_rots = whole_flight_fit[3:4]
        else:
            tile_coords = whole_flight_fit[1:9].reshape(4, 2)
            tile_rots = whole_flight_fit[9:13]

        # Convert the whole flight fit into a center and roll. Get an initial guess
        center, rot = mu.FPUavgCenterRot(
            2,
            fpu,
            detsep,
            tile_coords=tile_coords,
            tile_rots=tile_rots,
        )
        fpu_locs[f] = np.array([center[0], center[1], rot])

    # Define the boresight average as the average of fpus in AZ, EL, with 0 average roll
    bsight_avg = np.concatenate((np.mean(fpu_locs[:, :2], axis=0), [0]))
    U.log(
        f"Average boresight is: {bsight_avg[0]:.6f}, {bsight_avg[1]:.6f}, {bsight_avg[2]:.6f}"
    )
    # Subtract off the boresight average for the boresight parameters. These are now
    # Vectors pointing from bsight to fpu
    fpu_rel_bsight = {}
    for f, fpu in enumerate(args.fpus):
        fpu_rel_bsight[fpu] = np.array(fpu_locs[f] - bsight_avg)
        U.log(f"FPU: {fpu}, {fpu_rel_bsight[fpu]}")

    U.log(f"Found whole flight fit params")
    return bsight_avg, fpu_rel_bsight, fpu_fits


# Get the timestream RMS noise to set the average noise when varying dets
# Also the number of detectors to get the average number per milestone
def load_timestream_params(ts_file):
    # num_dets, rms, sample, az, el, roll, daz, del, droll
    data = ud.read_milestone_timestream(ts_file)
    # Store all these as timestream parameters
    tsp = {}
    tsp["num_dets"], tsp["rms"] = data[0:2]
    tsp["samples"] = data[2].astype(int)
    tsp["vals"] = data[3:6]
    tsp["fit_errs"] = data[6:9]
    tsp["median_num_dets"] = round(np.median(tsp["num_dets"]))
    tsp["max_num_dets"] = int(np.max(tsp["num_dets"]))
    tsp["median_rms"] = np.median(tsp["rms"])

    U.log(f"Number of milestones {len(tsp['rms'])}")
    U.log(f"Median number of detectors per milestone {tsp['median_num_dets']}")
    U.log(
        f"Min/Max number of detectors in a milestone {np.min(tsp['num_dets'])}, {tsp['max_num_dets']}"
    )
    U.log(f"Median RMS of detector fits {tsp['median_rms']:.3f}, arcmin")
    U.log(
        f"Min/Max RMS of detector fits {np.min(tsp['rms']):.3f}, {np.max(tsp['rms']):.3f}"
    )

    return tsp


def vary_noise_partition_jobs(
    args, tsp, noise_arcmin, bsight_avg, fpu_rel_bsight, fpu_fits
):
    # Read what's already there to not duplicate work
    saved_runs = {}
    for val in noise_arcmin:
        # Default each noise level to have zero saved runs
        saved_runs[val] = 0

    if not os.path.exists(save_file_vary_noise):
        with open(save_file_vary_noise, "w+") as f:
            f.write(
                f"# Input_noise and rms in arcmin, fits in deg. {tsp['median_num_dets']} number of dets used\n"
            )
            f.write(f"# input_noise, rms, az_fit, el_fit, roll_fit\n")
    else:
        with open(save_file_vary_noise, "r") as f:
            for line in f:
                if not line.startswith("#"):
                    val = int(line.split(",")[0])
                    try:
                        saved_runs[val] += 1
                    except:
                        pass
    jobs = []
    for noise_arc in noise_arcmin:
        # Only need one result from injecting zero noise
        if noise_arc == 0:
            my_nsims = 1
        else:
            my_nsims = args.nsims
        for i in range(my_nsims):
            # Only solve and save if we don't have enough sims saved for this noise set
            if saved_runs[noise_arc] < my_nsims:
                jobs.append(
                    [noise_arc, i, args, tsp, bsight_avg, fpu_rel_bsight, fpu_fits]
                )
    return jobs


# Fit the fpu grid to the available per-detector milestones to get global AZ, EL, and Roll
def gen_vary_noise_sims(job):
    noise_arc, i, args, tsp, bsight_avg, fpu_rel_bsight, fpu_fits = job
    U.log(f"Vary noise: {noise_arc:d} arcmin, sim {i:d}")
    # Generate random numbers from seed so we can rerun any incomplete sims
    np.random.seed(noise_arc * 10000 + i)
    # Choose which fpu each detector is for. Create chips to draw from
    # Each chip represents one detector and has a value of the FPU it's from
    # This prevents drawing more of an fpu than there are detectors
    fpu_chips = []
    for f in args.fpus:
        # If running pairs, treat the detectors as phys detectors. else, mux
        if args.run_pairs:
            num_available_phys = len(fpu_fits[f]["phys_all"])
            fpu_chips.extend([f for j in range(num_available_phys)])
        else:
            num_available_mux = len(fpu_fits[f]["mux_all"])
            fpu_chips.extend([f for j in range(num_available_mux)])
    fpu_chips = np.array(fpu_chips).astype(int)
    # Choose the median number of detectors at random from these fpu chips
    chosen_fpus_temp = np.random.choice(
        fpu_chips, tsp["median_num_dets"], replace=False
    )
    # Separate this into the unique chosen fpus and the number of times for each
    chosen_fpus, counts = np.unique(chosen_fpus_temp, return_counts=True)

    # For each fpu, choose that number of detectors. Grab their values
    phys_i, az_i, el_i = [], [], []
    fpu_fits_i = {}
    for chosen_fpu, count in zip(chosen_fpus, counts):
        if args.run_pairs:
            num_available_phys = len(fpu_fits[chosen_fpu]["phys_all"])
            det_inds = np.random.choice(
                np.arange(num_available_phys).astype(int), count, replace=False
            )
        else:
            num_available_mux = len(fpu_fits[chosen_fpu]["mux_all"])
            det_inds = np.random.choice(
                np.arange(num_available_mux).astype(int), count, replace=False
            )
        phys_i.append(fpu_fits[chosen_fpu]["phys_all"][det_inds])
        # Inject noise in the AZ and EL values
        az = fpu_fits[chosen_fpu]["az_all"][det_inds]
        el = fpu_fits[chosen_fpu]["el_all"][det_inds]

        mean = np.array([0, 0])
        # covariance is noise squared, but take a sqrt to distribute in both dimensions, so it is just noise in diagonal
        cov = np.array([[1, 0], [0, 1]]) * noise_arc / 60.0
        noise = np.random.multivariate_normal(mean, cov, size=(len(az),))

        az_i.append(az + noise[:, 0])
        el_i.append(el + noise[:, 1])

        # Get a dict of just the fit value to give to our fit function
        fpu_fits_i[chosen_fpu] = fpu_fits[chosen_fpu]["fit"]

    # Fit this random combination of detectors and positions
    res = minimize(
        mu.milestone_fit_all,
        bsight_avg,  # our p0 is the average boresight position
        args=(chosen_fpus, phys_i, az_i, el_i, fpu_fits_i, fpu_rel_bsight),
        method="BFGS",
        tol=1e-4,
    )
    if res.success:
        az, el, roll = res.x
        # cov = 0.5 * res.hess_inv
        # stds = np.diag(cov)
        RMS = mu.milestone_fit_all(
            res.x, chosen_fpus, phys_i, az_i, el_i, fpu_fits_i, fpu_rel_bsight
        )
        with open(save_file_vary_noise, "a+") as f:
            write_str = f"{noise_arc:.0f}, {RMS:.6f}, {az:.6f}, {el:.6f}, {roll:.6f}\n"
            f.write(write_str)
    U.log(f"Completed vary noise: {noise_arc:d} arcmin, sim {i:d}!")
    return job


def line_func(x, a, b):
    return a * x + b


def fit_vary_noise(tsp, bsight_avg):
    def fit_line(xdata, ydata, yerr, guesses):
        dat = np.array([xdata, ydata, yerr]).T
        new_dat = []

        for i in range(len(dat)):
            if not np.isnan(dat[i]).any():
                new_dat.append(dat[i])
        new_dat = np.array(new_dat).T

        popt, pcov = curve_fit(
            line_func, new_dat[0], new_dat[1], sigma=new_dat[2], p0=guesses
        )
        xret = np.linspace(np.nanmin(xdata), np.nanmax(xdata), 1000)
        yret = line_func(xret, *popt)
        return xret, yret, popt

    # Fit a line to the data
    inp_noise_sim, rms_sim, fits_sim = [], [], []

    # input_noise, rms, az_fit, el_fit, roll_fit
    with open(save_file_vary_noise, "r") as f:
        for line in f:
            if not line.startswith("#"):
                temp = line.rstrip().split(",")
                # Don't read a zero noise sim; it screws up the fit because it has
                # zero variance
                if int(temp[0]) != 0:
                    inp_noise_sim.append(int(temp[0]))
                    rms_sim.append(float(temp[1]))
                    fits_sim.append([float(t) for t in temp[2:5]])

    inp_noise_sim = np.array(inp_noise_sim)
    rms_sim, fits_sim = np.array(rms_sim), np.array(fits_sim)
    num_samples = len(rms_sim)

    var = np.zeros((num_samples, 3))
    for i in range(num_samples):
        for j in range(3):
            var[i, j] = (fits_sim[i, j] - bsight_avg[j]) ** 2

    # Bin the rms
    bins, std, err = bin_data(rms_sim, var, np.max(tsp["rms"]))
    bin_centers = bins[:-1] + (bins[1] - bins[0]) / 2

    line_fits = np.zeros((3, 2))
    plot_xy = np.zeros((3, 2, 1000)) * np.NAN
    median_errs = np.zeros((3))
    for i in range(3):
        x, y, fit = fit_line(bin_centers, std[:, i], err[:, i], [0.05, 0.01])
        plot_xy[i] = np.array([x, y])
        line_fits[i] = fit
        median_errs[i] = line_func(tsp["median_rms"], *fit)

    # Plot results
    if args.make_plots:
        fig, axes = plt.subplots(1, 3, figsize=(16, 5))

        axes[0].set_title("AZ")
        axes[1].set_title("EL")
        axes[2].set_title("Roll")

        ylabels = [
            "Recovered AZ Error (arcmin)",
            "Recovered EL Error (arcmin)",
            "Recovered Roll Error (arcmin)",
        ]
        for a, ax in enumerate(axes):
            ax.stairs(std[:, a], bins, color="C4")
            ax.errorbar(
                bin_centers,
                std[:, a],
                yerr=err[:, a],
                fmt="o",
                capsize=2,
                color="C4",
                label="Sims",
            )

            ax.plot(
                *plot_xy[a],
                label=f"slope:{line_fits[a,0]:.3f}, int:{line_fits[a,1]:.3f} arcmin",
                color="k",
                zorder=9,
            )
            ax.set_xlabel("Fit RMS (arcmin)", fontsize=13)
            ax.set_ylabel(ylabels[a], fontsize=13)
            ax.yaxis.label.set_color("C4")
            ax.spines["left"].set_color("C4")
            ax.tick_params(axis="y", colors="C4")

            ax2 = ax.twinx()
            ax2.set_ylabel("# of detectors", fontsize=13)
            ax2.yaxis.label.set_color("C1")
            ax2.spines["right"].set_color("C1")
            ax2.tick_params(axis="y", colors="C1")
            data_hist, data_bins = np.histogram(tsp["rms"], bins=30)
            ax2.stairs(data_hist, data_bins, label="Data RMS", color="C1")

            median_err = line_fits[a, 0] * tsp["median_rms"] + line_fits[a, 1]
            ax.scatter(
                [tsp["median_rms"]],
                [median_err],
                c="k",
                label=f"Median RMS Error: {median_err:.3f} arcmin",
                zorder=9,
            )

            ax.legend(loc="upper left")
            ax2.legend(loc="upper right")

        fig.suptitle(
            f"Sims {title_tag}, {tsp['median_num_dets']} detectors per fit", fontsize=14
        )
        plt.tight_layout()
        plt.savefig(os.path.join(save_plots, f"sim_vary_noise_{total_tag}.png"))

    U.log("\nFinished plotting varying noise sims!\n")
    return bins, bin_centers, inp_noise_sim, rms_sim, line_fits


def fit_inj_noise_vs_rms(tsp, bins, bin_centers, inp_noise_sim, rms_sim):
    # Map the inp_noise_sim values to the bins
    binned_inp_noise_sim = []
    for i in range(len(bin_centers)):
        binned_inp_noise_sim.append([])
        b = (bins[i], bins[i + 1])
        for j in range(len(inp_noise_sim)):
            # If the j'th RMs fits in the ith bin record the inp_noise_sim for that bin
            if b[0] < rms_sim[j] and b[1] > rms_sim[j]:
                binned_inp_noise_sim[i].append(inp_noise_sim[j])

    mean_binned_inp_noise, std_binned_inp_noise = np.zeros(
        (len(bin_centers))
    ), np.zeros((len(bin_centers)))
    for i, inp_n in enumerate(binned_inp_noise_sim):
        mean_binned_inp_noise[i] = np.mean(inp_n)
        std_binned_inp_noise[i] = np.std(inp_n)

    f = interp1d(bin_centers, mean_binned_inp_noise, kind="linear")
    median_inp_noise = f(tsp["median_rms"])

    # Plot results
    if args.make_plots:
        fig, ax = plt.subplots(1, 1, figsize=(6, 5))
        ax.stairs(mean_binned_inp_noise, bins, color="C0")
        ax.errorbar(
            bin_centers,
            mean_binned_inp_noise,
            yerr=std_binned_inp_noise,
            fmt="o",
            capsize=2,
            color="C0",
            label="Binned Sim",
        )
        x = np.linspace(bin_centers[0], bin_centers[-1], 1000)
        ax.plot(x, f(x), label="Interpolated", color="C3", zorder=8)
        ax.scatter(
            [tsp["median_rms"]],
            [median_inp_noise],
            label=f"Median ({tsp['median_rms']:.2f}, {median_inp_noise:.2f})",
            c="k",
            zorder=9,
            marker="d",
        )
        ax.scatter(rms_sim, inp_noise_sim, zorder=0, c="C1", label="All Sim")

        ax.set_ylabel("Input Noise Sim (arcmin)")
        ax.set_xlabel("Fit RMS (arcmin)")
        ax.set_title("Injected noise to skygrid fit RMS")

        ax.legend()
        plt.savefig(os.path.join(save_plots, f"sim_injected_noise_fit_{total_tag}.png"))

    U.log("\nFinished interpolating! Found noise injection required for median RMS.\n")
    return median_inp_noise


def vary_numdets_partition_jobs(args, tsp, median_inp_noise, det_steps):
    # Keep track of # of previous runs
    saved_runs = {}
    for val in det_steps:
        saved_runs[val] = 0

    if not os.path.exists(save_file_vary_numdets):
        with open(save_file_vary_numdets, "w") as f:
            f.write(
                f"# Input noise: {median_inp_noise:.3f} arcmin. rms in arcmin, fits in deg\n"
            )
            f.write(f"# num_dets, rms, az_fit, el_fit, roll_fit\n")
    else:
        with open(save_file_vary_numdets, "r") as f:
            for line in f:
                if not line.startswith("#"):
                    temp_numdets = int(line.split(",")[0])
                    try:
                        saved_runs[temp_numdets] += 1
                    except:
                        pass
    jobs = []
    for n_dets in det_steps:
        for i in range(args.nsims):
            # Only solve and save if we don't have enough sims saved for this noise set
            if saved_runs[n_dets] < args.nsims:
                jobs.append(
                    [
                        n_dets,
                        i,
                        args,
                        tsp,
                        bsight_avg,
                        fpu_rel_bsight,
                        fpu_fits,
                        median_inp_noise,
                    ]
                )
    return jobs


def gen_vary_numdets_sims(job):
    n_dets, i, args, tsp, bsight_avg, fpu_rel_bsight, fpu_fits, median_inp_noise = job
    U.log(f"Vary numdets: {n_dets:d} arcmin, sim {i:d}")
    # Generate random numbers from seed so we can rerun any incomplete sims
    np.random.seed(n_dets * 10000 + i)

    # Choose which fpu each detector is for. Create chips to draw from
    # This prevents drawing more of an fpu than there are detectors
    fpu_chips = []
    for f in args.fpus:
        # If running pairs, treat the detectors as phys detectors. else, mux
        if args.run_pairs:
            num_available_phys = len(fpu_fits[f]["phys_all"])
            fpu_chips.extend([f for j in range(num_available_phys)])
        else:
            num_available_mux = len(fpu_fits[f]["mux_all"])
            fpu_chips.extend([f for j in range(num_available_mux)])

    chosen_fpus_temp = np.random.choice(fpu_chips, n_dets, replace=False)
    chosen_fpus, counts = np.unique(chosen_fpus_temp, return_counts=True)

    # For each fpu, choose that number of detectors. Grab their values
    phys_i, az_i, el_i = [], [], []
    fpu_fits_i = {}
    for chosen_fpu, count in zip(chosen_fpus, counts):
        if args.run_pairs:
            num_available_phys = len(fpu_fits[chosen_fpu]["phys_all"])
            det_inds = np.random.choice(
                np.arange(num_available_phys).astype(int), count, replace=False
            )
        else:
            num_available_mux = len(fpu_fits[chosen_fpu]["mux_all"])
            det_inds = np.random.choice(
                np.arange(num_available_mux).astype(int), count, replace=False
            )

        phys_i.append(fpu_fits[chosen_fpu]["phys_all"][det_inds])
        # Inject noise in the AZ and EL values
        az = fpu_fits[chosen_fpu]["az_all"][det_inds]
        el = fpu_fits[chosen_fpu]["el_all"][det_inds]

        mean = np.array([0, 0])
        # Use predicted median fit errors for covariance
        # covariance is noise squared, but take a sqrt to distribute in both dimensions, so it is just noise in diagonal
        cov = np.array([[1, 0], [0, 1]]) * median_inp_noise / 60.0
        noise = np.random.multivariate_normal(mean, cov, size=(len(az),))
        az_i.append(az + noise[:, 0])
        el_i.append(el + noise[:, 1])

        # Get a dict of just the fit value to give to our fit function
        fpu_fits_i[chosen_fpu] = fpu_fits[chosen_fpu]["fit"]

    res = minimize(
        mu.milestone_fit_all,
        bsight_avg,  # our p0 is the average boresight position
        args=(chosen_fpus, phys_i, az_i, el_i, fpu_fits_i, fpu_rel_bsight),
        method="BFGS",
        tol=1e-4,
    )
    if res.success:
        az, el, roll = res.x
        # cov = 0.5 * res.hess_inv
        # stds = np.diag(cov)
        # print_str = f"Found: bsight_angle={roll:.4f} +/- {stds[0]:.4f}, bsight_offset=[{az:.4f} +/- {stds[1]:.4f}, {el:.4f} +/- {stds[2]:.4f}]."
        # print(print_str)

        RMS = mu.milestone_fit_all(
            res.x, chosen_fpus, phys_i, az_i, el_i, fpu_fits_i, fpu_rel_bsight
        )

        with open(save_file_vary_numdets, "a+") as f:
            write_str = f"{n_dets:.0f}, {RMS:.6f}, {az:.6f}, {el:.6f}, {roll:.6f}\n"
            f.write(write_str)

    U.log(f"Completed vary numdets: {n_dets:d} arcmin, sim {i:d}!")
    return job


def log_func(x, a, b, c):
    return a * np.log(x) ** 2 + b * np.log(x) + c


def fit_vary_numdets(tsp, bsight_avg, median_inp_noise):
    def fit_log(xdata, ydata, yerr):
        dat = np.array([xdata, ydata, yerr]).T
        new_dat = []

        for i in range(len(dat)):
            if not np.isnan(dat[i]).any():
                new_dat.append(dat[i])
        new_dat = np.array(new_dat).T

        popt, pcov = curve_fit(
            log_func, new_dat[0], new_dat[1], sigma=new_dat[2], p0=[40, 0.2, 50]
        )
        xret = np.linspace(np.nanmin(xdata), np.nanmax(xdata), 1000)
        yret = log_func(xret, *popt)
        return xret, yret, popt

    # Estimate error per det_step
    num_dets_sim, fits_sim = [], []
    # num_dets, rms, az_fit, el_fit, roll_fit
    with open(save_file_vary_numdets, "r") as f:
        for line in f:
            if not line.startswith("#"):
                temp = line.rstrip().split(",")
                num_dets_sim.append(int(temp[0]))
                fits_sim.append([float(t) for t in temp[2:5]])
    # rms are in arcmin, fits in degrees
    num_dets_sim = np.array(num_dets_sim)
    fits_sim = np.array(fits_sim)

    # Get an std per sample
    det_steps = np.unique(num_dets_sim)

    std = np.zeros((len(det_steps), 3))
    standard_err = np.zeros((len(det_steps), 3))
    for i, det_step in enumerate(det_steps):
        det_step_inds = np.argwhere(num_dets_sim == det_step).flatten()
        var_temp = []
        for det_step_ind in det_step_inds:
            var_temp.append((fits_sim[det_step_ind, :] - bsight_avg) ** 2)
        var_temp = np.array(var_temp)
        std[i, :] = np.sqrt(np.mean(var_temp, axis=0))

        std_std = np.std(np.sqrt(var_temp), axis=0)
        # print(std_var,  np.sqrt(len(var_temp)))
        standard_err[i, :] = std_std / np.sqrt(len(var_temp))

    # Convert std and standard error to arcmin
    std *= 60.0
    standard_err *= 60.0

    plot_xy = np.zeros((3, 2, 1000)) * np.NAN
    log_fits = np.zeros((3, 3))
    try:
        for i in range(3):
            x, y, fit = fit_log(det_steps, std[:, i], standard_err[:, i])
            plot_xy[i] = np.array([x, y])
            log_fits[i] = fit
    except:
        raise RuntimeError("Cant exp fit")
    median_errs = np.zeros((3))
    for i in range(3):
        median_errs[i] = log_func(tsp["median_num_dets"], *log_fits[i])

    # Plot results
    if args.make_plots:
        fig, axes = plt.subplots(1, 3, figsize=(16, 5))
        # ticksp = round(det_steps[-1] / 30)

        axes[0].set_title("AZ")
        axes[1].set_title("EL")
        axes[2].set_title("Roll")
        ylabels = [
            "Recovered AZ Error (arcmin)",
            "Recovered EL Error (arcmin)",
            "Recovered Roll Error (arcmin)",
        ]

        for a, ax in enumerate(axes):
            ax.errorbar(
                det_steps,
                std[:, a],
                yerr=standard_err[:, a],
                label="Sims",
                color="C0",
                fmt="o",
                capsize=2,
            )
            ax.set_xlabel("# of detectors used in fit", fontsize=13)
            ax.set_ylabel(ylabels[a], fontsize=13)
            ax.yaxis.label.set_color("C0")
            ax.spines["left"].set_color("C0")
            ax.tick_params(axis="y", colors="C0")
            # ax.set_xticks(det_steps[::ticksp])

            ax.set_ylim(0, None)
            ax.plot(
                *plot_xy[a],
                label=f"a:{log_fits[a][0]:.1f} arcmin, b:{log_fits[a][1]:.2f}, c:{log_fits[a][2]:.1f} arcmin",
                color="k",
                zorder=9,
            )

            ax2 = ax.twinx()
            ax2.set_ylabel("# of detectors", fontsize=13)
            ax2.yaxis.label.set_color("C1")
            ax2.spines["right"].set_color("C1")
            ax2.tick_params(axis="y", colors="C1")
            data_bins = np.linspace(0.1, 3, 30)
            data_bins = 10**data_bins
            data_hist, data_bins = np.histogram(tsp["num_dets"], bins=data_bins)
            ax2.stairs(data_hist, data_bins, label="Data RMS", color="C1")

            ax.scatter(
                [tsp["median_num_dets"]],
                [median_errs[a]],
                c="k",
                label=f"Median # Dets Error: {median_errs[a]:.3f} arcmin",
                zorder=9,
            )
            ax.legend(loc="upper left")
            ax.set_xscale("log")
            ax2.legend(loc="upper right")

        fig.suptitle(
            f"Sims {title_tag}, {median_inp_noise:.2f} arcmin noise injected",
            fontsize=14,
        )
        plt.tight_layout()
        plt.savefig(os.path.join(save_plots, f"sim_vary_numdets_{total_tag}.png"))
    return log_fits


################################################################################

if __name__ != "__main__":
    raise SystemExit

parser = argparse.ArgumentParser(description="Grid search from a guess bolotable")
grp = parser.add_mutually_exclusive_group(required=True)
parser.add_argument(
    "--fpus",
    nargs="+",
    type=int,
    help="Fpus to run milestone fitting on. Add in order!",
)
parser.add_argument(
    "--run-tag",
    default=None,
    help="Tag used for this deprojection run",
)
parser.add_argument(
    "--max-noise",
    type=int,
    default=70,
    help="Maximum injected random normal noise for noise varying sims, in arcmin",
)
parser.add_argument(
    "--nsims",
    type=int,
    default=10,
    help="Number of identical sims to run for both noise varying and det number varying sims",
)
parser.add_argument(
    "--chunk-size",
    type=int,
    default=10,
    help=f"Chunk size to run, in minutes",
)
parser.add_argument(
    "--run-pairs",
    action="store_true",
    default=False,
    help=f"Run over detector pairs instead of individual detectors (old method)",
)
parser.add_argument(
    "--turn-data",
    default="none",
    help=f"Run turn data? Specify left/right/none (looking for left/right edge behavior)",
)
parser.add_argument(
    "--deg-thresh",
    type=int,
    default=10,
    help=f"Degree of turnarounds for turn data (looking for left/right edge behavior)",
)
parser.add_argument(
    "--make-plots",
    action="store_true",
    default=False,
    help=f"Make plots of the sim results",
)
parser.add_argument(
    "--write-uncleaned",
    action="store_true",
    default=False,
    help=f"Apply sim based error estimation on the milestones and save the results",
)
grp.add_argument(
    "--submit",
    action="store_true",
    default=False,
    help=f"Generate and submit a slurm script for this job",
)
grp.add_argument(
    "--run",
    action="store_true",
    default=False,
    help=f"Run this job directly, no slurm submission.",
)

################################################################################
Y_det = {1: False, 2: False, 3: True, 4: True, 5: True, 6: False}

# By default, put the log folder wherever this script is
workdir = os.path.join(os.path.dirname(os.path.abspath(__file__)), f"logs_error_est_s2")
if not os.path.exists(workdir):
    os.makedirs(workdir)


# FIX mem, time.
# May need to increase file limit: ulimit -n 2048
jp = JobArgumentParser(
    "ms_error_est", mem=16, time=24, omp_threads=1, workdir=workdir
)  # , nodes='birdeater')
jp.add_arguments(parser)
args = parser.parse_args()
jp.set_job_opts(args)

if args.run_tag is None:
    raise ValueError(
        "Must specify a --run-tag to know what dataset to grab and save as"
    )
if args.turn_data == "none":
    args.turn_data = None

start_t_main = time.time()

# Initialize Unifile
U = sa.MPIUnifileMap(
    flight=2,
    default_latest=True,
    tod_product="raw",
)

# Tag of whole flight dp fit
total_tag = ud.get_tags_all_fpus(
    args.fpus, run_pairs=args.run_pairs, chunk_size=args.chunk_size
)
if args.turn_data is not None:
    total_tag += f"_{args.turn_data}_{args.deg_thresh}deg"

data_root = os.path.join("/data_fast/sureng/s2_tod/deprojection/deproj", args.run_tag)

# Where the skygrid fits and boresight correction are stored
dp_fit_dir = os.path.join(data_root, "skygrid_fits")

# Where the raw milestone is stored
timestream_file = os.path.join(
    data_root, "all_fpus_milestones", f"ts_s2_{total_tag}.txt"
)

# Where the sims for this script will be stored
save_sims_dir = os.path.join(data_root, "all_fpus_ms_sim")
save_file_vary_noise = os.path.join(save_sims_dir, f"sim_vary_noise_{total_tag}.txt")
save_file_vary_numdets = os.path.join(
    save_sims_dir, f"sim_vary_numdets_{total_tag}.txt"
)

# Where the final output of sims estimate applied to milestones will be stored
save_uncleaned_dir = os.path.join(data_root, "all_fpus_milestones_final")
if args.turn_data is None:
    save_uncleaned = os.path.join(
        save_uncleaned_dir, f"x_avg_uncleaned_{args.chunk_size}min_00.txt"
    )
else:
    save_uncleaned = os.path.join(
        save_uncleaned_dir,
        f"x_avg_uncleaned_{args.chunk_size}min_{args.turn_data}_{args.deg_thresh}deg_00.txt",
    )

# Where plots will be stored
save_plots = (
    f"/global_home/sureng/s2_tod/deprojection/deproj/plots/{args.run_tag}/sims/"
)
# Title of plots
title_tag = f"Simult. fit, {args.chunk_size} min chunks"

if U.is_mpi_root():
    if not os.path.exists(save_sims_dir):
        os.makedirs(save_sims_dir)
    if not os.path.exists(save_uncleaned_dir):
        os.makedirs(save_uncleaned_dir)
    if not os.path.exists(save_plots):
        os.makedirs(save_plots)


# Set the log path
U.set_logfile(os.path.join(workdir, f"log_error_est_{args.chunk_size}min.log"))

################################################################################

if args.run:
    U.barrier()
    bsight_avg, fpu_rel_bsight, fpu_fits, tsp = 0, 0, 0, 0
    if U.is_mpi_root():
        # Load and calculate whole flight all fpu fit parameters
        bsight_avg, fpu_rel_bsight, fpu_fits = load_full_flight_fit_params(args)
        # Note that bsight_avg should be nearly zero, since that was absorbed by the global/lester offset
        # Load the milestone timestream parameters
        tsp = load_timestream_params(timestream_file)
    bsight_avg, fpu_rel_bsight, fpu_fits, tsp = U.bcast(
        bsight_avg, fpu_rel_bsight, fpu_fits, tsp
    )

    ############################################################################
    # 1. Pick median_num_dets detectors at random, inject noise, try to fit.
    ############################################################################
    noise_arcmin = np.arange(0, args.max_noise, 1).astype(int)

    U.log(f"Starting noise varying sims...", root=True)
    U.log(f"Save file: {save_file_vary_noise}", root=True)

    jobs = []
    if U.is_mpi_root():
        # Package the jobs per chunk
        jobs = vary_noise_partition_jobs(
            args, tsp, noise_arcmin, bsight_avg, fpu_rel_bsight, fpu_fits
        )
    jobs = U.bcast(jobs)
    U.barrier()

    # Executor must be created on all processes, even though the root
    # process does the job distribution
    with U.executor() as executor:
        if U.is_mpi_root():
            U.log(f"Processing {len(jobs)} jobs")
            # Generate a simulated chunk with fixed injected noise, fit it and record the rms, az, el, roll
            # Each job will write it's result into the save_file, will be a bit disordered
            for job in executor.map(gen_vary_noise_sims, jobs):
                # Below is needed to send any exceptions from calc func to the user
                noise_arc, i, _, _, _, _, _ = job
                U.log(
                    f"Successfully finished vary noise: {noise_arc:d} arcmin, sim {i:d}!"
                )

    U.barrier()
    # Fit the noise varying sims and plot if desired
    if U.is_mpi_root():
        bins, bin_centers, inp_noise_sim, rms_sim, line_fits = fit_vary_noise(
            tsp, bsight_avg
        )

    ############################################################################
    # 2. Fit relationship between injected noise and fit RMS from noise varying sim
    ############################################################################
    if U.is_mpi_root():
        median_inp_noise = fit_inj_noise_vs_rms(
            tsp, bins, bin_centers, inp_noise_sim, rms_sim
        )

    ############################################################################
    # 3. Pick median_inp_noise and vary number of detectors, and try to fit.
    ############################################################################

    # Choose data for every new detector up to 20, then by skipping 10
    det_steps = np.arange(3, 20, 1).astype(int), np.arange(
        20, tsp["max_num_dets"] + 1, 10
    ).astype(int)
    det_steps = np.concatenate(det_steps)

    U.log(f"Starting detector number varying sims...", root=True)
    U.log(f"Save file: {save_file_vary_numdets}", root=True)

    if U.is_mpi_root():
        # Package the jobs per chunk
        jobs = vary_numdets_partition_jobs(args, tsp, median_inp_noise, det_steps)
    jobs = U.bcast(jobs)
    U.barrier()

    # Executor must be created on all processes, even though the root
    # process does the job distribution
    with U.executor() as executor:
        if U.is_mpi_root():
            U.log(f"Processing {len(jobs)} jobs")
            # Generate a simulated chunk with fixed injected noise, fit it and record the rms, az, el, roll
            # Each job will write it's result into the save_file, will be a bit disordered
            for job in executor.map(gen_vary_numdets_sims, jobs):
                # Below is needed to send any exceptions from calc func to the user
                n_dets, i, _, _, _, _, _, _ = job
                U.log(
                    f"Successfully finished vary numdets: {n_dets:d} arcmin, sim {i:d}!"
                )

    U.barrier()
    # Fit the noise varying sims and plot if desired
    if U.is_mpi_root():
        log_fits = fit_vary_numdets(tsp, bsight_avg, median_inp_noise)

    ############################################################################
    # 4. Combine both estimators, picking the larger one to get an errorbar per milestone
    ############################################################################
    if U.is_mpi_root():
        errorbar = np.zeros_like(tsp["num_dets"])

        # Calculate the linear noise estimate
        linear_ests = np.zeros((3, len(tsp["rms"])))
        for i in range(3):
            linear_ests[i] = line_func(tsp["rms"], *line_fits[i])

        # Calculate the log poly noise estimate
        log_ests = np.zeros((3, len(tsp["num_dets"])))
        for i in range(3):
            log_ests[i] = log_func(tsp["num_dets"], *log_fits[i])

        print("Linear estimate average", np.mean(linear_ests, axis=1))
        print("Polynimial Log estimate", np.mean(log_ests, axis=1))
        # For each milestone, for each az, el, roll, pick whichever gives the higher value
        largest_ests = [np.maximum(linear_ests[i], log_ests[i]) for i in range(3)]
        largest_ests = np.array(largest_ests)

        ################################################################################
        # Write results
        if args.write_uncleaned:
            with open(save_uncleaned, "w") as f:
                f.write(f"# Simult. fit milestones with {args.chunk_size}-min chunks.")
                f.write(
                    " Reported values relative to in-flight pointing. Sim based average "
                )
                f.write(
                    f"errors: {np.mean(largest_ests[0]):.4f}, {np.mean(largest_ests[1]):.4f}, and {np.mean(largest_ests[2]):.4f} degrees for AZ, EL, Roll.\n"
                )
                f.write(
                    "# None, degrees, degrees, degrees, degrees, degrees, degrees, degrees, degrees, degrees\n"
                )
                f.write(
                    "# sample, delta_AZ, delta_EL, delta_Roll, sigma_delta_AZ, sigma_delta_EL, sigma_delta_Roll, fit_err_AZ, fit_err_EL, fit_err_Roll\n"
                )
                for samp, v, e, fe in zip(
                    tsp["samples"],
                    tsp["vals"].T,
                    largest_ests.T / 60.0,
                    tsp["fit_errs"].T,
                ):  # convert errors back to degrees
                    f.write(f"{samp:d}, {v[0]:.6f}, {v[1]:.6f}, {v[2]:.6f}, ")
                    f.write(f"{e[0]:.6f}, {e[1]:.6f}, {e[2]:.6f}, ")
                    f.write(f"{fe[0]:.6f}, {fe[1]:.6f}, {fe[2]:.6f}\n")

        U.log(
            "Completed all jobs in {} hrs".format(
                (time.time() - start_t_main) / 3600.0
            ),
            root=True,
        )


# Generating and submitting the slurm job script
if args.submit:
    cmd = os.path.abspath(sys.argv[0]) + " --run"
    cmd += f" --fpus"
    for fpu in args.fpus:
        cmd += f" {fpu}"
    cmd += f" --run-tag {args.run_tag}"
    cmd += f" --max-noise {args.max_noise}"
    cmd += f" --nsims {args.nsims}"
    cmd += f" --chunk-size {args.chunk_size}"
    if args.run_pairs:
        cmd += " --run-pairs"
    if args.turn_data is not None:
        cmd += f" --turn-data {args.turn_data}"
    cmd += f" --deg-thresh {args.deg_thresh}"
    if args.make_plots:
        cmd += f" --make-plots"
    if args.write_uncleaned:
        cmd += f" --write-uncleaned"

    jp.submit(cmd)
    print("submitted:", cmd)
