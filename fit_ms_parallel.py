#!/usr/bin/env python
import os
import sys
import time
import argparse
import numpy as np
import spider_analysis as sa
from spider_analysis.batch import JobArgumentParser
from scipy.optimize import minimize

import util_deproj as ud
import mapmaking_util as mu

# Find the whole flight averaged pointing by iterating on offsets

# To run on a computer in series:
# python fit_ms_parallel.py --run
# To run in parallel:
# mpiexec -n 10 python fit_ms_parallel.py --run

# To submit using slurm on a cluster:
# python fit_ms_parallel.py --submit --ppn 28
# Extra submit options are available as needed. See:
# python fit_ms_parallel.py --help

################################################################################


# Load and calculate whole flight full fpu fit parameters
def load_fpu_fits(args, dp_fit_dir):
    fpus, chunk_size, run_pairs = (
        args.fpus,
        args.chunk_size,
        args.run_pairs,
    )

    # Load the boresight from it's file
    boresight = ud.read_boresight_file(
        dp_fit_dir, chunk_size=chunk_size, run_pairs=run_pairs
    )
    # Store the full flight average fits per fpu
    fpu_fits = {}
    # Store the fpu AZ, EL, Roll relative to boresight
    fpu_locs = {}

    for fpu in fpus:
        whole_flight_fit = ud.read_fit_file(
            fpu, dp_fit_dir, chunk_size=chunk_size, flattened=True, run_pairs=run_pairs
        )
        fpu_fits[fpu] = whole_flight_fit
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
        fpu_locs[fpu] = np.array([center[0], center[1], rot])

    for fpu in fpus:
        U.log(
            f"FPU {fpu}: {fpu_locs[fpu][0]:.3f}, {fpu_locs[fpu][1]:.3f}, {fpu_locs[fpu][2]:.3f}",
            root=True,
        )

    return fpu_fits, fpu_locs, boresight


# Read every channel and record data from those that converged, ordered by chunk
def read_converged_dp_iter(data_root, args, boresight):
    (
        fpus,
        chunk_size,
        delta_thresh,
        milestones_thresh,
        copoint_dist_thresh,
        turn_data,
        deg_thresh,
        run_pairs,
    ) = (
        args.fpus,
        args.chunk_size,
        args.delta_thresh,
        args.milestones_thresh,
        args.copoint_dist_thresh,
        args.turn_data,
        args.deg_thresh,
        args.run_pairs,
    )
    fit_data_all = {}

    for fpu in fpus:
        if run_pairs:
            load_dict = ud.load_and_thresh_data(
                fpu,
                data_root,
                chunk_size=chunk_size,
                delta_thresh=delta_thresh,
                milestones_thresh=milestones_thresh,
                copoint_dist_thresh=copoint_dist_thresh,
                ret_all=True,
                turn_data=turn_data,
                deg_thresh=deg_thresh,
            )
            channels = load_dict["channels"]
            phys_channels = load_dict["phys_channels"]
            num_pairs = len(phys_channels.keys())
            U.log(
                f"FPU {fpu}: Left with {num_pairs} pairs of detectors after cuts",
                root=True,
            )
        else:
            load_dict = ud.load_and_thresh_data_indiv(
                fpu,
                data_root,
                chunk_size=chunk_size,
                delta_thresh=delta_thresh,
                milestones_thresh=milestones_thresh,
                ret_all=True,
                turn_data=turn_data,
                deg_thresh=deg_thresh,
            )
            channels = load_dict["channels"]
            phys_channels = load_dict["phys_channels"]
            num_dets = len(channels)
            U.log(f"FPU {fpu}: Left with {num_dets} detectors after cuts", root=True)

        chunk_inds = load_dict["chunk_inds"]
        coords = load_dict["coords"]
        chunks = load_dict["chunks"]  # These ARE NOT identical across fpus

        # Need to collate data by chunk now instead of by channel
        # Get a list of all shared chunk inds
        shared_chunk_inds = []
        if run_pairs:
            # Store a single value per detector pair
            for phys, channels in phys_channels.items():
                # Doesn't matter which channel you use of the pair
                shared_chunk_inds = np.union1d(
                    shared_chunk_inds, chunk_inds[channels[0]]
                )
                # This will already be sorted
            fit_data = []
            for chunk_ind in shared_chunk_inds:
                chunk_phys, chunk_az, chunk_el = [], [], []
                for phys, channels in phys_channels.items():
                    if len(np.where(chunk_inds[channels[0]] == chunk_ind)[0]):
                        chunk_ind_c = np.where(chunk_inds[channels[0]] == chunk_ind)[0][
                            0
                        ]
                        # Average the positions between detectors and subtract by the boresight
                        avg_coords = (
                            np.mean([coords[c][chunk_ind_c] for c in channels], axis=0)
                            - boresight
                        )
                        chunk_phys.append(phys)
                        chunk_az.append(avg_coords[0])
                        chunk_el.append(avg_coords[1])
                fit_data.append(
                    [
                        chunks[int(chunk_ind)]["start"],
                        chunks[int(chunk_ind)]["end"],
                        chunk_phys,
                        np.array(chunk_az),
                        np.array(chunk_el),
                    ]
                )
            fit_data_all[fpu] = fit_data

        else:
            # Store each channel independently, duplicating the chunk_phys for detector pairs
            for channel in channels:
                # Doesn't matter which channel you use of the pair
                shared_chunk_inds = np.union1d(shared_chunk_inds, chunk_inds[channel])
                # This will already be sorted
            fit_data = []
            for chunk_ind in shared_chunk_inds:
                chunk_phys, chunk_az, chunk_el = [], [], []
                for phys, channels in phys_channels.items():
                    for channel in channels:
                        if len(np.where(chunk_inds[channel] == chunk_ind)[0]):
                            chunk_ind_c = np.where(chunk_inds[channel] == chunk_ind)[0][
                                0
                            ]
                            chunk_phys.append(phys)
                            # Subtract off the boresight from the per-detector per-chunk positions
                            chunk_az.append(
                                coords[channel][chunk_ind_c][0] - boresight[0]
                            )
                            chunk_el.append(
                                coords[channel][chunk_ind_c][1] - boresight[1]
                            )
                fit_data.append(
                    [
                        chunks[int(chunk_ind)]["start"],
                        chunks[int(chunk_ind)]["end"],
                        chunk_phys,
                        np.array(chunk_az),
                        np.array(chunk_el),
                    ]
                )
            fit_data_all[fpu] = fit_data

    # Collate across fpus so that all are organized by chunk_start
    shared_chunk_starts = []
    for fpu in fpus:
        all_chunk_starts = [
            fit_data_all[fpu][i][0] for i in range(len(fit_data_all[fpu]))
        ]
        shared_chunk_starts = np.union1d(shared_chunk_starts, all_chunk_starts)
    shared_chunk_starts = np.asarray(shared_chunk_starts).astype(int)

    fit_data_per_chunk = []
    for chunk_start in shared_chunk_starts:
        temp_chunk_end, temp_fpus, temp_phys, temp_az, temp_el = [], [], [], [], []
        for f, fpu in enumerate(fpus):
            all_chunk_starts = [
                fit_data_all[fpu][i][0] for i in range(len(fit_data_all[fpu]))
            ]
            if chunk_start in all_chunk_starts:
                loc = all_chunk_starts.index(chunk_start)
                temp_fpus.append(fpu)
                temp_chunk_end.append(fit_data_all[fpu][loc][1])
                temp_phys.append(fit_data_all[fpu][loc][2])
                temp_az.append(fit_data_all[fpu][loc][3])
                temp_el.append(fit_data_all[fpu][loc][4])
        if len(temp_fpus) != 0:
            # These should all be equal. Catch if they are not
            if len(set(temp_chunk_end)) != 1:
                raise ValueError(
                    "Some chunks are not equal to others in start and stop"
                )
            temp_list = [
                chunk_start,
                temp_chunk_end[0],
                temp_fpus,
                temp_phys,
                temp_az,
                temp_el,
            ]
            fit_data_per_chunk.append(temp_list)
    return fit_data_per_chunk


def partition_jobs(
    args, fpu_fits, fpu_locs, fit_data_per_chunk, save_file, save_header
):
    # Read what's already there to not duplicate work
    if os.path.exists(save_file):
        ran_all = ud.read_milestone_timestream(save_file)
        if len(ran_all) == 0:
            ran_samples = []
        else:
            ran_samples = ran_all[2]
    else:
        ran_samples = []
        with open(save_file, "a+") as f:
            f.write(save_header)

    jobs = []
    ct = 0
    for fit_dat in fit_data_per_chunk:
        jobs.append([args, fpu_fits, fpu_locs, fit_dat, save_file, ran_samples])
        if ct == 0:
            ct += 1
    return jobs


# Fit the fpu grid to the available per-detector milestones to get global AZ, EL, and Roll
def calc_skygrid_fits(job):
    args, fpu_fits, fpu_locs, fit_dat, save_file, ran_samples = job
    chunk_start, chunk_end, chunk_fpus, chunk_phys, chunk_az, chunk_el = fit_dat

    U.log(
        f"Chunk start: {chunk_start:d}, end: {chunk_end:d}, Has fpus:{str(chunk_fpus)}"
    )
    chunk_middle = np.mean([chunk_start, chunk_end]).astype(int)

    # Define the boresight average as 0,0,0: the boresight centerng is absorbed
    # into the full flight average derived bolotable
    bsight_avg = np.array([0, 0, 0])

    if len(ud.flatten(chunk_az)) >= args.dets_num_thresh:
        # Check if this sample has already been recorded:
        if chunk_middle in ran_samples:
            U.log(
                f"Chunk start: {chunk_start:d}, end: {chunk_end:d} already run! Skipping..."
            )
        else:
            res = minimize(
                mu.milestone_fit_all,
                bsight_avg,  # our p0 is the average boresight position
                args=(chunk_fpus, chunk_phys, chunk_az, chunk_el, fpu_fits, fpu_locs),
                method="BFGS",
                tol=1e-6,  # 1e-4
            )
            if res.success:
                az, el, roll = res.x
                cov = 0.5 * res.hess_inv
                stds = np.diag(cov)
                # cov = cov.flatten()

                print_str = f"found: bsight_angle={roll:.4f} +/- {stds[0]:.4f}, bsight_offset=[{az:.4f} +/- {stds[1]:.4f}, {el:.4f} +/- {stds[2]:.4f}]."
                U.log(f"Chunk start: {chunk_start:d}, end: {chunk_end:d} {print_str}")

                rms = mu.milestone_fit_all(
                    res.x,
                    chunk_fpus,
                    chunk_phys,
                    chunk_az,
                    chunk_el,
                    fpu_fits,
                    fpu_locs,
                )
                U.log(
                    f"Chunk start: {chunk_start:d}, end: {chunk_end:d} RMS: {rms:.6f}"
                )

                with open(save_file, "a+") as f:
                    write_str = f"{len(ud.flatten(chunk_az))}, {rms:.3f}, {chunk_middle:d}, {az:.4f}, {el:.4f}, {roll:.4f}, {stds[0]:.4f}, {stds[1]:.4f}, {stds[2]:.4f},"
                    # for elem in cov:
                    #     write_str += f", {elem:.4f}"
                    write_str += "\n"
                    f.write(write_str)
    U.log(f"Completed chunk start: {chunk_start:d}, end: {chunk_end:d}!")
    return job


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
    "--delta-thresh",
    type=float,
    default=1,
    help="Threshold of final correction to keep chunks for each channel, in arcmin",
)
parser.add_argument(
    "--milestones-thresh",
    type=int,
    default=50,
    help="Minimum number of milestones per detector to be used for fitting (must be >= 1)",
)
parser.add_argument(
    "--copoint-dist-thresh",
    type=int,
    default=30,
    help=f"Minimum distance between copointed detectors to be used for fitting (arcmin). Only used if running --run-pairs",
)
parser.add_argument(
    "--dets-num-thresh",
    type=int,
    default=3,
    help=f"Minimum number of detectors allowed to use for making a milestone",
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
    "--run-tag",
    default=None,
    help="Tag used for this deprojection run",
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


# By default, put the log folder wherever this script is
workdir = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), f"logs_fit_ms_parallel_s2"
)
if not os.path.exists(workdir):
    os.makedirs(workdir)


# FIX mem, time.
# May need to increase file limit: ulimit -n 2048
jp = JobArgumentParser(
    "fit_ms_parallel", mem=16, time=24, omp_threads=1, workdir=workdir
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

data_root = os.path.join("/data_fast/sureng/s2_tod/deprojection/deproj", args.run_tag)
dp_fit_dir = os.path.join(data_root, "skygrid_fits")
save_dir = os.path.join(data_root, "all_fpus_milestones")

if not os.path.exists(save_dir):
    os.makedirs(save_dir)

if args.turn_data is None:
    save_file = os.path.join(save_dir, f"ts_s2_{total_tag}.txt")
else:
    save_file = os.path.join(
        save_dir, f"ts_s2_{total_tag}_{args.turn_data}_{args.deg_thresh}deg.txt"
    )

save_header = (
    f"# {args.run_tag} uncleaned milestones. rms in arcmin. sample in samples (fast samples)."
    "az, el, roll all in degrees\n# num_dets, rms, sample, az, el, roll, daz, del, droll\n"
)

# Set the log path
U.set_logfile(os.path.join(workdir, f"log_fit_ms_parallel_{args.chunk_size}min.log"))


################################################################################

if args.run:
    U.barrier()
    U.log(f"Save file: {save_file}", root=True)
    U.log(f"Starting milestone fitting...", root=True)

    # Load the fits, dp iter; data, and generate the jobs
    jobs = []
    if U.is_mpi_root():
        # Load the focal plane fits, FPU center locations, and boresight location
        fpu_fits, fpu_locs, boresight = load_fpu_fits(args, dp_fit_dir)
        # Load the converged per-detector milestones, with the boresight subtracted
        fit_data_per_chunk = read_converged_dp_iter(data_root, args, boresight)
        # Package the jobs per chunk
        jobs = partition_jobs(
            args, fpu_fits, fpu_locs, fit_data_per_chunk, save_file, save_header
        )

    jobs = U.bcast(jobs)
    U.barrier()
    # Executor must be created on all processes, even though the root
    # process does the job distribution
    with U.executor() as executor:
        if U.is_mpi_root():
            U.log(f"Processing {len(jobs)} jobs")
            # Calculate the best fit AZ, EL, and Roll for the grid of focal planes per chunk
            # Each job will write it's result into the save_file, will be a bit disordered
            for job in executor.map(calc_skygrid_fits, jobs):
                # Below is needed to send any exceptions from calc func to the user
                _, _, _, fit_dat, _, _ = job
                chunk_start, chunk_end, _, _, _, _ = fit_dat
                U.log(
                    f"Successfully finished  chunk start: {chunk_start:d}, end: {chunk_end:d}!"
                )

    # Sort the file to be in order by sync. Different jobs will have completed at different times
    U.barrier()
    if U.is_mpi_root():
        ran_all = ud.read_milestone_timestream(save_file)
        ran_all = ran_all[:, ran_all[2].argsort()]

        with open(save_file, "w") as f:
            f.write(save_header)
            for ra in ran_all.T:
                write_str = f"{int(ra[0]):d}, {ra[1]:.3f}, {int(ra[2]):d}, {ra[3]:.4f}, {ra[4]:.4f}, {ra[5]:.4f}, {ra[6]:.4f}, {ra[7]:.4f}, {ra[8]:.4f},"
                write_str += "\n"
                f.write(write_str)

    U.log("Completed all jobs in {} sec".format(time.time() - start_t_main), root=True)

# Generating and submitting the slurm job script
if args.submit:
    cmd = os.path.abspath(sys.argv[0]) + " --run"
    cmd += f" --fpus"
    for fpu in args.fpus:
        cmd += f" {fpu}"
    cmd += f" --delta-thresh {args.delta_thresh}"
    cmd += f" --milestones-thresh {args.milestones_thresh}"
    cmd += f" --copoint-dist-thresh {args.copoint_dist_thresh}"
    cmd += f" --dets-num-thresh {args.dets_num_thresh}"
    cmd += f" --chunk-size {args.chunk_size}"
    if args.run_pairs:
        cmd += " --run-pairs"
    if args.turn_data is not None:
        cmd += f" --turn-data {args.turn_data}"
    cmd += f" --deg-thresh {args.deg_thresh}"
    cmd += f" --run-tag {args.run_tag}"

    jp.submit(cmd)
    print("submitted:", cmd)
