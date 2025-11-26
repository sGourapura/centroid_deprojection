#!/usr/bin/env python
import os
import sys
import time
import glob
import psutil
import random
import argparse
import numpy as np
import spider_analysis as sa
from spider_analysis.base import BoloTable
from spider_analysis.batch import JobArgumentParser
import util_deproj as ud

# Find the whole flight averaged pointing by iterating on offsets

# To run on a computer in series:
# python iterate_turnarounds.py --run --fpu 1 --channel all
# To run in parallel:
# mpiexec -n 10 python iterate_turnarounds.py --run --fpu 1 --channel all

# To submit using slurm on a cluster:
# python iterate_turnarounds.py --submit --ppn 28 --fpu 1 --channel all
# Extra submit options are available as needed. See:
# python iterate_turnarounds.py --help

################################################################################

beam_prod = "beam00"
cal = "/data_fast/sureng/s2_mapmaking/s2_pl_crosscorr/cal_fwhm_01.txt"
fpu_prod = "flag_fpu02"
det_prod = "flag_det01"
sip_prod = "sip01"

y_map = "ivan_280"  # "planck_143"
flight = 2

flag_percent_thresh = 100
max_delta = 100  # If the proposed step is larger than this, stop iterating
testing = False
deg_thresh = 10  # >39 means chunks are split exactly left and right in RA

point_product = "point03"

# Overrides cal to find calibration on the fly with dot products
dot_prod_gain = False
# if args.fpu in [3,4,5]:
#     dot_prod_gain = True

################################################################################


# Find events that contain samp
def partition_chunks(chunk_size):
    # Use time chunks that don't have hwp changes in them
    min_events = U.event_partition(
        f"time_chunk_{chunk_size:d}min", event="full_flight_science"
    )
    hwps = U.event_partition("hwp_step", event="full_flight_science")
    # Only keep the events that don't fall in a hwp break
    breaks = [chunk["start"] for chunk in hwps]
    breaks += [chunk["end"] for chunk in hwps]
    # Now we want to discard any chunks that have min breaks in them
    num_removed = 0
    for event in min_events[:]:
        for brk in breaks:
            if event["start"] <= brk and brk <= event["end"]:
                min_events.remove(event)
                num_removed += 1
                break

    U.log(f"removed {num_removed} events due to location of hwp breaks")
    # # add left or right labels, doubling the number of jobs submitted
    # ret_chunks = []
    # for e, event in enumerate(min_events):
    #     for turn in ['left', 'right']:
    #         ret_chunks.append([e, event, turn])
    return min_events


def partition_jobs(fpu):
    mux_channels = good_chans[fpu]
    # randomize the detectors run on
    inds = np.arange(len(mux_channels)).astype(int)
    random.seed(10)
    random.shuffle(inds)
    mux_channels = [mux_channels[ind] for ind in inds]
    # Log all the mux channels for referencing later
    U.log(mux_channels)

    return mux_channels


def flag_turnarounds(chunk, turn, deg_thresh=10):
    def find_nearest(array, value):
        return (np.abs(array - value)).argmin()

    # Get the turnaround indicies
    inds = U.find_turnarounds(**chunk, d="RA")
    # Get the avg dist between turnarounds
    avg_dst = np.mean(np.diff(inds))
    ra = U.getdata("RA", upsample=True, **chunk)
    # Get the value between turnarounds to distinguish high and low
    mid_ra = np.mean(ra[inds])
    turn_flag = np.ones_like(ra).astype(bool)

    for center_ind in inds:
        # Determine if this is a left or right edge
        if ra[center_ind] > mid_ra:
            turn_i = "left"
            val = ra[center_ind] - deg_thresh * (24 / 360)
        else:
            turn_i = "right"
            val = ra[center_ind] + deg_thresh * (24 / 360)

        if turn_i == turn:
            left_lim = max(0, round(center_ind - avg_dst / 2))
            right_lim = min(len(ra), round(center_ind + avg_dst / 2))
            left_loc = find_nearest(ra[left_lim:center_ind], val) + left_lim
            right_loc = find_nearest(ra[center_ind:right_lim], val) + center_ind
            turn_flag[left_loc:right_loc] = 0

    return turn_flag


def calc_deproj(job):
    channel = job

    U.log(f"Channel {channel}. Number of chunks to run: {len(all_chunks)}")

    # Create the save file if it doesn't exist
    save_left = os.path.join(save_dir, f"{channel}_iters_left.txt")
    save_right = os.path.join(save_dir, f"{channel}_iters_right.txt")
    save_files = {"left": save_left, "right": save_right}
    do_turn = {"left": True, "right": True}

    for turn, save_file in save_files.items():
        # Rewrite if file does not exist or is empty. Skip if it is complete
        rewrite = False
        if os.path.exists(save_file):
            with open(save_file, "r") as f:
                try:
                    last_line = f.readlines()[-1]
                    if "Complete" in last_line:
                        U.log(f"Channel {channel}, {turn} is done!")
                        do_turn[turn] = False
                except:
                    rewrite = True
        else:
            rewrite = True
        # If it doesn't exist or is empty, rewrite from scratch
        if rewrite:
            if testing == False:
                with open(save_file, "w") as f:
                    if dot_prod_gain:
                        f.write(
                            f"# All for channel {channel}. delta in arcmin. x, y, in degrees. [g, dx, dy, bw, pp, cc] written raw from alpha value, [ADU, radians, radians, ?, ?, ?]. cal in microkelvin/ADU\n"
                        )
                        f.write(
                            "# iter, chunk_ind, delta, x, y, g, dx, dy, bw, pp, cc, cal\n"
                        )
                    else:
                        f.write(
                            f"# All for channel {channel}. delta in arcmin. x, y, in degrees. [g, dx, dy, bw, pp, cc] written raw from alpha value, [ADU, radians, radians, ?, ?, ?]\n"
                        )
                        f.write(
                            "# iter, chunk_ind, delta, x, y, g, dx, dy, bw, pp, cc\n"
                        )

    # Make a list of turns we need to calculate from the dict
    turns = [k for k, v in do_turn.items() if v]
    # End the job if there are no turns to do
    if len(turns) == 0:
        U.log(f"Channel {channel} is done! Skipping...")
        return job

    if dot_prod_gain:
        input_cal = None
    else:
        input_cal = cal
    # Get UnifileSim object that returns deprojection timelines
    S_temp = ud.init_S_temp(
        channel,
        flight,
        beam_prod,
        offsets=args.nom_offsets,
        cal=input_cal,
        y_map=y_map,
        point_product=point_product,
    )
    # Create a UnifileSim object for reproducing the map amplitude for subtraction
    S_amp = ud.init_S_map(
        channel,
        flight,
        beam_prod,
        offsets=args.nom_offsets,
        cal=input_cal,
        y_map=y_map,
        point_product=point_product,
    )
    for turn in turns:
        # Deproject each chunk, skipping if that iteration/chunk is already complete
        for chunk_ind, chunk in enumerate(all_chunks):
            # U.log(f'{chunk_ind}, {turn}, {chunk}')
            turn_flag = flag_turnarounds(chunk, turn, deg_thresh=deg_thresh)
            save_file = save_files[turn]
            for iteration in range(args.max_iters):
                # Read what we have on file
                # Completed iter and chunk inds, delta values, starting AZ EL, and resulting alphas
                completed, deltas, starting, alphas = [], [], [], []
                if testing == False:
                    with open(save_file, "r") as f:
                        for line in f:
                            if not line.startswith("#"):
                                temp = line.rstrip().split(",")
                                completed.append([int(i) for i in temp[:2]])
                                deltas.append(float(temp[2]))
                                starting.append([float(i) for i in temp[3:5]])
                                alphas.append([float(i) for i in temp[5:11]])
                completed, deltas, starting, alphas = (
                    np.array(completed).astype(int),
                    np.array(deltas),
                    np.array(starting),
                    np.array(alphas),
                )
                if not any(
                    np.array_equal(row, [iteration, chunk_ind]) for row in completed
                ):
                    if completed.size > 0:
                        # Get the completed locations relevant to this chunk
                        locs = np.argwhere(completed[:, 1] == chunk_ind).flatten()
                        # If there are completed iterations
                        if locs.size > 0:
                            # Check if this channel is done iterating
                            chunk_deltas = deltas[locs]
                            # If any deltas found are smaller than the tolerance, stop iterating
                            if (chunk_deltas < args.tol).any():
                                break
                            # Check if we have reached the max number of iterations
                            completed_iters = completed[locs][:, 0]
                            if np.max(completed_iters) >= args.max_iters:
                                break
                            # Check if the previous iteration has NANs in it
                            prev_loc = np.where(
                                (completed == [iteration - 1, chunk_ind]).all(axis=1)
                            )[0][0]
                            if np.isnan(deltas[prev_loc]):
                                break
                            # Check if the previous iteration's delta was too large
                            if deltas[prev_loc] > max_delta:
                                break

                    # For the first iteration, the setup is a bit different
                    if iteration == 0:
                        # Read current offset in nominal bolotable
                        nom_btable = S_data.get_bolo_table(args.nom_offsets)
                        starting_az, starting_el = (
                            nom_btable[args.fpu][channel]["az"],
                            nom_btable[args.fpu][channel]["el"],
                        )
                        # U.log(f"Starting first iter for {chunk_ind}, {starting_az:6f}, {starting_el:6f}")
                    else:
                        # Get the previous iteration's values for alpha
                        starting_az, starting_el = (
                            starting[prev_loc][0],
                            starting[prev_loc][1],
                        )
                        # U.log(f"previous iter for {iteration}, {chunk_ind}, {starting_az:6f}, {starting_el:6f}")
                        # Add deprojection's suggestion from last iteration
                        starting_az += np.rad2deg(alphas[prev_loc][1])
                        starting_el += np.rad2deg(alphas[prev_loc][2])
                        # U.log(f"Update: {iteration}, {chunk_ind}, {starting_az:6f}, {starting_el:6f}")
                        # Do it on the fly
                        S_amp.update_offsets(
                            az=starting_az, el=starting_el, channels=channel
                        )
                        S_temp.update_offsets(
                            az=starting_az, el=starting_el, channels=channel
                        )  # , table=None)
                        S_amp.update_sim_offsets(
                            sim_az=starting_az, sim_el=starting_el, channels=channel
                        )
                        S_temp.update_sim_offsets(
                            sim_az=starting_az, sim_el=starting_el, channels=channel
                        )

                    # U.log(f"Starting iteration {iteration} for chunk {chunk_ind}...")
                    start_t = time.time()

                    # I get "RuntimeError: b'qp_map2tod1: pixel out of bounds'" sometimes... so we use try, except
                    try:
                        # U.log('deprojecting...')
                        ret = ud.deproject(
                            channel,
                            S_data=S_data,
                            S_amp=S_amp,
                            S_temp=S_temp,
                            beam_prod=beam_prod,
                            cal=input_cal,
                            max_flag_frac=flag_percent_thresh / 100.0,
                            dot_prod_gain=dot_prod_gain,
                            y_map=y_map,
                            point_product=point_product,
                            fpu_prod=fpu_prod,
                            det_prod=det_prod,
                            sip_prod=sip_prod,
                            extra_flag=turn_flag,
                            **chunk,
                        )
                        if dot_prod_gain:
                            alpha, M_beta, res, f, dot_prod_cal = ret
                        else:
                            alpha, M_beta, res, f = ret
                        g, dx, dy, _, _, _ = ud.get_alpha_arcmin(args.fpu, alpha)
                        # Delta is the euclidian distance in arcmin
                        delta = np.sqrt(dx**2 + dy**2)
                        # U.log(f"Iter {iteration}, chunk {chunk_ind}, az {starting_az:6f}, el {starting_el:6f} deg, dx, {dx:6f}, dy {dy:6f}")

                        if testing == False:
                            with open(save_file, "a") as f:
                                # iter, chunk_ind, delta, x, y, g, dx, dy, bw, pp, cc
                                line = f"{iteration:d}, {chunk_ind:d}, {delta:6f}, {starting_az:6f}, {starting_el:6f}"
                                for val in alpha:
                                    line += f", {val:6f}"
                                if dot_prod_gain:
                                    line += f", {dot_prod_cal:.6f}"
                                f.write(line + "\n")
                        # U.log(
                        #     f"Det {channel} iteration {iteration} for chunk {chunk_ind} took {time.time()-start_t:.3f} seconds"
                        # )
                        # Report on memory usage
                        # mem_used = psutil.Process(os.getpid()).memory_info().rss / 1000**3
                        # U.log(f"Memory used in this process so far: {mem_used} GB")

                    except:
                        U.log(
                            f"Det {channel} iteration {iteration} for chunk {chunk_ind} failed to deproject due to pixel out of bounds error (probably)"
                        )
                        if testing == False:
                            with open(save_file, "a") as f:
                                # iter, chunk_ind, delta, x, y, g, dx, dy, bw, pp, cc
                                line = f"{iteration:d}, {chunk_ind:d}, {np.NAN:6f}, {starting_az:6f}, {starting_el:6f}"
                                for val in range(6):
                                    line += f", {np.NAN:6f}"
                                if dot_prod_gain:
                                    line += f", {np.NAN:.6f}"
                                f.write(line + "\n")

                        # mem_used = psutil.Process(os.getpid()).memory_info().rss / 1000**3
                        # U.log(f"Memory used in this process so far: {mem_used} GB")
                        break
        with open(save_file, "a") as f:
            f.write("Complete.")
    U.log(f"Completed {channel}")
    return job


################################################################################

if __name__ != "__main__":
    raise SystemExit

parser = argparse.ArgumentParser(description="Grid search from a guess bolotable")
grp = parser.add_mutually_exclusive_group(required=True)
parser.add_argument(
    "--fpu", type=int, help="Fpu to run deprojection iteration on, (1,6)"
)
parser.add_argument(
    "--channel", default="all", help="Channel to run deprojection on, like r06c01"
)
parser.add_argument(
    "--max-iters",
    type=int,
    default=20,
    help="Maximum iterations before stopping. Counts previous iterations on file",
)
parser.add_argument(
    "--tol",
    type=float,
    default=0.1,
    help="If the change between iterations is less than this (arcmin), stop iterating this detector.",
)
parser.add_argument(
    "--restart",
    action="store_true",
    default=False,
    help=f"Restart all iterations for all channels. Will remove all previous saved progress.",
)
parser.add_argument(
    "--nom-offsets",
    default="offsets02",
    help="Nominal offsets bolotable to use to start the search. Can be a path",
)
parser.add_argument(
    "--chunk-size", type=int, default=10, help="Chunk size to use, in minutes."
)
grp.add_argument(
    "--submit",
    action="store_true",
    default=False,
    help=f"Generate and submit a slurm script for grid searching.",
)
grp.add_argument(
    "--run",
    action="store_true",
    default=False,
    help=f"Run grid searching directly, no slurm submission.",
)

################################################################################


# By default, put the log folder wherever this script is
workdir = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), f"logs_dp_turns_{deg_thresh:d}deg"
)
# FIX mem, time.
# May need to increase file limit: ulimit -n 2048
jp = JobArgumentParser(
    "dp_turns", mem=16, time=24, omp_threads=1, workdir=workdir
)  # , nodes='birdeater')
jp.add_arguments(parser)
args = parser.parse_args()
jp.set_job_opts(args)

if args.fpu is None:
    raise ValueError("Must specify a focal plane: --fpu ?")

start_t_main = time.time()

# Initialize Unifile
U = sa.MPIUnifileMap(
    flight=flight,
    default_latest=True,
    point_product=point_product,
    tod_product="raw",
)
# Get UnifileMap object for data
S_data = sa.UnifileMap(
    default_latest=True, flight=flight, tod_product="raw", point_product=point_product
)

if not os.path.exists(workdir) and U.is_mpi_root():
    os.makedirs(workdir)

save_dir = f"/data_fast/sureng/s2_tod/deprojection/deproj/dp_iter_{args.chunk_size}min/x{args.fpu}_iter_turns_{deg_thresh:d}deg"

if not os.path.exists(save_dir) and U.is_mpi_root():
    os.makedirs(save_dir)

if args.restart and U.is_mpi_root():
    files = glob.glob(os.path.join(save_dir, f"x{args.fpu}*_iters_left.txt"))
    files += glob.glob(os.path.join(save_dir, f"x{args.fpu}*_iters_right.txt"))
    files += glob.glob(os.path.join(workdir, "*"))
    for file in files:
        os.remove(file)

################################################################################

if args.run:
    U.barrier()
    # Set the log path
    U.set_logfile(os.path.join(workdir, f"log_dp_turns_x{args.fpu}.log"))
    U.log(f"Starting deprojection iterate...", root=True)

    # Load events and good channels
    U.load_events(f"time_chunk_{args.chunk_size}min")
    # Get a list of channels for iridium flagging
    good_chans = {F: U.good_channels(fpu=F, cal_table=cal) for F in range(1, 7)}

    all_chunks = partition_chunks(args.chunk_size)

    if U.is_mpi_root():
        U.log("Partitioning jobs...")
        if args.channel == "all":
            jobs = partition_jobs(args.fpu)
        else:
            jobs = [f"x{args.fpu}{args.channel}"]

    # Executor must be created on all processes, even though the root
    # process does the job distribution
    with U.executor() as executor:
        if U.is_mpi_root():
            U.log(f"Processing {len(jobs)} jobs")
            # U.log(str(jobs))
            for job in executor.map(calc_deproj, jobs):
                # Below is needed to send any exceptions from calc func to the user
                mux_channel = job
                U.log(f"Successfully finished {mux_channel}")

    U.log("Completed all jobs in {} sec".format(time.time() - start_t_main), root=True)

# Generating and submitting the slurm job script
if args.submit:
    cmd = os.path.abspath(sys.argv[0]) + " --run" + f" --channel {args.channel}"
    cmd += f" --fpu {args.fpu}"
    cmd += f" --max-iters {args.max_iters}"
    cmd += f" --tol {args.tol}"
    if args.restart:
        cmd += f" --restart"
    cmd += f" --nom-offsets {args.nom_offsets}"
    cmd += f" --chunk-size {args.chunk_size}"

    jp.submit(cmd)
    print("submitted:", cmd)
