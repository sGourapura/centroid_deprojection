#!/usr/bin/env python
import spider_analysis as sa
import numpy as np
import os
import glob
import mapmaking_util as mu
from spider_analysis.base import BoloTable
from copy import deepcopy
from collections import OrderedDict

planck_freqs = {1: 143, 2: 100, 3: 217, 4: 217, 5: 217, 6: 100}
# fwhms = {1: 28.8430, 2: 41.3853, 3: 28.5967, 4: 41.6337, 5: 28.9694, 6: 41.2143}
fwhms = {1: 28.8430, 2: 41.3853, 3: 17, 4: 17, 5: 17, 6: 41.2143}
# Used for commander mapmaking
actual_freqs = {1: 150, 2: 90, 3: 280, 4: 280, 5: 280, 6: 90}


def init_S_temp(
    channel,
    flight,
    beam_prod,
    commander=None,
    offsets=None,
    smooth=None,
    cal=None,
    point_product=None,
    y_map="planck_143",
):
    S_temp = sa.UnifileSim(
        add_deproj_x=True,
        add_deproj_y=True,
        add_deproj_g=True,
        add_deproj_bw=True,
        add_deproj_p=True,
        add_deproj_c=True,
        default_latest=True,
        offsets=offsets,
        flight=flight,
        point_product=point_product,
        cal=cal,
    )
    fpu = S_temp.fpu_number(channel)
    if commander is not None:
        print("using commander")
        if smooth is not None:
            raise ValueError("Smooth not set up for commander data yet")
        S_temp.set_deproj_source(
            pfreq=actual_freqs[fpu],
            beam_product=beam_prod,
            beam_field="x{}".format(fpu),
            commander=commander,
        )
    else:
        source_args = {}
        if flight == 2 and fpu in [3, 4, 5]:
            if smooth is not None:
                raise ValueError("Smoothing not enabled in code for 280s")
            if y_map == "ivan_280":
                source_args.update(
                    dict(
                        source_map="/data_fast/sureng/planck_prods/planck285_K_17amin_G_deriv.fits",
                        units="K",
                        beam_product=False,
                    )
                )
            elif y_map == "suren_280":
                source_args.update(
                    dict(
                        source_map="/data_fast/sureng/planck_prods/planck275_x0p27_K_17amin_G_deriv.fits",
                        units="K",
                        beam_product=False,
                    )
                )
            elif y_map == "planck_217":
                source_args.update(
                    {
                        "beam_product": beam_prod,
                        "beam_field": "x{}".format(fpu),
                        "pfreq": 217,
                    }
                )
            elif y_map == "planck_143":
                source_args.update(
                    {
                        "beam_product": beam_prod,
                        "beam_field": "x{}".format(fpu),
                        "pfreq": 143,
                    }
                )
            elif y_map == "planck_100":
                source_args.update(
                    {
                        "beam_product": beam_prod,
                        "beam_field": "x{}".format(fpu),
                        "pfreq": 100,
                    }
                )
        else:
            if smooth is not None:
                m = sa.map.get_planck_map(
                    planck_freqs[fpu],
                    subset="full",
                    coord="G",
                    pol=False,
                    fwhm=smooth,
                    deriv="all",
                )
                source_args.update({"source_map": m, "coord": "G"})
            else:
                source_args.update(
                    {
                        "beam_product": beam_prod,
                        "beam_field": "x{}".format(fpu),
                        "pfreq": planck_freqs[fpu],
                    }
                )

        S_temp.set_deproj_source(**source_args)
        # print(S_temp.depo["source_cache"])
    return S_temp


def init_S_map(
    channel,
    flight,
    beam_prod,
    commander=None,
    offsets=None,
    noise_source=None,
    smooth=None,
    cal=None,
    point_product=None,
    y_map="planck_143",
):
    if noise_source is not None:
        add_psd_noise = True
    else:
        add_psd_noise = False

    S_map = sa.UnifileSim(
        default_latest=True,
        add_from_map=True,
        flight=flight,
        offsets=offsets,
        add_psd_noise=add_psd_noise,
        noise_source=noise_source,
        point_product=point_product,
        cal=cal,
    )
    fpu = S_map.fpu_number(channel)
    if commander is not None:
        if smooth is not None:
            raise ValueError("Smooth not set up for commander data yet")
        S_map.init_source(
            pfreq=actual_freqs[fpu],
            beam_product=beam_prod,
            beam_field="x{}".format(fpu),
            commander=commander,
        )
    else:
        source_args = {}
        if flight == 2 and fpu in [3, 4, 5]:
            if smooth is not None:
                raise ValueError("Smoothing not enabled in code for 280s")
            if y_map == "ivan_280":
                source_args.update(
                    dict(
                        source_map="/data_fast/sureng/planck_prods/planck285_K_17amin_G_deriv.fits",
                        units="K",
                        beam_product=False,
                    )
                )
            elif y_map == "suren_280":
                source_args.update(
                    dict(
                        source_map="/data_fast/sureng/planck_prods/planck275_x0p27_uK_17amin_G_full.fits",
                        units="uK",
                        beam_product=False,
                    )
                )
            elif y_map == "planck_217":
                source_args.update(
                    {
                        "beam_product": beam_prod,
                        "beam_field": "x{}".format(fpu),
                        "pfreq": 217,
                    }
                )
            elif y_map == "planck_143":
                source_args.update(
                    {
                        "beam_product": beam_prod,
                        "beam_field": "x{}".format(fpu),
                        "pfreq": 143,
                    }
                )
            elif y_map == "planck_100":
                source_args.update(
                    {
                        "beam_product": beam_prod,
                        "beam_field": "x{}".format(fpu),
                        "pfreq": 100,
                    }
                )
        else:
            if smooth is not None:
                m = sa.map.get_planck_map(
                    planck_freqs[fpu],
                    subset="full",
                    coord="G",
                    pol=False,
                    fwhm=smooth,
                    deriv="all",
                )
                source_args.update({"source_map": m, "coord": "G"})
            else:
                source_args.update(
                    {
                        "beam_product": beam_prod,
                        "beam_field": "x{}".format(fpu),
                        "pfreq": planck_freqs[fpu],
                    }
                )
        S_map.init_source(**source_args)
    return S_map


def deproject(
    channel,
    offset_sims=None,
    max_flag_frac=0.50,
    flight=2,
    S_temp=None,
    S_amp=None,
    S_data=None,
    commander=None,
    smooth_template=None,
    beam_prod="beam00",
    flag_products=["flag_fpu02", "flag_det01", "sip01", "flag_ntd01"],
    cal="cal_fwhm_00",  # update eventually
    dot_prod_gain=False,
    y_map="planck_143",
    point_product=None,
    extra_flag=None,
    **kwargs,
):
    ## WARNING! THIS TURNS OFF GAIN!
    gain_product = False
    poly_order = 5
    scan_cut_net = None  # 1.5
    scan_cut_adu = 5
    # Turn off calibrations if we are using dot product extimated calibrations
    if dot_prod_gain:
        cal = None

    # Get UnifileSim object that returns deprojection timelines
    if S_temp is None:
        S_temp = init_S_temp(
            channel,
            flight,
            beam_prod,
            commander=commander,
            offsets=offset_sims,
            smooth=smooth_template,
            point_product=point_product,
            y_map=y_map,
            cal=cal,
        )
    # Create a UnifileSim object for reproducing the offset "data"
    if S_data is None:
        S_data = sa.UnifileMap(
            flight=flight,
            point_product=point_product,
            default_latest=True,
            tod_product="raw",
        )

    # Create a UnifileSim object for reproducing the map amplitude for subtraction
    if S_amp is None:
        S_amp = init_S_map(
            channel,
            flight,
            beam_prod,
            commander=commander,
            offsets=offset_sims,
            smooth=smooth_template,
            point_product=point_product,
            y_map=y_map,
            cal=cal,
        )

    # Get templates and data
    templates = S_temp.get_deproj_tod(channel, return_templates=True, **kwargs)

    d, f = S_data.get_filtered_tod(
        channel,
        poly_product=False,
        filter_turnarounds=poly_order,
        scan_cut_net=scan_cut_net,
        gain_product=gain_product,
        scan_cut_adu=scan_cut_adu,
        flag_products=flag_products,
        **kwargs,
    )
    ds, fs = S_amp.get_filtered_tod(
        channel,
        poly_product=False,
        filter_turnarounds=poly_order,
        scan_cut_net=scan_cut_net,
        gain_product=gain_product,
        scan_cut_adu=scan_cut_adu,
        flag_products=flag_products,
        **kwargs,
    )
    d, ds, f = np.ravel(d), np.ravel(ds), np.ravel(f)
    # If there is any extra flagging, apply it here
    if extra_flag is not None:
        f |= extra_flag
    # Normalize gain, resulting gain data is not true relative gain
    if dot_prod_gain:
        # Disregard the cal table, normalize ds on our own
        # a is in ADU, b is microkelvin. gives answer as microkelvin/ADU
        def calc_norm(a, b, f):
            if np.isnan(a).all() or np.isnan(b).all():
                return np.NAN
            else:
                a0, b0 = deepcopy(a), deepcopy(b)
                a0[f], b0[f] = np.NAN, np.NAN
                a0 -= np.nanmean(a0)
                b0 -= np.nanmean(b0)
                return np.sqrt(np.nansum(b0 * b0) / np.nansum(b0 * a0))

        dot_prod_cal = calc_norm(d, ds, f)
        ds /= dot_prod_cal
        # templates /= dot_prod_cal

    # Subtract data by simulated reobservation
    d = d - ds

    # If too much data is flagged or there is < 1 minute of data, don't use this chunk
    if float(np.nansum(f)) / len(f) > max_flag_frac:
        return np.nan * np.zeros(6), np.nan * np.zeros((6, 6)), np.nan, f
    elif len(f) < 60 * 120:
        return np.nan * np.zeros(6), np.nan * np.zeros((6, 6)), np.nan, f

    # Poly filter the templates to match how we treat the data
    az = S_data.getdata("AZ", product=point_product, **kwargs)
    n_templates, n_els = np.shape(templates)
    # n_templates, n_els: 6 76880
    for i in np.arange(n_templates):
        templates[i] = S_data.poly_filter_turnarounds(
            d=templates[i], flag=f, az=az, order=poly_order, **kwargs
        )

    # Flag templates and data
    tt = templates[:, ~f]
    dd = d[~f]
    # return tt, dd, f # FIX

    # Solve for fit parameters
    try:
        alpha = np.linalg.solve(np.dot(tt, tt.T), np.dot(tt, np.matrix(dd).T))
    except np.linalg.linalg.LinAlgError:
        return np.nan * np.zeros(6), np.nan * np.zeros((6, 6)), np.nan, f

    # Calculate objective function
    obj = np.asarray(np.abs(dd - np.dot(tt.T, np.ravel(alpha)))) ** 2
    n, m = np.shape(tt)
    M_beta = np.sum(obj) / (m - n) * np.linalg.inv(np.dot(tt, tt.T))
    res = np.std(dd - np.dot(tt.T, np.ravel(alpha)))  # Residual

    if dot_prod_gain:
        return np.ravel(alpha), M_beta, res, f, dot_prod_cal
    else:
        return np.ravel(alpha), M_beta, res, f


def get_alpha_arcmin(fpu, alpha, print_vals=False):
    g, dx, dy, bw, pp, cc = alpha
    dx = np.rad2deg(dx) * 60.0  # Convert to degrees then arcmins
    dy = np.rad2deg(dy) * 60.0

    sigma2fwhm = 2 * np.sqrt(2 * np.log(2))
    bw = (
        bw / (np.pi / 180.0) ** 2 / (fwhms[fpu] / 60.0 / sigma2fwhm) * 60.0 * sigma2fwhm
    )  # arcmin
    pp = pp / (np.pi / 180.0) ** 2 / (fwhms[fpu] / 60.0 / sigma2fwhm) ** 2
    cc = cc / (np.pi / 180) ** 2 / (fwhms[fpu] / 60.0 / sigma2fwhm) ** 2

    if print_vals:
        print(f"gain: {g:.3f}")
        print(f"dx: {dx:.3f} arcmin, dy: {dy:.3f} arcmin")
        print(f"beamwidth: {bw:.3f} arcmin")
        print(f"plus pol: {pp:.3f}")
        print(f"cross pol: {cc:.3f}")
    return g, dx, dy, bw, pp, cc


def get_sigx_sigy_arcmin(M_beta):
    diag = M_beta.diagonal()
    sigx = np.rad2deg(diag[1]) * 60.0
    sigy = np.rad2deg(diag[2]) * 60.0
    return sigx, sigy


def global_phys_to_mux(flight, U, fpu, grow, gcol):
    if flight == 1:
        if fpu in [1, 3, 5]:
            tile_width = 8
        elif fpu in [2, 4, 6]:
            tile_width = 6
        else:
            raise ValueError("Unhandled case")
    if flight == 2:
        if fpu in (3, 4, 5):
            return U.mux_name((fpu, 1, grow, gcol, None), single=False)
        elif fpu == 1:
            tile_width = 8
        elif fpu in [2, 6]:
            tile_width = 6
        else:
            raise ValueError("Unhandled case")

    if grow > 2 * tile_width or gcol > 2 * tile_width:
        return None
    if grow <= tile_width:
        if gcol <= tile_width:
            tile = 3
            row = grow
            col = gcol
        else:
            tile = 1
            row = grow
            col = gcol - tile_width
    else:
        if gcol <= tile_width:
            tile = 2
            row = 2 * tile_width + 1 - grow
            col = tile_width + 1 - gcol
        else:
            tile = 4
            row = 2 * tile_width + 1 - grow
            col = 2 * tile_width + 1 - gcol
    return U.mux_name((fpu, tile, row, col, None), single=False)


def global_mux_to_phys(flight, U, fpu, mrow, mcol):
    _, tile, prow, pcol, pol = U.phys_channel(
        f"x{fpu}r{str(mrow).zfill(2)}c{str(mcol).zfill(2)}"
    )
    # Need to convert these row, cols to the ones that are fpu wide

    if flight == 1:
        if fpu in [1, 3, 5]:
            tile_width = 8
        elif fpu in [2, 4, 6]:
            tile_width = 6
        else:
            raise ValueError("Unhandled case")
    if flight == 2:
        if fpu in (3, 4, 5):
            return f"R{str(prow).zfill(2)}C{str(pcol).zfill(2)}", pol
            # return U.mux_name((fpu, 1, mrow, mcol, None), single=False)
        elif fpu == 1:
            tile_width = 8
        elif fpu in [2, 6]:
            tile_width = 6
        else:
            raise ValueError("Unhandled case")

    if tile == 3:
        row = prow
        col = pcol
    if tile == 1:
        row = prow
        col = pcol + tile_width
    if tile == 2:
        row = 2 * tile_width + 1 - prow
        col = tile_width + 1 - pcol
    if tile == 4:
        row = 2 * tile_width + 1 - prow
        col = 2 * tile_width + 1 - pcol

    return f"R{str(row).zfill(2)}C{str(col).zfill(2)}", pol


def all_good_pairs(flight, fpu):
    U = sa.Unifile(flight=flight, tod_product="raw")
    gc = U.good_channels()
    result = OrderedDict()
    for row in range(1, 17):
        for col in range(1, 17):
            name = f"r{row:02d}c{col:02d}"
            chans = global_phys_to_mux(flight, U, fpu, row, col)
            if chans is not None and len(gc.intersection(chans)) == 2:
                result[name] = chans
    return result


def load_and_thresh_data(
    fpu,
    deproj_dir,
    chunk_size=10,
    delta_thresh=1,
    milestones_thresh=50,
    copoint_dist_thresh=30,
    ret_all=False,
    turn_data=None,
    deg_thresh=10,
):
    def partition_chunks(chunk_size):
        myU = sa.Unifile(default_latest=True, flight=2)
        # Use time chunks that don't have hwp changes in them
        min_events = myU.event_partition(
            f"time_chunk_{chunk_size:d}min", event="full_flight_science"
        )
        hwps = myU.event_partition("hwp_step", event="full_flight_science")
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

        return min_events

    dp_dir = os.path.join(deproj_dir, f"dp_iter_{chunk_size}min/")
    if turn_data is not None:
        dp_dir += f"x{fpu}_iter_turns_{deg_thresh}deg/"
        save_files = glob.glob(os.path.join(dp_dir, f"*_iters_{turn_data}.txt"))
    else:
        dp_dir += f"x{fpu}_iter/"
        save_files = glob.glob(os.path.join(dp_dir, "*_iters.txt"))

    # Get all the save paths
    print(f"Found {len(save_files)} saved detector files for this fpu")
    channels = [os.path.basename(file)[:8] for file in save_files]
    print(channels, "\n")
    save_paths = dict(zip(channels, save_files))

    chunks = partition_chunks(chunk_size)

    # Generate a chunk_starts and a time_days array for later
    chunk_starts, time_days = np.zeros(len(chunks)), np.zeros(len(chunks))
    U = sa.Unifile(flight=2, default_latest=True, tod_product="raw")
    fs_hz = 20.0 / U.time_scale
    sync_start, mce_data_len = U.get_sync_count(return_start=True, fpu=fpu)
    for i, chunk in enumerate(chunks):
        chunk_starts[i] = chunk["start"]
        time_days[i] = (chunk["start"] - sync_start) / fs_hz / 3600 / 24

    # Read iter, chunk_ind, delta, (x, y), (g, dx, dy, bw, pp, cc)
    iters = {}  # Final iteration for each chunk index, for each channel
    chunk_inds = (
        {}
    )  # Ordered list of chunk indexes with successful deproj, for each channel
    deltas = {}  # Final delta correction for each chunk index, for each channel
    coords = {}  # Final coordinates (AZ, EL) for each chunk index, for each channel
    alphas = {}  # Final alphas for each chunk index, for each channel

    for channel in channels:
        # Read each channel's file and save the data in lists
        iters_c, chunk_inds_c, deltas_c, coords_c, alphas_c = [], [], [], [], []
        with open(save_paths[channel], "r") as f:
            for line in f:
                # if line.startswith("# chunks:"):
                #     chunks = eval(line[len("# chunks:") :])
                if not line.startswith("#"):
                    temp = line.rstrip().split(",")
                    if len(temp) >= 11:
                        # Don't store the NAN (failed) chunks
                        if not np.isnan(float(temp[2])):
                            iters_c.append(int(temp[0]))
                            chunk_inds_c.append(int(temp[1]))
                            deltas_c.append(float(temp[2]))
                            coords_c.append([float(i) for i in temp[3:5]])

                            alpha_i = [float(i) for i in temp[5:11]]
                            alpha_conv = get_alpha_arcmin(fpu, alpha_i)
                            alphas_c.append(alpha_conv)  # Now in arcmin

        # Save chunks only if it converges to thresh. Iterate over every chunk index
        # and record only if it's last delta value is below thresh
        if len(chunk_inds_c) != 0:
            iters_c, chunk_inds_c, coords_c, alphas_c = (
                np.array(iters_c),
                np.array(chunk_inds_c),
                np.array(coords_c),
                np.array(alphas_c),
            )
            (
                chunk_inds[channel],
                iters[channel],
                deltas[channel],
                coords[channel],
                alphas[channel],
            ) = ([], [], [], [], [])

            for i in range(np.max(chunk_inds_c)):
                # If we have any deprojections for that chunk, proceed
                if i in chunk_inds_c:
                    # Find the locations of those deprojection results (all relevant iters)
                    locs = np.argwhere(i == chunk_inds_c).flatten()
                    # Get the latest one of those
                    latest_iter_loc = locs[np.max(iters_c[locs])]
                    # If it "converged", record the useful things
                    if deltas_c[latest_iter_loc] < delta_thresh:
                        chunk_inds[channel].append(chunk_inds_c[latest_iter_loc])
                        iters[channel].append(np.max(iters_c[locs]))
                        deltas[channel].append(deltas_c[latest_iter_loc])
                        # Include the update from the last alpha set to coords
                        coord = (
                            coords_c[latest_iter_loc]
                            + alphas_c[latest_iter_loc][1:3] / 60.0
                        )
                        coords[channel].append(coord)
                        alphas[channel].append(alphas_c[latest_iter_loc])

    # Resort each channel's data to go earliest to latest
    for channel in list(chunk_inds.keys()):
        # Get an array of chunk start times for this channel (in ctime)
        chunk_starts_c = chunk_starts[chunk_inds[channel]]
        resorted = np.argsort(chunk_starts_c)
        chunk_inds[channel] = np.array(chunk_inds[channel])[resorted]
        iters[channel] = np.array(iters[channel])[resorted]
        deltas[channel] = np.array(deltas[channel])[resorted]
        coords[channel] = np.array(coords[channel])[resorted]
        alphas[channel] = np.array(alphas[channel])[resorted]

    channels = list(chunk_inds.keys())

    # Combine and keep only copointed channels, applying cuts along the way
    # Create a dict of phys: [channel_a, channel_b]
    phys_channels, pols = {}, {}
    for channel in channels:
        channel_inds = U.mux_channel(channel)
        phys, pol = mu.global_mux_to_phys(2, U, *channel_inds)
        phys_channels[phys] = phys_channels.get(phys, []) + [channel]

    # Remove channel pairs where the total number of combined milestones is below milestones_thresh
    for phys in list(phys_channels.keys()):
        channel_pair = phys_channels[phys]
        if len(channel_pair) == 2:
            shared_chunk_inds = np.intersect1d(
                chunk_inds[channel_pair[0]], chunk_inds[channel_pair[1]]
            )
            if len(shared_chunk_inds) < milestones_thresh:
                print(f"Deleting {phys}, {channel_pair}, too few milestones")
                del phys_channels[phys]
                for channel in channel_pair:
                    del chunk_inds[channel]
                    del iters[channel]
                    del deltas[channel]
                    del coords[channel]
                    del alphas[channel]
                    channels.remove(channel)
        else:
            print(f"Deleting {phys}, {str(channel_pair)}. No detector pair recorded.")
            # Remove channels we have chosen to delete
            del phys_channels[phys]
            for channel in channel_pair[:]:
                del chunk_inds[channel]
                del iters[channel]
                del deltas[channel]
                del coords[channel]
                del alphas[channel]
                channels.remove(channel)

    # For plotting, get the pair deltas
    pair_deltas = []

    for phys in list(phys_channels.keys()):
        channel_pair = phys_channels[phys]
        shared_chunk_inds = np.intersect1d(
            chunk_inds[channel_pair[0]], chunk_inds[channel_pair[1]]
        )

        first_inds = np.array(
            [
                np.where(chunk_inds[channel_pair[0]] == shared)[0][0]
                for shared in shared_chunk_inds
            ]
        )
        second_inds = np.array(
            [
                np.where(chunk_inds[channel_pair[1]] == shared)[0][0]
                for shared in shared_chunk_inds
            ]
        )
        delta_xy_coords = (
            np.abs(
                coords[channel_pair[0]][first_inds]
                - coords[channel_pair[1]][second_inds]
            )
            * 60.0
        )  # in arcmin
        # Add the directions to get a single delta
        delta_coords = np.sqrt(delta_xy_coords[:, 0] ** 2 + delta_xy_coords[:, 1] ** 2)
        for delta_coord in delta_coords:
            pair_deltas.append(delta_coord)
        # Identify good chunks
        good_delta_inds = np.argwhere(delta_coords < copoint_dist_thresh).flatten()
        good_first, good_second = (
            first_inds[good_delta_inds],
            second_inds[good_delta_inds],
        )
        # Save only identified good chunks
        for channel, good_inds in zip(channel_pair, [good_first, good_second]):
            chunk_inds[channel] = chunk_inds[channel][good_inds]
            iters[channel] = iters[channel][good_inds]
            deltas[channel] = deltas[channel][good_inds]
            coords[channel] = coords[channel][good_inds, :]
            alphas[channel] = alphas[channel][good_inds]

    if ret_all:
        return dict(
            channels=channels,
            phys_channels=phys_channels,
            chunk_inds=chunk_inds,
            iters=iters,
            deltas=deltas,
            coords=coords,
            alphas=alphas,
            chunk_starts=chunk_starts,
            pair_deltas=pair_deltas,
            time_days=time_days,
            chunks=chunks,
        )
    else:
        return (
            channels,
            phys_channels,
            chunk_inds,
            iters,
            deltas,
            coords,
            alphas,
            chunk_starts,
        )


def load_and_thresh_data_indiv(
    fpu,
    deproj_dir,
    chunk_size=10,
    delta_thresh=1,
    milestones_thresh=50,
    ret_all=False,
    turn_data=None,
    deg_thresh=10,
):
    def partition_chunks(chunk_size):
        myU = sa.Unifile(default_latest=True, flight=2)
        # Use time chunks that don't have hwp changes in them
        min_events = myU.event_partition(
            f"time_chunk_{chunk_size:d}min", event="full_flight_science"
        )
        hwps = myU.event_partition("hwp_step", event="full_flight_science")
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

        return min_events

    dp_dir = os.path.join(deproj_dir, f"dp_iter_{chunk_size}min/")
    if turn_data is not None:
        dp_dir += f"x{fpu}_iter_turns_{deg_thresh}deg/"
        save_files = glob.glob(os.path.join(dp_dir, f"*_iters_{turn_data}.txt"))
    else:
        dp_dir += f"x{fpu}_iter/"
        save_files = glob.glob(os.path.join(dp_dir, "*_iters.txt"))

    # Get all the save paths
    print(f"Found {len(save_files)} saved detector files for this fpu")
    channels = [os.path.basename(file)[:8] for file in save_files]
    print(channels, "\n")
    save_paths = dict(zip(channels, save_files))

    chunks = partition_chunks(chunk_size)

    # Generate a chunk_starts and a time_days array for later
    chunk_starts, time_days = np.zeros(len(chunks)), np.zeros(len(chunks))
    U = sa.Unifile(flight=2, default_latest=True, tod_product="raw")
    fs_hz = 20.0 / U.time_scale
    sync_start, mce_data_len = U.get_sync_count(return_start=True, fpu=fpu)
    for i, chunk in enumerate(chunks):
        chunk_starts[i] = chunk["start"]
        time_days[i] = (chunk["start"] - sync_start) / fs_hz / 3600 / 24

    # Read iter, chunk_ind, delta, (x, y), (g, dx, dy, bw, pp, cc)
    iters = {}  # Final iteration for each chunk index, for each channel
    chunk_inds = (
        {}
    )  # Ordered list of chunk indexes with successful deproj, for each channel
    deltas = {}  # Final delta correction for each chunk index, for each channel
    coords = {}  # Final coordinates (AZ, EL) for each chunk index, for each channel
    alphas = {}  # Final alphas for each chunk index, for each channel

    for channel in channels:
        # Read each channel's file and save the data in lists
        iters_c, chunk_inds_c, deltas_c, coords_c, alphas_c = [], [], [], [], []
        with open(save_paths[channel], "r") as f:
            for line in f:
                # if line.startswith("# chunks:"):
                #     chunks = eval(line[len("# chunks:") :])
                if not line.startswith("#"):
                    temp = line.rstrip().split(",")
                    if len(temp) >= 11:
                        # Don't store the NAN (failed) chunks
                        if not np.isnan(float(temp[2])):
                            iters_c.append(int(temp[0]))
                            chunk_inds_c.append(int(temp[1]))
                            deltas_c.append(float(temp[2]))
                            coords_c.append([float(i) for i in temp[3:5]])

                            alpha_i = [float(i) for i in temp[5:11]]
                            alpha_conv = get_alpha_arcmin(fpu, alpha_i)
                            alphas_c.append(alpha_conv)  # Now in arcmin

        # Save chunks only if it converges to thresh. Iterate over every chunk index
        # and record only if it's last delta value is below thresh
        if len(chunk_inds_c) != 0:
            iters_c, chunk_inds_c, coords_c, alphas_c = (
                np.array(iters_c),
                np.array(chunk_inds_c),
                np.array(coords_c),
                np.array(alphas_c),
            )
            (
                chunk_inds[channel],
                iters[channel],
                deltas[channel],
                coords[channel],
                alphas[channel],
            ) = ([], [], [], [], [])

            for i in range(np.max(chunk_inds_c)):
                # If we have any deprojections for that chunk, proceed
                if i in chunk_inds_c:
                    # Find the locations of those deprojection results (all relevant iters)
                    locs = np.argwhere(i == chunk_inds_c).flatten()
                    # Get the latest one of those
                    latest_iter_loc = locs[np.max(iters_c[locs])]
                    # If it "converged", record the useful things
                    if deltas_c[latest_iter_loc] < delta_thresh:
                        chunk_inds[channel].append(chunk_inds_c[latest_iter_loc])
                        iters[channel].append(np.max(iters_c[locs]))
                        deltas[channel].append(deltas_c[latest_iter_loc])
                        # Include the update from the last alpha set to coords
                        coord = (
                            coords_c[latest_iter_loc]
                            + alphas_c[latest_iter_loc][1:3] / 60.0
                        )
                        coords[channel].append(coord)
                        alphas[channel].append(alphas_c[latest_iter_loc])

    # Resort each channel's data to go earliest to latest
    for channel in list(chunk_inds.keys()):
        # Get an array of chunk start times for this channel (in ctime)
        chunk_starts_c = chunk_starts[chunk_inds[channel]]
        resorted = np.argsort(chunk_starts_c)
        chunk_inds[channel] = np.array(chunk_inds[channel])[resorted]
        iters[channel] = np.array(iters[channel])[resorted]
        deltas[channel] = np.array(deltas[channel])[resorted]
        coords[channel] = np.array(coords[channel])[resorted]
        alphas[channel] = np.array(alphas[channel])[resorted]

    channels = list(chunk_inds.keys())

    for channel in channels[:]:
        if len(chunk_inds[channel]) < milestones_thresh:
            print(f"Deleting {channel}, too few milestones")
            del chunk_inds[channel]
            del iters[channel]
            del deltas[channel]
            del coords[channel]
            del alphas[channel]
            channels.remove(channel)

    # Create a dict of phys: [channel_a, channel_b]
    phys_channels = {}
    for channel in channels:
        channel_inds = U.mux_channel(channel)
        phys, _ = mu.global_mux_to_phys(2, U, *channel_inds)
        phys_channels[phys] = phys_channels.get(phys, []) + [channel]

    if ret_all:
        return dict(
            channels=channels,
            phys_channels=phys_channels,
            chunk_inds=chunk_inds,
            iters=iters,
            deltas=deltas,
            coords=coords,
            alphas=alphas,
            chunk_starts=chunk_starts,
            time_days=time_days,
            chunks=chunks,
        )
    else:
        return (
            channels,
            phys_channels,
            chunk_inds,
            iters,
            deltas,
            coords,
            alphas,
            chunk_starts,
        )


# Just flatten an array
def flatten(xss):
    return [x for xs in xss for x in xs]


def get_tags(run_pairs=True, chunk_size=10):
    # THIS NEEDS TO BE UPDATED when you want to use a new skygrid fit
    # Process is manual to allow multiple to exist but to load the desired one
    # from get_tags
    if chunk_size == 10:
        fit_tag_dict = {1: "392", 2: "206", 3: "292", 4: "327", 5: "401", 6: "209"}
        # fit_tag_dict = {1: "389", 2: "206", 6: "210"}
    elif chunk_size == 5:
        fit_tag_dict = {1: "393", 2: "206", 6: "210"}

    if run_pairs:
        for key, val in fit_tag_dict.items():
            fit_tag_dict[key] += "_pairs"
    else:
        for key, val in fit_tag_dict.items():
            fit_tag_dict[key] += "_dets"
    return fit_tag_dict


def get_tags_all_fpus(fpus, run_pairs=True, chunk_size=10, turn=None, deg_thresh=10):
    fpu_names = {1: "X1", 2: "X2", 3: "Y3", 4: "Y4", 5: "Y5", 6: "X6"}
    fit_tag_dict = get_tags(run_pairs=run_pairs, chunk_size=chunk_size)

    total_tag = ""
    for fpu in fpus:
        total_tag += f"{fpu_names[fpu]}_{fit_tag_dict[fpu]}_"
    total_tag += f"{chunk_size}min"

    if run_pairs:
        total_tag += f"_pairs"
    else:
        total_tag += f"_indiv"

    if turn is not None:
        total_tag += f"_{turn}_{deg_thresh}"

    return total_tag


def read_boresight_file(dp_fit_dir, chunk_size=10, run_pairs=False):
    fit_tag_dict = get_tags(run_pairs=run_pairs, chunk_size=chunk_size)
    # Read the whole flight deprojection fitted boresight
    if run_pairs:
        bsight_file = os.path.join(
            dp_fit_dir, f"fits_s2_bsight_paired_{chunk_size}min.txt"
        )
    else:
        bsight_file = os.path.join(
            dp_fit_dir, f"fits_s2_bsight_indiv_{chunk_size}min.txt"
        )
    return np.genfromtxt(bsight_file, delimiter=",")


# Read a full flight fit file, written by fit_iter_skygrid.py
def read_fit_file(
    fpu, dp_fit_dir, chunk_size=10, flattened=False, return_dets=False, run_pairs=False
):
    fit_tag_dict = get_tags(run_pairs=run_pairs, chunk_size=chunk_size)
    # Read the fpu whole flight deprojection fits
    file_path = os.path.join(
        dp_fit_dir, f"fits_s2_x{fpu}_{fit_tag_dict[fpu]}_{chunk_size}min.txt"
    )

    # Grab the saved data
    # rms, detsep, tile_1x, tile_1y, tile_2x, tile_2y, tile_3x, tile_3y, tile_4x, tile_4y, tile_rot_1, tile_rot_2, tile_rot_3, tile_rot_4, fitted_dets_phys
    saved_fits = []
    with open(file_path, "r") as f:
        for line in f:
            if not line.startswith("#"):
                saved_fits.append(line)

    # Remove all the unneeded chars
    clean_saved_fits = []
    bad_chars = [" ", "[", "]", "'", "\n"]
    for l in range(5):
        for b in bad_chars:
            saved_fits[l] = saved_fits[l].replace(b, "")
            saved_fits[l] = saved_fits[l].removesuffix(",")
        clean_saved_fits.append(saved_fits[l].split(","))

    # The fit parameters are on line 0. Other lines have info about the exact positions of the detectors
    whole_flight_fit = clean_saved_fits[0]
    mux_all, phys_all, az_all, el_all = (
        clean_saved_fits[1],
        clean_saved_fits[2],
        clean_saved_fits[3],
        clean_saved_fits[4],
    )
    mux_all, phys_all, az_all, el_all = (
        np.array(mux_all),
        np.array(phys_all),
        np.array([float(val) for val in az_all]),
        np.array([float(val) for val in el_all]),
    )

    Y_det = {1: False, 2: False, 3: True, 4: True, 5: True, 6: False}
    if Y_det[fpu]:
        whole_flight_fit = np.array([float(val) for val in whole_flight_fit[1:5]])
    else:
        whole_flight_fit = np.array([float(val) for val in whole_flight_fit[1:14]])

    # print(f"Found whole flight fit params: {str(whole_flight_fit)}\n")
    if flattened:
        if return_dets:
            return whole_flight_fit, mux_all, phys_all, az_all, el_all
        else:
            return whole_flight_fit
    else:
        detsep = whole_flight_fit[0]
        if Y_det[fpu]:
            # detsep, tile_x, tile_y, tile_rot, fitted_dets_phys
            tile_coords = whole_flight_fit[1:3]
            tile_rots = whole_flight_fit[3]
        else:
            # detsep, tile_1x, tile_1y, tile_2x, tile_2y, tile_3x, tile_3y, tile_4x, tile_4y, tile_rot_1, tile_rot_2, tile_rot_3, tile_rot_4
            tile_coords = whole_flight_fit[1:9].reshape(4, 2)
            tile_rots = whole_flight_fit[9:13]

        if return_dets:
            return detsep, tile_coords, tile_rots, mux_all, phys_all, az_all, el_all
        else:
            return detsep, tile_coords, tile_rots


# Read the file generated by fit_iter_milestones.py
def read_milestone_timestream(ms_file, delimiter=","):
    saved_lines = []
    if delimiter == ",":
        bad_chars = [" ", "[", "]", "'", ",\n"]
    elif delimiter == " ":
        bad_chars = ["[", "]", "'", ",\n"]

    with open(ms_file, "r") as f:
        for line in f:
            if not line.startswith("#"):
                for b in bad_chars:
                    line = line.replace(b, "")
                saved_lines.append(line.split(delimiter))
    return np.asarray(saved_lines).astype(float).T
