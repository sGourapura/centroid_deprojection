#!/usr/bin/env python
import spider_analysis as sa
import numpy as np
import os

# import glob
# import matplotlib as mpl
# import matplotlib.pyplot as plt
from scipy.optimize import minimize
from spider_analysis.base import BoloTable
import sys
import time

sys.path.append("../../")
import util_deproj as ud
import mapmaking_util as mu
import plot_util as pu

################################################################################
# Parameters specifying the fitted parameter file locations and default bolotable
################################################################################

run_tag = "point06_delay"
deproj_dir = f"/data_fast/sureng/s2_tod/deprojection/deproj/{run_tag}"
dp_fit_dir = os.path.join(deproj_dir, "skygrid_fits")
default_bolotable = "offsets02"
chunk_size = 10
run_pairs = False

save_btable = os.path.join(dp_fit_dir, "offsets04_v2.txt")
creator = "SRG"
summary = "SPIDER-2 det offsets, based on deprojection on point06_delay for point08. Units are degrees. Bad detectors filled with best fit grid per tile."

# FPUS with deprojection focal plane fit
fitted_fpus = [1, 2, 3, 4, 5, 6]

################################################################################
# Read the results of fit_skygrid.py and the default bolotable
# Fill found location first, if not possible then fitted position
# For Y's use default bolotable
################################################################################
start_time = time.time()
Y_det = {1: False, 2: False, 3: True, 4: True, 5: True, 6: False}
U = sa.Unifile(flight=2)

defaultB = BoloTable(flight=2)
defaultB.read(default_bolotable)

B = BoloTable(flight=2)
B.add_column("az", np.ones((6 * 33 * 16)) * np.NAN)
B.add_column("el", np.ones((6 * 33 * 16)) * np.NAN)

for fpu in range(1, 7):
    print(f"For FPU {fpu}...")
    num_copied, num_fit_filled, num_default_filled, num_nophys = 0, 0, 0, 0
    if fpu in fitted_fpus:
        (
            detsep,
            tile_coords,
            tile_rots,
            mux_all,
            phys_all,
            az_all,
            el_all,
        ) = ud.read_fit_file(
            fpu,
            dp_fit_dir,
            chunk_size=chunk_size,
            flattened=False,
            run_pairs=run_pairs,
            return_dets=True,
        )
        fit_opts = dict(
            detsep=detsep,
            tile_coords=tile_coords,
            tile_rots=tile_rots,
        )
        fit_phys, _, fit_az, fit_el, fit_pol = mu.GetSkyGrid(2, fpu, **fit_opts)
        # print(fit_phys)
        for r in range(1, 33):
            for c in range(0, 16):
                mux = f"x{fpu}r{str(r).zfill(2)}c{str(c).zfill(2)}"
                # Copy the exact detector positions if available
                if mux in mux_all:
                    ind = np.where(mux_all == mux)[0][0]
                    B[fpu, r, c]["az"] = az_all[ind]
                    B[fpu, r, c]["el"] = el_all[ind]
                    num_copied += 1
                # Copy the best fit positions otherwise
                else:
                    phys, pol = mu.global_mux_to_phys(2, U, fpu, r, c)
                    if phys is not None:
                        ind = list(fit_phys).index(phys)
                        B[fpu, r, c]["az"] = fit_az[ind]
                        B[fpu, r, c]["el"] = fit_el[ind]
                        num_fit_filled += 1
                    else:
                        # This happens for unconnected readouts I think... or 90 GHz
                        B[fpu, r, c]["az"] = np.nan
                        B[fpu, r, c]["el"] = np.nan
                        num_nophys += 1

        print(
            f"Copied {num_copied} exact positions, applied {num_fit_filled} fitted positions, put nan for {num_nophys} channels"
        )
    # If this focal plane doesn't exist as one of the deproj fitted fpus, copy from reference bolotable
    else:
        for r in range(1, 33):
            for c in range(0, 16):
                B[fpu, r, c]["az"] = defaultB[fpu, r, c]["az"]
                B[fpu, r, c]["el"] = defaultB[fpu, r, c]["el"]
        num_default_filled = len(defaultB[fpu, :, :]["az"])
        print(f"Filled {num_default_filled} positions")
    print("")


# Write the bolotable
B.write(save_btable, creator=creator, summary=summary)
print(f"Script took {(time.time() - start_time)/60:.2f} minutes to execute")

"""
# Generate detector positions for all detectors
# az, el = np.ones((6, 33, 16)) * np.NAN, np.ones((6, 33, 16)) * np.NAN

B = BoloTable(flight=2)
B.add_column("az", np.ones((6 * 33 * 16)) * np.NAN)
B.add_column("el", np.ones((6 * 33 * 16)) * np.NAN)

for fpu in range(1,7):
    f_p = fit_params[fpu-1]
    if Y_det[fpu]:
        fit_opts = dict(
            detsep=f_p[0],
            tile_coords=f_p[1:3],
            tile_rots=f_p[3],
        )
    else:
        fit_opts = dict(
            detsep=f_p[0],
            tile_coords=[f_p[1:3], f_p[3:5], f_p[5:7], f_p[7:9]],
            tile_rots=f_p[9:13],
        )
    fit_phys, _, fit_az, fit_el, fit_pol = mu.GetSkyGrid(2, fpu, **fit_opts)
    # print(sorted(fit_phys)[:100], sorted(known_offsets_phys[fpu-1])[:100])

    # Need the az and els rolled as r, c, coords
    num_written, num_copied, num_nan = 0, 0, 0
    for r in range(33):
        for c in range(16):
            mux = f'x{fpu}r{str(r).zfill(2)}c{str(c).zfill(2)}'
            phys, pol = mu.global_mux_to_phys(2, U, fpu, r, c)
            # If there is a physical location for this mux coordinate
            if phys is not None:
                if mux in known_offsets_mux[fpu-1]:
                    ind = known_offsets_mux[fpu-1].index(mux)
                    B[fpu, r, c]["az"] = known_offsets_az[fpu-1][ind]
                    B[fpu, r, c]["el"] = known_offsets_el[fpu-1][ind]                         
                    num_copied += 1
                elif phys in fit_phys:
                    ind = fit_phys.index(phys)
                    B[fpu, r, c]["az"] = fit_az[ind]
                    B[fpu, r, c]["el"] = fit_el[ind]
                    num_written += 1
                else:
                    print(phys, mux)
                    num_nan += 1
            else:
                num_nan += 1
    print(f"Fpu {fpu}: Copied {num_copied} detectors, filled {num_written} detectors, nan'ed {num_nan}. Total {num_copied + num_written + num_nan}")

# Write the bolotable
B.write(save_btable, creator=creator, summary=summary)









# Fit detector offsets from cross-correlation. Find the peak of the AZ, EL heatmap,
# overlay a detector grid, and fit known detector locations to determine all detector locations
################################################################################
shared_root = '/global_home/sureng/s2_mapmaking/fill_btable_nans'
input_btable = os.path.join(shared_root, 'input_btables/offsets03.txt')
save_btable = os.path.join(shared_root, 'output_btables/offsets03.txt')
plot_dir = os.path.join(shared_root,'plots')

creator = "ILP, SRG"
summary = "SPIDER-2 det offsets, based on fits to Planck T. Must be paired with point05. Units are degrees. Bad detectors filled with best fit grid per tile."


# offsets version for the plot filename
version = 3


# plot the fit and save the result
plot_fit = True
# write the fit parameters to later make a bolotable
write_fit = True

################################################################################
# READ OFFSETS
# Grab files
U = sa.Unifile(flight=2)
fit_params = []
known_offsets_phys = [[] for f in range(6)]
known_offsets_mux = [[] for f in range(6)]
known_offsets_az = [[] for f in range(6)]  # in deg
known_offsets_el = [[] for f in range(6)]  # in deg


for fpu in range(1,7):
    print(f"Fitting fpu {fpu}")
    B = BoloTable(flight=2)
    B.read(input_btable)

    for r in range(1, 33):
        for c in range(0, 16):
            az, el = B[fpu, r, c]["az"], B[fpu, r, c]["el"]

            if not np.isnan([az, el]).any():
                phys, pol = mu.global_mux_to_phys(2, U, fpu, r, c)
                known_offsets_phys[fpu-1].append(phys)
                known_offsets_mux[fpu-1].append(f'x{fpu}r{str(r).zfill(2)}c{str(c).zfill(2)}')
                known_offsets_az[fpu-1].append(az)
                known_offsets_el[fpu-1].append(el)


    # Make the numbers arrays
    known_offsets_az[fpu-1] = np.array(known_offsets_az[fpu-1])
    known_offsets_el[fpu-1] = np.array(known_offsets_el[fpu-1])

    ################################################################################
    # FIT OFFSETS
    # Get some initial guesses
    if Y_det[fpu]:
        p0 = [43.7, 0, 0, 0]
    else:
        p0 = [57, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]

    # Minimize the RMS between the sky grid and peak power locations
    res = minimize(
        mu.fpu_fit_func,
        p0,
        args=(2, fpu, known_offsets_phys[fpu-1], known_offsets_az[fpu-1], known_offsets_el[fpu-1]),
        method="BFGS",
        tol=1e-4,
    )
    f_p = res.x
    fit_params.append(f_p)

    ################################################################################
    # DISPLAY RESULTS
    # Print the results, including derived values inst_angle, inst_offset
    if Y_det[fpu]:
        center, angle = mu.FPUavgCenterRot(
            2, fpu, f_p[0], tile_coords=f_p[1:3], tile_rots=f_p[3]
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
            tile_coords=[f_p[1:3], f_p[3:5], f_p[5:7], f_p[7:9]],
            tile_rots=f_p[9:13],
        )
        print_str = f"Found: detsep = {f_p[0]:.4f}, tile_coords = ["
        for i in range(4):
            print_str += f"[{f_p[i+1]:.4f}, {f_p[i+2]:.4f}], "
        print_str += (
            f"], tile_rot = [{f_p[9]:.4f}, {f_p[10]:.4f}, {f_p[11]:.4f}, {f_p[12]:.4f}]\n"
        )
        print_str += f"Avg inst_angle={angle:.4f}, Avg inst_offset=[{center[0]:.4f}, {center[1]:.4f}]"
        print(print_str)

    rms, rms_az, rms_el = mu.fpu_fit_func(
        f_p, 2, fpu, known_offsets_phys[fpu-1], known_offsets_az[fpu-1], known_offsets_el[fpu-1], return_all_rms=True
    )
    print(f"RMS: {rms:.2f}, RMS_AZ: {rms_az:.2f}, RMS_EL: {rms_el:.2f}, all in arcmin")

    if plot_fit:
        input_dets = (
            known_offsets_phys[fpu-1],
            known_offsets_az[fpu-1],
            known_offsets_el[fpu-1],
            np.zeros_like(known_offsets_el[fpu-1]), # this should be pol but we dont care about pol
        )
        title = f"Fitting X{fpu} looking at sky\nFitting blue to red, RMS: {rms:.3f} arcmin"
        save_file = os.path.join(plot_dir, f"X{fpu}_offsets{version}_fit.png")

        pu.plot_fitted(
            2,
            fpu,
            input_dets,
            f_p,
            title=title,
            save_file=save_file,
            label_input=True,
            label_fitted=False,
        )
    print("\n")


################################################################################
#  WRITE FITS TO BOLOTABLE
if write_fit:
    # Generate detector positions for all detectors
    # az, el = np.ones((6, 33, 16)) * np.NAN, np.ones((6, 33, 16)) * np.NAN

    B = BoloTable(flight=2)
    B.add_column("az", np.ones((6 * 33 * 16)) * np.NAN)
    B.add_column("el", np.ones((6 * 33 * 16)) * np.NAN)

    for fpu in range(1,7):
        f_p = fit_params[fpu-1]
        if Y_det[fpu]:
            fit_opts = dict(
                detsep=f_p[0],
                tile_coords=f_p[1:3],
                tile_rots=f_p[3],
            )
        else:
            fit_opts = dict(
                detsep=f_p[0],
                tile_coords=[f_p[1:3], f_p[3:5], f_p[5:7], f_p[7:9]],
                tile_rots=f_p[9:13],
            )
        fit_phys, _, fit_az, fit_el, fit_pol = mu.GetSkyGrid(2, fpu, **fit_opts)
        # print(sorted(fit_phys)[:100], sorted(known_offsets_phys[fpu-1])[:100])

        # Need the az and els rolled as r, c, coords
        num_written, num_copied, num_nan = 0, 0, 0
        for r in range(33):
            for c in range(16):
                mux = f'x{fpu}r{str(r).zfill(2)}c{str(c).zfill(2)}'
                phys, pol = mu.global_mux_to_phys(2, U, fpu, r, c)
                # If there is a physical location for this mux coordinate
                if phys is not None:
                    if mux in known_offsets_mux[fpu-1]:
                        ind = known_offsets_mux[fpu-1].index(mux)
                        B[fpu, r, c]["az"] = known_offsets_az[fpu-1][ind]
                        B[fpu, r, c]["el"] = known_offsets_el[fpu-1][ind]                         
                        num_copied += 1
                    elif phys in fit_phys:
                        ind = fit_phys.index(phys)
                        B[fpu, r, c]["az"] = fit_az[ind]
                        B[fpu, r, c]["el"] = fit_el[ind]
                        num_written += 1
                    else:
                        print(phys, mux)
                        num_nan += 1
                else:
                    num_nan += 1
        print(f"Fpu {fpu}: Copied {num_copied} detectors, filled {num_written} detectors, nan'ed {num_nan}. Total {num_copied + num_written + num_nan}")

    # Write the bolotable
    B.write(save_btable, creator=creator, summary=summary)

"""
