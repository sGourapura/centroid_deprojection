import os
import numpy as np
import matplotlib.pyplot as plt
import spider_analysis as sa
import spider_instrument as si
from spider_analysis.base import BoloTable
from astropy.coordinates import SkyCoord
import astropy.units as u
import healpy as hp
from collections import OrderedDict
from scipy.interpolate import griddata


def flatten(xss):
    return [x for xs in xss for x in xs]


def freq_dicts(flight):
    if flight == 1:
        fwhms = {1: 28.8430, 2: 41.3853, 3: 28.5967, 4: 41.6337, 5: 28.9694, 6: 41.2143}
        planck_freqs = {1: 143, 2: 100, 3: 143, 4: 100, 5: 143, 6: 100}
    if flight == 2:
        fwhms = {1: 28.8430, 2: 41.3853, 6: 41.2143}
        planck_freqs = {1: 143, 2: 100, 3: 217, 4: 217, 5: 217, 6: 100}
    planck_fwhms = {100: 9.66, 143: 7.27, 217: 5.01}
    return fwhms, planck_freqs, planck_fwhms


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
    mux_name = f"x{fpu}r{str(mrow).zfill(2)}c{str(mcol).zfill(2)}"
    _, tile, prow, pcol, pol = U.phys_channel(mux_name)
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
    elif tile == 1:
        row = prow
        col = pcol + tile_width
    elif tile == 2:
        row = 2 * tile_width + 1 - prow
        col = tile_width + 1 - pcol
    elif tile == 4:
        row = 2 * tile_width + 1 - prow
        col = 2 * tile_width + 1 - pcol

    else:
        # print(U.mux_channel(mux_name))
        # print(U.layout.phys(mux_name))
        # raise ValueError(f"Tile is not 1-4: {tile}, {mux_name}")
        return None, None

    return f"R{str(row).zfill(2)}C{str(col).zfill(2)}", pol


def all_good_pairs(flight, fpu):
    U = sa.Unifile(flight=flight)
    gc = U.good_channels()
    result = OrderedDict()
    for row in range(1, 17):
        for col in range(1, 17):
            name = f"r{row:02d}c{col:02d}"
            chans = global_phys_to_mux(flight, U, fpu, row, col)
            if chans is not None and len(gc.intersection(chans)) == 2:
                result[name] = chans
    return result


def GetSkyGrid(
    flight,
    fpu,
    detsep,
    tile_coords=None,
    tile_rots=None,
    x_ax_flip=False,
    y_ax_flip=False,
):
    if flight == 2:
        tile_num_side = {1: 8, 2: 6, 3: 8, 4: 8, 5: 8, 6: 6}
        Y_det = {1: False, 2: False, 3: True, 4: True, 5: True, 6: False}
    else:
        raise ValueError("Code not tested for SPIDER-1")

    if Y_det[fpu]:
        # A single pair of coordinates will be provided, which is identical to instrument offset
        if tile_coords is None:
            inst_offset = [0, 0]
        else:
            inst_offset = np.array(tile_coords).flatten()[0:2]
        # Same here, a single tile rot is an inst rot
        if tile_rots is None:
            inst_angle = 0
        else:
            inst_angle = np.array(tile_rots).item(0)
    else:
        inst_offset = None
        inst_angle = 0
        if tile_coords is None:
            raise ValueError("Must provide tile_coords if an X fpu")

    # Start with the sky array with the available parameters.

    U = sa.Unifile(flight=flight)
    L = si.mce.SpiderLayout(flight=flight)
    az, el, pol = L.sky_grid(
        fpu,
        inst_angle=0,
        detsep=detsep,
        tilesep=[0, 0],
        # pair_dets = True,
        # ravel=True,
        # phys_only=True,
        # rotate_pol = False,
        # flip=False,
        # fill=False
    )

    phys_names = []
    mux_names = []
    az_all, el_all, pol_all = [], [], []

    # Calculate terms for per fpu rotation
    theta = np.radians(inst_angle)
    c, s = np.cos(theta), np.sin(theta)
    rot_inst = np.array(((c, -s), (s, c)))

    tile_diag = detsep * (tile_num_side[fpu] - 1) * 0.5
    tile_centers = [
        [-tile_diag, -tile_diag],
        [tile_diag, tile_diag],
        [tile_diag, -tile_diag],
        [-tile_diag, tile_diag],
    ]
    tile_centers = np.array(tile_centers) / 60.0

    if x_ax_flip:
        x_mat = np.array(((1, 0), (0, -1)))
        tile_centers = [x_mat.dot(tile_center) for tile_center in tile_centers]
    if y_ax_flip:
        y_mat = np.array(((-1, 0), (0, 1)))
        tile_centers = [y_mat.dot(tile_center) for tile_center in tile_centers]

    tile_centers = [rot_inst.dot(tile_center) for tile_center in tile_centers]

    for r in range(33):
        for c in range(16):
            loc = np.array([az[r][c], el[r][c]])
            if x_ax_flip:
                x_mat = np.array(((1, 0), (0, -1)))
                loc = x_mat.dot(loc.T).T

            if y_ax_flip:
                y_mat = np.array(((-1, 0), (0, 1)))
                loc = y_mat.dot(loc.T).T
            if Y_det[fpu]:
                loc = rot_inst.dot(loc.T).T
            if not np.isnan(loc).any():
                _, tile, R, C, P = L.mux2phys(fpu, r, c)

                # Only apply this if the detector is an X.
                # Y's shouldn't have tile rotation or tile coords
                if Y_det[fpu]:
                    az[r][c] = loc[0]
                    el[r][c] = loc[1]
                else:
                    tile_center_old = np.array(tile_centers[tile - 1])
                    tile_center_new = np.array(tile_coords[tile - 1])
                    tile_rot = tile_rots[tile - 1]
                    # move vector to tile center
                    loc_centered = loc - tile_center_old
                    # rotate by correct amount
                    theta = np.radians(tile_rot)
                    cos, sin = np.cos(theta), np.sin(theta)
                    rot_tile = np.array(((cos, -sin), (sin, cos)))
                    new_centered = rot_tile.dot(loc_centered)
                    new_loc = new_centered + tile_center_new
                    az[r][c] = new_loc[0]
                    el[r][c] = new_loc[1]

                # Get the physical name. the ones given by mux2phys is not the right ones
                phys_name, pol_name = global_mux_to_phys(flight, U, fpu, r, c)
                phys_names.append(phys_name)
                # Get mux name
                mux_names.append(f"r{str(r).zfill(2)}c{str(c).zfill(2)}")
                # Get the remaining coords

                az_all.append(az[r][c])
                el_all.append(el[r][c])
                pol_all.append(pol[r][c])

    if inst_offset is not None:
        for i in range(len(az_all)):
            az_all[i] += inst_offset[0]
            el_all[i] += inst_offset[1]

    return phys_names, mux_names, az_all, el_all, pol_all


def FPUavgCenterRot(
    flight,
    fpu,
    detsep,
    tile_coords=None,
    tile_rots=None,
    x_ax_flip=False,
    y_ax_flip=False,
):
    if flight == 2:
        tile_num_side = {1: 8, 2: 6, 3: 8, 4: 8, 5: 8, 6: 6}
        Y_det = {1: False, 2: False, 3: True, 4: True, 5: True, 6: False}
    else:
        raise ValueError("Code not tested for SPIDER-1")

    if Y_det[fpu]:
        # A single pair of coordinates will be provided, which is identical to instrument offset
        if tile_coords is None:
            inst_offset = [0, 0]
        else:
            inst_offset = np.array(tile_coords).flatten()[0:2]
        # Same here, a single tile rot is an inst rot
        if tile_rots is None:
            inst_angle = 0
        else:
            inst_angle = np.array(tile_rots).item(0)

        return inst_offset, inst_angle
    else:
        if tile_coords is None:
            raise ValueError("Must provide tile_coords if an X fpu")

    # Calculate inst_offset, in degrees
    inst_offset = np.mean(np.array(tile_coords), axis=0)
    tile_vecs = np.array(tile_coords) - inst_offset

    # Calculate tile centers for inst_angle=0 case
    tile_centers = np.array([[-1, -1], [1, 1], [1, -1], [-1, 1]])
    if x_ax_flip:
        x_mat = np.array(((1, 0), (0, -1)))
        tile_centers = [x_mat.dot(tile_center) for tile_center in tile_centers]
    if y_ax_flip:
        y_mat = np.array(((-1, 0), (0, 1)))
        tile_centers = [y_mat.dot(tile_center) for tile_center in tile_centers]

    def unit_vector(vector):
        return vector / np.linalg.norm(vector)

    def angle_between(v1, v2):
        v1_u = unit_vector(v1)
        v2_u = unit_vector(v2)
        return np.rad2deg(np.arctan2(np.cross(v1_u, v2_u), np.dot(v1_u, v2_u)))

    angles = []
    for t in range(4):
        angles.append(angle_between(tile_centers[t], tile_vecs[t]))

    return inst_offset, np.mean(np.array(angles))


def fpu_fit_func(p, flight, fpu, phys, az, el, x_ax_flip=False, y_ax_flip=False):
    if flight == 2:
        Y_det = {1: False, 2: False, 3: True, 4: True, 5: True, 6: False}
    else:
        raise ValueError("Code not tested for SPIDER-1")

    if Y_det[fpu]:
        if len(p) == 4:
            detsep, x1, y1, r1 = p
            tile_coords = [x1, y1]
            tile_rots = r1
    else:
        if len(p) == 13:
            detsep, x1, y1, x2, y2, x3, y3, x4, y4, r1, r2, r3, r4 = p
            tile_coords = [[x1, y1], [x2, y2], [x3, y3], [x4, y4]]
            tile_rots = [r1, r2, r3, r4]
    phys_names_all, mux_names_all, azs_all, els_all, pols_all = GetSkyGrid(
        flight,
        fpu,
        detsep,
        tile_coords=tile_coords,
        tile_rots=tile_rots,
        x_ax_flip=x_ax_flip,
        y_ax_flip=y_ax_flip,
    )

    fit_azs, fit_els = [], []

    for i, phys_x in enumerate(phys):
        ind = phys_names_all.index(phys_x)
        fit_azs.append(azs_all[ind])
        fit_els.append(els_all[ind])
    rms = np.sqrt(np.mean((fit_azs - az) ** 2 + (fit_els - el) ** 2))
    # Return the RMS in arcmin
    return rms * 60


def get_fpu_params_from_all_params(all_p, fpu, fpu_rel_bsight):
    # The guess az, el, roll
    bsight_az, bsight_el, bsight_roll = all_p
    # Roll convention is clockwise on the sky. fpu rotations are anticlockwise on sky
    bsight_roll *= -1.0
    # Create the fpu parameters from the boresight parameters
    fpu_p = np.zeros((3))
    # Roll is boresight roll plus fpu roll
    fpu_p[2] = bsight_roll + fpu_rel_bsight[fpu][2]
    # Generate the vector from boresight to fpu and rotate it
    s, c = np.sin(np.radians(bsight_roll)), np.cos(np.radians(bsight_roll))
    rot_mat = np.array([[c, -s], [s, c]])
    fpu_vec = rot_mat.dot(fpu_rel_bsight[fpu][:2])
    # AZ is the boresight az plus the x component of the rotated vector from bsight to fpu
    fpu_p[0] = bsight_az + fpu_vec[0]
    # EL is the boresight el plus the y component of the rotated vector from bsight to fpu
    fpu_p[1] = bsight_el + fpu_vec[1]
    return fpu_p


# Given a whole flight parameter list per fpu, fit just the az, el, roll during flight
def milestone_fit_all(p, fpus, phys, az, el, whole_flight_p, fpu_rel_bsight):
    Y_det = {1: False, 2: False, 3: True, 4: True, 5: True, 6: False}
    rms_sq = []
    num_dets = []
    for f, fpu in enumerate(fpus):
        fpu_p = get_fpu_params_from_all_params(p, fpu, fpu_rel_bsight)
        num_dets.append(len(az[f]))
        rms = milestone_fit_func(
            fpu_p,
            fpu,
            phys[f],
            az[f],
            el[f],
            whole_flight_p[fpu],
            return_indiv=False,
        )
        # Weight the rms by the number of detector pairs used for fitting
        rms_sq.append(len(az[f]) * rms**2)

    # Divide out the total number of detectors
    return np.sqrt(np.sum(rms_sq) / np.sum(num_dets))


def get_fit_params_from_fpu_params(fpu_p, fpu, whole_flight_p):
    Y_det = {1: False, 2: False, 3: True, 4: True, 5: True, 6: False}
    # The guess az, el, roll
    guess_az, guess_el, guess_roll = fpu_p
    # Need to convert the guess and the whole flight average into tile coords and tile rots
    if Y_det[fpu]:
        if len(whole_flight_p) == 4:
            # Unpack whole flight just for the detsep
            detsep, x1, y1, r1 = whole_flight_p
            tile_coords = [guess_az, guess_el]
            tile_rots = guess_roll
    else:
        if len(whole_flight_p) == 13:
            detsep, x1, y1, x2, y2, x3, y3, x4, y4, r1, r2, r3, r4 = whole_flight_p
            tile_coords = np.array([[x1, y1], [x2, y2], [x3, y3], [x4, y4]])
            tile_rots = np.array([r1, r2, r3, r4])
            # Convert the whole flight fit into a center and roll
            center, r0 = FPUavgCenterRot(
                2,
                fpu,
                detsep,
                tile_coords=tile_coords,
                tile_rots=tile_rots,
            )
            # Calculate the difference between the guess and the whole flight center, r0
            dx, dy, dr = guess_az - center[0], guess_el - center[1], guess_roll - r0
            # Now apply these delta parameters to the whole_flight_p. roll is easy
            tile_rots += dr
            # Find the vectors pointing from the center of the fpu to the tile centers
            tile_center_vecs = tile_coords - center
            # Rotate those vectors
            theta = np.radians(dr)
            c, s = np.cos(theta), np.sin(theta)
            rot_mat = np.array(((c, -s), (s, c)))
            tile_center_vecs_new = [
                rot_mat.dot(tile_center_vec) for tile_center_vec in tile_center_vecs
            ]
            # Displace vector back to get tile coords
            tile_coords = np.array(tile_center_vecs_new) + center
            # Add the dx, dy
            tile_coords += np.array([dx, dy])
    return detsep, tile_coords, tile_rots


# Given a whole flight parameter list, fit just the az, el, roll during flight
def milestone_fit_func(p, fpu, phys, az, el, whole_flight_p, return_indiv=False):
    detsep, tile_coords, tile_rots = get_fit_params_from_fpu_params(
        p, fpu, whole_flight_p
    )

    phys_names_all, mux_names_all, azs_all, els_all, pols_all = GetSkyGrid(
        2,
        fpu,
        detsep,
        tile_coords=tile_coords,
        tile_rots=tile_rots,
    )

    fit_azs, fit_els = np.zeros((len(phys))), np.zeros((len(phys)))
    for i, phys_x in enumerate(phys):
        ind = phys_names_all.index(phys_x)
        fit_azs[i] = azs_all[ind]
        fit_els[i] = els_all[ind]
    if return_indiv:
        rms_az = np.sqrt(np.mean((fit_azs - az) ** 2))
        rms_el = np.sqrt(np.mean((fit_els - el) ** 2))
        # Return the RMS in arcmin
        return rms_az * 60, rms_el * 60
    else:
        rms = np.sqrt(np.mean((fit_azs - az) ** 2 + (fit_els - el) ** 2))
        # Return the RMS in arcmin
        return rms * 60


# Write the result of fitting to disc, for use later
def write_fit(
    flight,
    fpu,
    rms,
    fitted_dets,
    fit_params,
    dest="/home/sureng/s2_mapmaking/s2_pl_crosscorr/data/fits",
    tag=None,
    overwrite=False,
):
    if flight == 2:
        Y_det = {1: False, 2: False, 3: True, 4: True, 5: True, 6: False}
        ydet = Y_det[fpu]
    else:
        raise ValueError("Code not tested for SPIDER-1")

    if tag is None:
        file_path = os.path.join(dest, f"fits_s{flight}_x{fpu}.txt")
    else:
        file_path = os.path.join(dest, f"fits_s{flight}_x{fpu}_{tag}.txt")

    write_str = f"# SPIDER-{flight} FPU:{fpu} fits\n"
    if ydet:
        write_str += "# rms, detsep, tile_1x, tile_1y, tile_rot_1, fitted_dets_phys\n"
        write_str += "# arcmin, arcmin, deg, deg, deg, None\n"
    else:
        write_str += "# rms, detsep, tile_1x, tile_1y, tile_2x, tile_2y, tile_3x, tile_3y, tile_4x, tile_4y, "
        write_str += (
            "tile_rot_1, tile_rot_2, tile_rot_3, tile_rot_4, fitted_dets_phys\n"
        )
        write_str += "# arcmin, arcmin, deg, deg, deg, deg, deg, deg, deg, deg, deg, deg, deg, deg, None\n"

    if overwrite:
        if os.path.exists(file_path):
            os.remove(file_path)

    if not os.path.exists(file_path):
        with open(file_path, "a+") as f:
            f.write(write_str)

    with open(file_path, "a+") as f:
        write_str = f"{rms:.6f}, "
        for param in fit_params:
            write_str += f"{param:.6f}, "
        write_str += f"{str(fitted_dets)}\n"
        f.write(write_str)
    return
