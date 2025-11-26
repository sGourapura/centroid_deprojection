import os
import numpy as np
import matplotlib.pyplot as plt
import spider_analysis as sa
from astropy.coordinates import SkyCoord
import astropy.units as u
import healpy as hp
import mapmaking_util as mu


def plotMap(
    m,
    vmin,
    vmax,
    latlon=False,
    latlon_color="k",
    save_dir=None,
    title=None,
    cmap=None,
    region="spider2",
    latlon_pad=None,
    input_coord="C",
    colorbar=True,
    add_masks=None,
    mask_colors=None,
    mask_nside=None,
    norm=None,
    cbar_label=None,
    diverging=False,
    projection="ZEA",
):
    if input_coord == "G":
        print("Rotating from G to C")
        my_m = sa.map.rotate_map(m, coord=("G", "C"))
    elif input_coord == "C":
        my_m = np.copy(m)

    # Regions: spider2, cmb, latlon, rcw38, both. We always want to plot cartesian
    opt = dict(
        cmap=cmap, coord=input_coord, vmin=vmin, vmax=vmax, projection=projection
    )  # region=region,
    if norm is not None:
        opt["norm"] = norm

    plt.figure(figsize=(8, 5))
    plot_opts = opt.copy()
    ax, im = sa.map.wcsview(my_m, diverging=diverging, zorder=1, **plot_opts)
    plt.title(title)  # repr(opt))
    if colorbar:
        plt.colorbar(im, shrink=0.8, label=cbar_label)
    plt.autoscale(False)

    def wcs_scatter(ax, *args, **kwargs):
        """
        Wrapper for plotting points in world coordinates.

        This mainly exists for convenience and not needing to remember how
        to use the transform argument.

        Arguments
        =========
        ax : WCSAxes instance
            The WCS axes, eg from wcs_subplot or wcsview

        Remaining positional and keyword arguments are passed ax.plot

        Returns
        =======
        the Line2D value(s) from ax.plot
        """
        kwargs["transform"] = ax.get_transform("world")
        return ax.scatter(*args, **kwargs)

    def GetBorders(dec_min, dec_max, asc_min, asc_max):
        xll = np.concatenate(
            [
                np.repeat(asc_min, 100),
                np.linspace(asc_min, asc_max, 100),
                np.repeat(asc_max, 100),
                np.linspace(asc_max, asc_min, 100),
            ]
        )
        yll = np.concatenate(
            [
                np.linspace(dec_max, dec_min, 100),
                np.repeat(dec_min, 100),
                np.linspace(dec_min, dec_max, 100),
                np.repeat(dec_max, 100),
            ]
        )
        latlon = SkyCoord(xll * u.deg, yll * u.deg, frame="fk5")
        return {"C": latlon, "G": latlon.transform_to("galactic")}

    # If you want a latlon outline on the mask
    if latlon:
        outline = GetBorders(-55, -15, 18, 80)[input_coord]
        x = outline.spherical.lon.deg
        y = outline.spherical.lat.deg
        sa.map.wcs_plot_world(
            ax, x, y, zorder=9, linewidth=2, color=latlon_color, linestyle="--"
        )

    if latlon_pad is not None:
        outline = GetBorders(
            -55 - latlon_pad, -15 + latlon_pad, 18 - latlon_pad, 80 + latlon_pad
        )[input_coord]
        x = outline.spherical.lon.deg
        y = outline.spherical.lat.deg
        sa.map.wcs_plot_world(ax, x, y, zorder=9, linewidth=2, color=latlon_pad_color)

    if add_masks is not None:
        if mask_colors is None or mask_nside is None:
            raise ValueError("Need mask_colors and mask_nside to plot masks")
        # mask should be a list of indicies
        for mask, color in zip(add_masks, mask_colors):
            lon, lat = hp.pix2ang(mask_nside, mask, lonlat=True)
            wcs_scatter(ax, lon, lat, zorder=8, s=1, color=color)

    plt.tight_layout()

    if save_dir != None:
        plt.savefig(save_dir)
    return


def plot_fitted(
    flight,
    fpu,
    input_dets,
    fit_params,
    title="test",
    save_file=None,
    label_input=True,
    label_fitted=False,
    x_ax_flip=False,
    y_ax_flip=False,
):
    if flight == 2:
        Y_det = {1: False, 2: False, 3: True, 4: True, 5: True, 6: False}
        ydet = Y_det[fpu]
    else:
        raise ValueError("Code not tested for SPIDER-1")

    if ydet:
        pol_a = [0, 45]
        pol_b = [90, 135]
        fit_opts = dict(
            detsep=fit_params[0],
            tile_coords=[fit_params[1], fit_params[2]],
            tile_rots=fit_params[3],
            x_ax_flip=x_ax_flip,
            y_ax_flip=y_ax_flip,
        )

    else:
        pol_a = [0]
        pol_b = [90]
        fit_opts = dict(
            detsep=fit_params[0],
            tile_coords=[
                [fit_params[1], fit_params[2]],
                [fit_params[3], fit_params[4]],
                [fit_params[5], fit_params[6]],
                [fit_params[7], fit_params[8]],
            ],
            tile_rots=[
                fit_params[9],
                fit_params[10],
                fit_params[11],
                fit_params[12],
            ],
            x_ax_flip=x_ax_flip,
            y_ax_flip=y_ax_flip,
        )

    center, angle = mu.FPUavgCenterRot(flight, fpu, **fit_opts)
    fit_phys, _, fit_az, fit_el, fit_pol = mu.GetSkyGrid(flight, fpu, **fit_opts)

    inp_phys, inp_az, inp_el, inp_pol = input_dets

    fig, axs = plt.subplots(1, 1, figsize=(7, 9))

    for i in range(len(fit_phys)):
        if int(fit_pol[i]) in pol_a:
            if fit_phys[i] in inp_phys:
                axs.scatter(fit_az[i], fit_el[i], color="blue", alpha=0.3, s=70)
                print("blue", fit_phys[i], fit_az[i], fit_el[i])
                if label_fitted:
                    axs.text(
                        x=fit_az[i],
                        y=fit_el[i],
                        s=fit_phys[i],
                        va="center",
                        ha="center",
                        size="6",
                    )
            else:
                axs.scatter(fit_az[i], fit_el[i], color="gray", alpha=0.4, s=70)
                # axs.text(x=az, y=el,s=phys_name, va='center', ha='center', size='6')

    for DET, az, el in zip(inp_phys, inp_az, inp_el):
        axs.scatter(az, el, color="red", s=10)
        if label_input:
            axs.text(x=az, y=el, s=DET, va="center", ha="center", size="8")

    axs.set_xlabel("AZ")
    axs.set_ylabel("EL")
    xmin, xmax = axs.get_xlim()
    ymin, ymax = axs.get_ylim()
    xrange, yrange = (
        xmax - xmin,
        ymax - ymin,
    )
    # Add some padding for including the text
    pad = 30  # percent
    xpad, ypad = 0, yrange * pad / 100.0
    axs.set_xlim(xmin, xmax + xpad)
    axs.set_ylim(ymin - ypad, ymax)

    text_str = r"$\bf Found:$" + "\n"
    text_str += f"detsep = {fit_params[0]:.1f}\ntile_coords = ["

    if ydet:
        text_str += f"{fit_params[1]:.2f}, {fit_params[2]:.2f}]\ntile_rot = {fit_params[3]:.1f}\n"
        text_str += (
            f"inst_angle={angle:.1f}, inst_offset=[{center[0]:.2f}, {center[1]:.2f}]"
        )
    else:
        text_str += f"[{fit_params[1]:.2f}, {fit_params[2]:.2f}], [{fit_params[3]:.2f}, {fit_params[4]:.2f}], [{fit_params[5]:.2f}, {fit_params[6]:.2f}], [{fit_params[7]:.2f}, {fit_params[8]:.2f}]]\n"
        text_str += f"tile_rot = [{fit_params[9]:.1f}, {fit_params[10]:.1f}, {fit_params[11]:.1f}, {fit_params[12]:.1f}]\n"
        text_str += f"avg inst_angle={angle:.1f}, avg inst_offset=[{center[0]:.2f}, {center[1]:.2f}]"
    # x, y
    axs.text(
        0.07,
        0.17,
        text_str,
        horizontalalignment="left",
        verticalalignment="top",
        transform=axs.transAxes,
    )

    plt.suptitle(title, fontsize=18)
    print(save_file)
    if save_file is not None:
        plt.savefig(save_file)
    return
