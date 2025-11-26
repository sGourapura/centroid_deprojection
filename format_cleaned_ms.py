#!/usr/bin/env python
import spider_analysis as sa
import numpy as np
import os
import matplotlib.pyplot as plt
from spider_analysis.pointing.milestone_class import Milestones

import sys

sys.path.append("../")
import util_deproj as ud


run_tag = "point06_delay"
ts_dir = (
    f"/data_fast/sureng/s2_tod/deprojection/deproj/{run_tag}/all_fpus_milestones_final"
)
milestones_clean = os.path.join(ts_dir, f"x_avg_gpr_RBF_ExpSine_10min_00.txt")
save_file = "/home/sureng/spider_tools/analysis/config2/milestones/ms_deproj_cleaned_10min_01.txt"


# sample, delta_AZ, delta_EL, delta_Roll, sigma_delta_AZ, sigma_delta_EL, sigma_delta_Roll
ms_all = ud.read_milestone_timestream(milestones_clean)
print(ms_all.shape)

# # Ingredients for making a time array
# U = sa.Unifile(flight=2, default_latest=True)
# fs_hz = 20.0 / U.time_scale
# sync_start, mce_len = U.get_sync_count(return_start=True, fpu=1) # Sync start is always the same for all fpus


syncs = ms_all[0].astype(int)
ms = Milestones(flight=2, syncs=syncs)
columns = [
    "sync",
    "delta_az",
    "delta_el",
    "delta_roll",
    "sigma_delta_az",
    "sigma_delta_el",
    "sigma_delta_roll",
]
for c, column in zip(range(1, 7), columns[1:]):
    ms.add_column(column, ms_all[c])

# print("Initialized milestones: ")
# print(repr(ms))
# print("Columns:")
# print(repr(ms.columns()))
# print("Sync indexes:")
# print(repr(ms.sync_indexes()))

priors = ["ms_deproj_cleaned_10min_00"]
units = ["None"]
for i in range(6):
    units.append("degrees")

summary = " Mean zero milestones with 10-min chunks\n"
summary += "Trimmed 310 milestones with iterative GPR RBF_ExpSine\n"
summary += (
    "Sim based average errors: 0.0069, 0.0070, and 0.0778 degrees for AZ, EL, Roll\n"
)
summary += "Dependencies: point08, offsets04, time_chunk_10min"


ms.log.set_verbosity("detail")
ms.write(
    save_file, creator="SRG", summary=summary, priors=priors, units=units, gzip=False
)
