#!/usr/bin/env bash
#SBATCH --job-name=fit_milestones
#SBATCH --mem=4096
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=1
#SBATCH --time=24:00:00

cd /global_home/sureng/s2_tod/deprojection/deproj
python fit_milestones.py