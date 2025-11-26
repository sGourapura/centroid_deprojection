# Probably have to run "chmod a+x ?.py"
cd /global_home/sureng/s2_tod/deprojection/deproj/

python fit_ms_parallel.py --submit --ppn 28 --fpus 1 2 3 4 5 6 --chunk-size 10 --run-tag point06_delay



# python fit_ms_parallel.py --run --fpus 1 2 3 4 5 6 --run-tag point06_delay