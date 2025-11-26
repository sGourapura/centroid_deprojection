# Probably have to run "chmod a+x ?.py"
cd /global_home/sureng/s2_tod/deprojection/deproj/

python error_est.py --submit --ppn 28 --fpus 1 2 3 4 5 6 --chunk-size 10 --run-tag point06_delay --make-plots --write-uncleaned

# python error_est.py --run --fpus 1 2 3 4 5 6 --chunk-size 10 --run-tag point06_delay --make-plots --write-uncleaned

