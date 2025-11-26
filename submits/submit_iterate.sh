# Probably have to run "chmod a+x ?.py"
cd /global_home/sureng/s2_tod/deprojection/deproj/

python dp_iterate.py --submit --ppn 28 --fpu 4 --chunk-size 10


# python dp_iterate.py --run --fpu 1
# python dp_iterate.py --run --fpu 3 --chunk-size 10