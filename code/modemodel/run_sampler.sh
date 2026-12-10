source ~/lab_dir/miniconda3/etc/profile.d/conda.sh; conda activate candela-9520
cd "$(dirname "$0")"
nice python modemodel.py sampler sampler_final.json --T 130 800 1300 30000 --seeds 16 --eta 0.3 > sampler_final.log 2>&1
