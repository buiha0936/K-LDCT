#!/bin/bash
# NOTE (release): private absolute paths were replaced by placeholders in CAPITALS (KLDCT_ROOT, NIFTI_DIR, WORK_DIR, ...).
# Set them to your own directories (see README, section 'Path placeholders'). Needs image data that are NOT released unless stated.
# usage: 20_run_totalseg.sh <part 0..N-1> <N>
# Chạy TotalSegmentator (task total, thường) tuần tự theo phần; bỏ qua ca đã có DONE.
PART=$1; N=$2
R=KLDCT_ROOT
IN=NIFTI_DIR
OUT=$R/b2b_size/masks
export TOTALSEG_HOME_DIR=$R/totalseg_weights
export PYTHONIOENCODING=utf-8
source WORK_DIR/miniconda3/etc/profile.d/conda.sh
conda activate nnunet_totalseg
mkdir -p $OUT
i=0
for f in $(ls $IN/KLDCT_*.nii.gz | sort); do
  code=$(basename $f .nii.gz | sed 's/KLDCT_//')
  if [ $((i % N)) -ne $PART ]; then i=$((i+1)); continue; fi
  i=$((i+1))
  [ -f $OUT/$code/DONE ] && continue
  mkdir -p $OUT/$code
  t0=$(date +%s)
  if TotalSegmentator -i $f -o $OUT/$code --task total --roi_subset aorta trachea lung_upper_lobe_left lung_upper_lobe_right lung_middle_lobe_right lung_lower_lobe_left lung_lower_lobe_right -d gpu -q >> $R/logs/b2b_totalseg_part$PART.err 2>&1; then
    echo "$(date +%FT%T) $code ok $(( $(date +%s)-t0 ))s" >> $R/logs/b2b_totalseg_part$PART.log
    touch $OUT/$code/DONE
  else
    echo "$(date +%FT%T) $code FAIL" >> $R/logs/b2b_totalseg_part$PART.log
  fi
done
echo "$(date +%FT%T) PART $PART FINISHED" >> $R/logs/b2b_totalseg_part$PART.log
