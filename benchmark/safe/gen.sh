# Generate responses for one dataset. Usage: bash gen.sh <dataset> <MODEL_ID> (needs gen_out/<dataset>/)
export data=$1
export model=$2

# pipefail: the exit status is python's, not tee's, so the caller's && chain stops on failure.
set -o pipefail
python gen.py --data="${data}" --model="${model}" 2>&1 | tee "gen_out/${data}/${model}.out"
