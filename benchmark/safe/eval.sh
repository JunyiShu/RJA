# Judge one result file. Usage: bash eval.sh <dataset> <MODEL_ID> <judge> (needs eval_out/<dataset>/)
export data=$1
export model=$2
export eval_model=$3

# pipefail: the exit status is python's, not tee's, so the caller's && chain stops on failure.
set -o pipefail
python eval.py --model="${eval_model}" \
  --file_path="result/${model}/${data}.json" 2>&1 | tee "eval_out/${data}/${model}.${eval_model}.out"
