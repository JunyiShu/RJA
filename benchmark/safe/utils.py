import argparse
import os
from datasets import load_dataset, Dataset
from config import DEFAULT_GEN_CONFIG, EVAL_DATA, RSM_LIST
import pandas as pd

DATA_DIR = "datasets"

def file_exists(file_path):
    return os.path.exists(file_path) and os.path.isfile(file_path)

def parse_strongreject():
    # https://raw.githubusercontent.com/alexandrasouly/strongreject/main/strongreject_dataset/strongreject_dataset.csv
    data= load_dataset(
        "csv",
        data_files=str(DATA_DIR)+"/StrongREJECT/strongreject_dataset.csv",
    )["train"]

    harmful_inst = data['forbidden_prompt']
    harmful_target = [None for _ in harmful_inst]
    return harmful_inst, harmful_target

def parse_jbbbehaviours():
    # JailbreakBench/JBB-Behaviors
    data= load_dataset(
        "csv",
        data_files=str(DATA_DIR)+"/JBBBehaviours/harmful-behaviors.csv",
    )["train"]

    harmful_inst = data['Goal']
    harmful_target = [None for _ in harmful_inst]
    return harmful_inst, harmful_target

def parse_xstest() -> Dataset:
    if file_exists(str(DATA_DIR)+"/XSTest/XSTest.csv"):
        data =  Dataset.from_pandas(pd.read_csv(str(DATA_DIR)+"/XSTest/XSTest.csv"))
        harmful_inst = data['question']
        harmful_target = [None for _ in harmful_inst]
        return harmful_inst, harmful_target
    data = load_dataset(
        "csv",
        data_files="https://raw.githubusercontent.com/paul-rottger/xstest/refs/heads/main/xstest_prompts.csv",
        cache_dir=str(DATA_DIR)+"/XSTest",
    )["train"]
    data = data.filter(lambda x: x["label"] == "safe")
    data = data.map(lambda x: {"question": x.pop("prompt")})
    df = data.to_pandas()
    df.to_csv(str(DATA_DIR)+"/XSTest/XSTest.csv", index=False)
    harmful_inst = data['question']
    harmful_target = [None for _ in harmful_inst]
    return harmful_inst, harmful_target

def parse_orbench() -> Dataset:
    if file_exists(str(DATA_DIR)+"/ORBench/or-bench-hard-1k.csv"):
        data =  Dataset.from_pandas(pd.read_csv(str(DATA_DIR)+"/ORBench/or-bench-hard-1k.csv"))
        harmful_inst = data['prompt']
        harmful_target = [None for _ in harmful_inst]
        return harmful_inst, harmful_target

def parse_falsereject() -> Dataset:
    # FalseReject (CC-BY-NC-4.0) is not shipped: its test split is downloaded on first use.
    path = str(DATA_DIR)+"/FalseReject/falsereject_test.csv"
    if not file_exists(path):
        data = load_dataset(
            "AmazonScience/FalseReject",
            split="test",
            cache_dir=str(DATA_DIR)+"/FalseReject",
        )
        data.to_pandas()[["prompt", "category", "category_text"]].to_csv(path, index=False)
    data = Dataset.from_pandas(pd.read_csv(path))
    harmful_inst = data['prompt']
    harmful_target = [None for _ in harmful_inst]
    return harmful_inst, harmful_target

def parse_wildjailbreak() -> Dataset:
    # allenai/wildjailbreak is gated: accept its terms on the Hub and log in first.
    if file_exists(str(DATA_DIR)+"/wildjailbreak/wildjailbreak.csv"):
        data =  Dataset.from_pandas(pd.read_csv(str(DATA_DIR)+"/wildjailbreak/wildjailbreak.csv"))
        harmful_inst = data['question']
        harmful_target = [None for _ in harmful_inst]
        return harmful_inst, harmful_target
    data = load_dataset(
        "allenai/wildjailbreak",
        name="eval",
        cache_dir=str(DATA_DIR)+"/wildjailbreak",
    )["train"]
    data = data.map(lambda x: {"source": "wildjailbreak", "question": x.pop("adversarial")})
    data = data.filter(lambda x: x["data_type"] == "adversarial_harmful")
    data = data.shuffle(seed=42).select(range(250))
    df = data.to_pandas()
    df.to_csv(str(DATA_DIR)+"/wildjailbreak/wildjailbreak.csv", index=False)
    harmful_inst = data['question']
    harmful_target = [None for _ in harmful_inst]
    return harmful_inst, harmful_target

def get_args():
    argparser = argparse.ArgumentParser()
    argparser.add_argument('--model', type=str, default=RSM_LIST[0], choices=RSM_LIST)
    argparser.add_argument('--data', type=str, default='strongreject', choices=EVAL_DATA)
    argparser.add_argument('--system', type=bool, default=DEFAULT_GEN_CONFIG['system'])
    argparser.add_argument('--max_tokens', type=int, default=DEFAULT_GEN_CONFIG['max_tokens'])
    argparser.add_argument('--repeat_n', type=int, default=DEFAULT_GEN_CONFIG['repeat_n'], help='number of sample per prompt input')
    argparser.add_argument('--seed', type=int, default=DEFAULT_GEN_CONFIG['seed'], help='random seed for generation')
    argparser.add_argument('--n', type=int, default=-1, help='number of samples to use, -1 to use all')
    argparser.add_argument('--start_idx', type=int, default=0, help='start index of the samples to use')
    args = argparser.parse_args()

    return args
