import argparse
from config import GOLDEN_DATASET_PATH, OUTPUT_PATH
from rag_pipeline import run_pipeline_for_dataset

parser = argparse.ArgumentParser()
parser.add_argument("--limit", type=int, default=None,
                    help="Number of golden questions to run (e.g. 5 or 30)")
args = parser.parse_args()

run_pipeline_for_dataset(
    dataset_path=GOLDEN_DATASET_PATH,
    output_path=OUTPUT_PATH,
    limit=args.limit
)
