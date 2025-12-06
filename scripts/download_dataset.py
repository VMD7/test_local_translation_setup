import os
import json
import argparse
from datasets import load_dataset

def save_split_to_jsonl(dataset, split_name, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"{split_name}.jsonl")
    with open(out_path, "w", encoding="utf-8") as f:
        for item in dataset:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(f"Saved {split_name} → {out_path}, total {len(dataset)} records")

def download_and_save_pg19(output_dir):
    # Load PG‑19 dataset
    ds = load_dataset("emozilla/pg19")
    print("Dataset splits found:", list(ds.keys()))

    # Save each split
    for split in ["train", "validation", "test"]:
        if split in ds:
            save_split_to_jsonl(ds[split], split, output_dir)
        else:
            print(f"Warning: split '{split}' not found")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download PG-19 dataset and save splits as JSONL")
    parser.add_argument(
        "--output_dir", 
        type=str, 
        default="pg19_data",
        help="Directory to save the JSONL files (default: './pg19_data')"
    )
    args = parser.parse_args()
    
    download_and_save_pg19(args.output_dir)
