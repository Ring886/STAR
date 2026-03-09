import os
import argparse


def normalize_path(p: str) -> str:
    p = p.replace("\\", "/")
    p = p.replace("//msr-facestore/Workspace/MSRA_EP_Allergan/users/yanghuan/training_data/wflw/rawImages/", "")
    p = p.replace("./rawImages/", "")
    return p


def make_image_dir(base_dir: str, data_definition: str) -> str:
    if data_definition in ["WFLW", "300W", "COFW"]:
        return os.path.join(base_dir, data_definition)
    return base_dir


def iter_tsv_lines(tsv_path: str):
    with open(tsv_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            cols = line.split("\t")
            if len(cols) == 0:
                continue
            yield cols[0]


def check_paths(image_dir: str, tsv_path: str, limit_report: int = 20):
    missing = []
    total = 0
    for rel in iter_tsv_lines(tsv_path):
        rel2 = normalize_path(rel)
        full = os.path.join(image_dir, rel2)
        total += 1
        if not os.path.exists(full):
            if len(missing) < limit_report:
                missing.append(full)
    return total, missing


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image_dir", required=True, help="Base image dir (parent of dataset folders)")
    parser.add_argument("--annot_tsv", required=True, help="TSV path to check")
    parser.add_argument("--data_definition", required=True, choices=["300W", "COFW", "WFLW"])
    args = parser.parse_args()

    img_dir = make_image_dir(args.image_dir, args.data_definition)
    total, missing = check_paths(img_dir, args.annot_tsv)

    print(f"Checked {total} samples against image_dir={img_dir}")
    if missing:
        print(f"Missing files: {len(missing)} (showing up to {len(missing)}):")
        for m in missing:
            print(m)
        exit(2)
    else:
        print("All files are present.")
        exit(0)


if __name__ == "__main__":
    main()

