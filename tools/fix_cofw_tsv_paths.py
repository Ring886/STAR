import os
import argparse


def fix_line_path(raw_path: str) -> str:
    p = raw_path.strip()
    p = p.replace("\\", "/")
    p = p.replace("//msr-facestore/Workspace/MSRA_EP_Allergan/users/yanghuan/training_data/wflw/rawImages/", "")
    p = p.replace("./rawImages/", "")
    # Expect like: "test/1.png" or "train/123.png"
    parts = p.split("/")
    if len(parts) != 2:
        return raw_path  # keep as is if unexpected
    split_dir, fname = parts
    stem, _ = os.path.splitext(fname)
    # only digits? then zero-pad and switch to .jpg
    if stem.isdigit():
        idx = int(stem)
        # Some COFW packages start from 1 and have no 000000.jpg
        if idx == 0:
            idx = 1
        new_name = f"{idx:06d}.jpg"
        return f"./rawImages/{split_dir}/{new_name}"
    else:
        return raw_path


def process(in_tsv: str, out_tsv: str):
    with open(in_tsv, "r", encoding="utf-8") as fin, open(out_tsv, "w", encoding="utf-8") as fout:
        for line in fin:
            line = line.rstrip("\n")
            if not line:
                fout.write("\n")
                continue
            cols = line.split("\t")
            if len(cols) >= 1:
                cols[0] = fix_line_path(cols[0])
            fout.write("\t".join(cols) + "\n")
    print(f"Wrote: {out_tsv}")


def main():
    parser = argparse.ArgumentParser(description="Fix COFW TSV paths to zero-padded jpg names")
    parser.add_argument("--in", dest="in_path", required=True)
    parser.add_argument("--out", dest="out_path", required=True)
    args = parser.parse_args()
    process(args.in_path, args.out_path)


if __name__ == "__main__":
    main()
