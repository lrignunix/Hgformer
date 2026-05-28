from pathlib import Path
import argparse
import random

def make_dataset(name, n_users, n_items, degree, out_root="dataset", seed=0):
    random.seed(seed)

    out_dir = Path(out_root) / name
    out_dir.mkdir(parents=True, exist_ok=True)

    inter_path = out_dir / f"{name}.inter"

    with inter_path.open("w") as f:
        f.write("user_id:token\titem_id:token\trating:float\n")

        # cyclic construction: 每个 user 连 degree 个 item
        # 如果 n_users 和 n_items 同量级，item 侧也会比较均匀
        for u in range(n_users):
            for j in range(degree):
                i = (u * degree + j) % n_items
                f.write(f"u{u}\ti{i}\t5.0\n")

    print(f"wrote {inter_path}")
    print(f"users={n_users}, items={n_items}, interactions={n_users * degree}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    parser.add_argument("--n_users", type=int, required=True)
    parser.add_argument("--n_items", type=int, required=True)
    parser.add_argument("--degree", type=int, default=20)
    parser.add_argument("--out_root", default="dataset")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    make_dataset(
        name=args.name,
        n_users=args.n_users,
        n_items=args.n_items,
        degree=args.degree,
        out_root=args.out_root,
        seed=args.seed,
    )

