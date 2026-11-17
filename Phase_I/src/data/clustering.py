"""
PYROS Perceptual Hash Clustering and Leak-Free Data Splitting Module.

Performs exhaustive 64-bit DCT perceptual hash clustering (Hamming distance <= 4)
and stratified group allocation across D-Fire image manifests.
Guarantees 0% cross-split leakage at Hamming distance <= 4.
"""

import json
from pathlib import Path
from typing import Dict, Tuple, Any
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image


def load_and_pool_manifests(splits_dir: Path, data_dir: Path) -> pd.DataFrame:
    """Pool all raw split manifests and sanitize relative file paths."""
    dfs = []
    for split_name in ['train', 'val', 'test']:
        csv_path = splits_dir / f"{split_name}.csv"
        if not csv_path.exists():
            raise FileNotFoundError(f"Manifest not found: {csv_path}")
        df_split = pd.read_csv(csv_path)
        if 'original_split' not in df_split.columns:
            if 'image_path' in df_split.columns:
                df_split['original_split'] = df_split['image_path'].apply(
                    lambda p: str(p).replace('\\', '/').split('/')[0]
                )
            else:
                df_split['original_split'] = split_name
        dfs.append(df_split)

    pooled_df = pd.concat(dfs, ignore_index=True)

    def normalize_rel_path(path_str: str) -> str:
        s = str(path_str).replace('\\', '/')
        if '/data/' in s:
            return s.split('/data/', 1)[1]
        elif s.startswith('data/'):
            return s[5:]
        return s

    pooled_df['image_path'] = pooled_df['image_path'].apply(normalize_rel_path)
    pooled_df['label_path'] = pooled_df['label_path'].apply(normalize_rel_path)
    return pooled_df


def cluster_by_phash(df: pd.DataFrame, threshold: int = 4) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Cluster images using 64-bit pHash and exact vectorized Hamming distance <= threshold.
    Uses Union-Find to form transitive connected components.
    """
    unique_hashes = df['phash'].unique()
    num_unique = len(unique_hashes)
    int_hashes = np.array([int(h, 16) for h in unique_hashes], dtype=np.uint64)

    parent = list(range(num_unique))

    def find(i: int) -> int:
        path = []
        while parent[i] != i:
            path.append(i)
            i = parent[i]
        for node in path:
            parent[node] = i
        return i

    def union(i: int, j: int):
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[rj] = ri

    chunk_size = 1000
    total_edges = 0
    for start in range(0, num_unique, chunk_size):
        end = min(start + chunk_size, num_unique)
        chunk = int_hashes[start:end]
        dist = np.bitwise_count(np.bitwise_xor(chunk[:, None], int_hashes[None, :]))
        for i_local in range(end - start):
            i_global = start + i_local
            matches = np.where(dist[i_local, i_global + 1:] <= threshold)[0] + (i_global + 1)
            for j in matches:
                union(i_global, j)
                total_edges += 1

    root_to_cluster = {}
    cluster_ids = []
    for i in range(num_unique):
        r = find(i)
        if r not in root_to_cluster:
            root_to_cluster[r] = len(root_to_cluster)
        cluster_ids.append(root_to_cluster[r])

    hash_to_cluster_map = {h: cluster_ids[i] for i, h in enumerate(unique_hashes)}
    df['cluster_id'] = df['phash'].map(hash_to_cluster_map)

    stats = {
        "num_images": len(df),
        "num_unique_hashes": num_unique,
        "num_clusters": len(root_to_cluster),
        "total_edges": total_edges,
        "single_image_clusters": int((df['cluster_id'].value_counts() == 1).sum()),
        "largest_cluster_size": int(df['cluster_id'].value_counts().max())
    }
    return df, stats


def stratified_group_split(
    df: pd.DataFrame,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42
) -> pd.DataFrame:
    """
    Split dataset by whole clusters into train/val/test partitions,
    stratifying closely by image category.
    """
    categories = ['neither', 'smoke_only', 'fire_only', 'both']
    cluster_cat = df.groupby(['cluster_id', 'category']).size().unstack(fill_value=0)
    for c in categories:
        if c not in cluster_cat.columns:
            cluster_cat[c] = 0
    cluster_cat = cluster_cat[categories]
    cluster_cat['total'] = cluster_cat.sum(axis=1)

    total_images = len(df)
    target_props = {'train': train_ratio, 'val': val_ratio, 'test': test_ratio}
    target_totals = {s: target_props[s] * total_images for s in ['train', 'val', 'test']}

    global_cat_counts = df['category'].value_counts()
    target_cat_counts = {
        s: {c: target_props[s] * global_cat_counts[c] for c in categories}
        for s in ['train', 'val', 'test']
    }

    # Deterministic tie-breaker
    rng = np.random.RandomState(seed)
    noise = rng.rand(len(cluster_cat)) * 1e-4
    cluster_cat['sort_key'] = cluster_cat['total'] + noise
    sorted_clusters = cluster_cat.sort_values(by='sort_key', ascending=False)

    split_counts = {s: {c: 0 for c in categories} for s in ['train', 'val', 'test']}
    split_totals = {s: 0 for s in ['train', 'val', 'test']}
    cluster_assignment = {}

    for cid, row in sorted_clusters.iterrows():
        c_counts = {c: row[c] for c in categories}
        c_tot = row['total']

        best_split = None
        best_metric = float('inf')

        for s in ['train', 'val', 'test']:
            new_tot = split_totals[s] + c_tot
            fill_ratio = new_tot / target_totals[s]

            cat_ratios = []
            for c in categories:
                if c_counts[c] > 0:
                    new_c = split_counts[s][c] + c_counts[c]
                    cat_ratios.append(new_c / target_cat_counts[s][c])
            mean_cat_ratio = np.mean(cat_ratios) if cat_ratios else fill_ratio

            metric = fill_ratio * 0.4 + mean_cat_ratio * 0.6
            if metric < best_metric:
                best_metric = metric
                best_split = s

        cluster_assignment[cid] = best_split
        split_totals[best_split] += c_tot
        for c in categories:
            split_counts[best_split][c] += c_counts[c]

    df['split'] = df['cluster_id'].map(cluster_assignment)
    return df


def audit_cross_split_leakage(df: pd.DataFrame, split_col: str) -> Dict[str, Any]:
    """Exhaustively verify cross-split overlap at Hamming distance 0 and <= 4."""
    splits = ['train', 'val', 'test']
    pairs = [('train', 'val'), ('train', 'test'), ('val', 'test')]
    results = {}

    split_dfs = {s: df[df[split_col] == s] for s in splits}
    split_unique_hashes = {s: split_dfs[s]['phash'].unique() for s in splits}
    split_int_hashes = {
        s: np.array([int(h, 16) for h in split_unique_hashes[s]], dtype=np.uint64)
        for s in splits
    }

    for s1, s2 in pairs:
        pair_key = f"{s1}_vs_{s2}"
        h1_set = set(split_unique_hashes[s1])
        h2_set = set(split_unique_hashes[s2])

        exact_shared = h1_set.intersection(h2_set)
        s1_imgs_exact = split_dfs[s1]['phash'].isin(exact_shared).sum()
        s2_imgs_exact = split_dfs[s2]['phash'].isin(exact_shared).sum()

        a = split_int_hashes[s1]
        b = split_int_hashes[s2]

        matched_h1_idx = set()
        matched_h2_idx = set()
        total_pair_matches_h4 = 0

        chunk_size = 1000
        for start in range(0, len(a), chunk_size):
            end = min(start + chunk_size, len(a))
            chunk = a[start:end]
            dist = np.bitwise_count(np.bitwise_xor(chunk[:, None], b[None, :]))
            m_i, m_j = np.where(dist <= 4)
            for i, j in zip(m_i, m_j):
                matched_h1_idx.add(start + i)
                matched_h2_idx.add(j)
            total_pair_matches_h4 += len(m_i)

        near_h1 = {split_unique_hashes[s1][i] for i in matched_h1_idx}
        near_h2 = {split_unique_hashes[s2][j] for j in matched_h2_idx}

        s1_imgs_near = split_dfs[s1]['phash'].isin(near_h1).sum()
        s2_imgs_near = split_dfs[s2]['phash'].isin(near_h2).sum()

        results[pair_key] = {
            "hamming_0": {
                "unique_hashes_shared": int(len(exact_shared)),
                f"images_in_{s1}": int(s1_imgs_exact),
                f"images_in_{s2}": int(s2_imgs_exact),
                "total_images_affected": int(s1_imgs_exact + s2_imgs_exact)
            },
            "hamming_le_4": {
                f"unique_hashes_{s1}_with_match": int(len(matched_h1_idx)),
                f"unique_hashes_{s2}_with_match": int(len(matched_h2_idx)),
                f"images_in_{s1}": int(s1_imgs_near),
                f"images_in_{s2}": int(s2_imgs_near),
                "total_images_affected": int(s1_imgs_near + s2_imgs_near),
                "total_cross_split_pairs_le_4": int(total_pair_matches_h4)
            }
        }
    return results


def run_full_pipeline(
    splits_dir: Path = Path("Phase_I/splits"),
    data_dir: Path = Path("data"),
    results_dir: Path = Path("Phase_I/results"),
    seed: int = 42,
    threshold: int = 4
):
    """Execute complete leak-free clustering and split generation."""
    print("[PYROS] Loading and pooling manifests...")
    df = load_and_pool_manifests(splits_dir, data_dir)

    print(f"[PYROS] Running exact pHash clustering (threshold <= {threshold})...")
    df, stats = cluster_by_phash(df, threshold=threshold)

    print("[PYROS] Performing stratified group split (70/15/15)...")
    df = stratified_group_split(df, seed=seed)

    print("[PYROS] Saving new split manifests...")
    for s in ['train', 'val', 'test']:
        split_df = df[df['split'] == s].copy()
        split_df.to_csv(splits_dir / f"{s}.csv", index=False)

    print("[PYROS] Auditing leakage before and after...")
    before_leak = audit_cross_split_leakage(df, 'original_split')
    after_leak = audit_cross_split_leakage(df, 'split')

    leak_report = {
        "description": "Exhaustive perceptual hash (pHash 64-bit) leakage audit before and after cluster-based deduplicated splitting at Hamming distance threshold <= 4.",
        "parameters": {
            "phash_hamming_threshold": threshold,
            "seed": seed,
            "total_images": len(df),
            "unique_phashes": stats["num_unique_hashes"],
            "total_clusters": stats["num_clusters"]
        },
        "before_original_split": before_leak,
        "after_cluster_split": after_leak
    }

    results_dir.mkdir(parents=True, exist_ok=True)
    with open(results_dir / "leakage_report.json", "w") as f:
        json.dump(leak_report, f, indent=2)

    print("[PYROS] Task 1 pipeline completed successfully.")
    return df, leak_report


if __name__ == '__main__':
    run_full_pipeline()

