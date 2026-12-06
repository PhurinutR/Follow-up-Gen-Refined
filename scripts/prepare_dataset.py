#!/usr/bin/env python3
"""Scan MU-Glioma-Post, join clinical data, split train/test, write manifests.

Outputs (into cfg['paths']['processed_dir']):
  manifest_train.jsonl / manifest_test.jsonl  (sequence level, with prompt variants)
  splits.json                                  (train/test/vae_only patient lists)
  missing_report.json                          (incomplete timepoints, dropped patients)

Sequence enumeration (cfg['data']['sequence_mode']):
  'grow'        - for each target t: history = tps[0..t-1]      -> (N-1) seqs/patient
  'all_windows' - for each start i < target t: history = i..t-1 -> O(N^2) seqs/patient
Days are rebased per sequence: the sequence's first frame is day 0.
"""
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from followupgen.config import config_argparser, load_config
from followupgen.data.clinical import ClinicalTable
from followupgen.data.mri_io import MODALITIES
from followupgen.data.prompts import augment_prompts


def scan_patients(data_root: str):
    """Return {pid: [sorted complete timepoints]} + list of incomplete cases."""
    patients, incomplete = {}, []
    for pid in sorted(os.listdir(data_root)):
        pdir = os.path.join(data_root, pid)
        if not os.path.isdir(pdir):
            continue
        tps = []
        for tp in sorted(os.listdir(pdir), key=lambda s: int(s.split("_")[1])):
            tp_dir = os.path.join(pdir, tp)
            if not os.path.isdir(tp_dir):
                continue
            missing = []
            for m in MODALITIES + ["mask"]:
                suffix = "tumorMask" if m == "mask" else f"brain_{m}"
                fpath = os.path.join(tp_dir, f"{pid}_{tp}_{suffix}.nii.gz")
                # A file that exists but is empty/corrupt (0 bytes) is also unusable.
                if not os.path.exists(fpath) or os.path.getsize(fpath) == 0:
                    missing.append(m)
            if missing:
                incomplete.append({"patient_id": pid, "timepoint": tp, "missing": missing})
            else:
                tps.append(tp)
        if tps:
            patients[pid] = tps
    return patients, incomplete


def enumerate_sequences(tps: list, days_abs: dict, mode: str):
    """Build sequences from sorted timepoints; days rebased to seq's first frame.

    days_abs: {timepoint: days_from_diagnosis}. Returns list of
    (timepoints_subset, rebased_days_list) with target = last element.
    """
    seqs = []
    n = len(tps)
    starts = [0] if mode == "grow" else list(range(n - 1))
    for i in starts:
        for t in range(i + 1, n):
            sub = tps[i:t + 1]
            if sub[0] not in days_abs or any(tp not in days_abs for tp in sub):
                continue
            d0 = days_abs[sub[0]]
            days = [days_abs[tp] - d0 for tp in sub]
            seqs.append((sub, days))
    return seqs


def main():
    args = config_argparser("Prepare Follow-up-Gen dataset").parse_args()
    cfg = load_config(args.config, args.override)
    dc = cfg["data"]

    patients, incomplete = scan_patients(dc["data_root"])
    clinical = ClinicalTable(dc["clinical_excel"])

    # Split: only patients with >=2 usable timepoints can form sequences.
    rng = random.Random(dc["split_seed"])
    seq_patients, vae_only = [], []
    dropped = []
    for pid, tps in patients.items():
        days_abs = clinical.mri_days(pid)
        usable = [tp for tp in tps if tp in days_abs]
        if len(tps) >= 2 and len(usable) >= 2:
            seq_patients.append(pid)
        else:
            vae_only.append(pid)
            if len(tps) >= 2:
                dropped.append({"patient_id": pid, "reason": "MRI day offsets missing in Excel"})

    seq_patients = sorted(seq_patients)
    rng.shuffle(seq_patients)
    n_test = dc["n_test_patients"]
    test_pids = sorted(seq_patients[:n_test])
    train_pids = sorted(seq_patients[n_test:] + vae_only)
    train_seq_pids = sorted(seq_patients[n_test:])

    out_dir = dc["processed_dir"]
    os.makedirs(out_dir, exist_ok=True)

    def write_manifest(path, pids):
        n_written = 0
        with open(path, "w") as f:
            for pid in pids:
                tps = [tp for tp in patients[pid] if tp in clinical.mri_days(pid)]
                days_abs = clinical.mri_days(pid)
                for sub, days in enumerate_sequences(tps, days_abs, dc["sequence_mode"]):
                    record = clinical.record(pid, drop_groups=cfg["prompts"].get("drop_groups"))
                    variants = augment_prompts(record, target_day=days[-1],
                                               n_variants=cfg["prompts"]["n_variants"],
                                               seed=hash((pid, sub[-1])) % (2 ** 31))
                    f.write(json.dumps({
                        "patient_id": pid,
                        "timepoints": sub,
                        "days": days,               # rebased: first frame = 0
                        "target_idx": len(sub) - 1,
                        "n_history": len(sub) - 1,
                        "prompt_variants": variants,
                    }) + "\n")
                    n_written += 1
        return n_written

    n_train = write_manifest(os.path.join(out_dir, "manifest_train.jsonl"), train_seq_pids)
    n_test = write_manifest(os.path.join(out_dir, "manifest_test.jsonl"), test_pids)

    with open(os.path.join(out_dir, "splits.json"), "w") as f:
        json.dump({"train": train_pids, "test": test_pids, "vae_only": sorted(vae_only)}, f, indent=2)
    with open(os.path.join(out_dir, "missing_report.json"), "w") as f:
        json.dump({"incomplete_timepoints": incomplete, "dropped_from_sequences": dropped}, f, indent=2)

    print(f"Patients: {len(patients)} total | sequence-capable: {len(seq_patients)} "
          f"| train: {len(train_pids)} (of which {len(train_seq_pids)} sequence-capable) | test: {len(test_pids)}")
    print(f"Sequences: train={n_train} test={n_test}")
    print(f"Incomplete timepoints skipped: {len(incomplete)}; patients dropped (missing days): {len(dropped)}")
    print(f"Wrote manifests to {out_dir}")


if __name__ == "__main__":
    main()
