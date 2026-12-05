"""Clinical Excel reader: parses MU-Glioma-Post clinical data + data dictionary.

The 'MU Glioma Post' sheet holds one row per patient (74 columns: demographics,
diagnosis, genomic markers, treatment fields with diagnosis-relative day
offsets, and MRI timepoint day offsets). The 'Data Dictionary' sheet defines
the codings. This module turns each row into a structured record used for
prompt building and day rebasing (frame t -> days_t - days_0).
"""
import math
import os

import pandas as pd

# Codings resolved from the 'Data Dictionary' sheet.
BINARY_YN = {0: "no", 1: "yes", "0": "no", "1": "yes"}
MUTATION = {0: "negative", 1: "positive", 2: "unknown", "0": "negative", "1": "positive", "2": "unknown"}
# Per-field codings from the 'Data Dictionary' sheet (fields with >3 codes).
FIELD_CODINGS = {
    "1p/19q": {
        0: "no co-deletion", 1: "co-deletion", 2: "19q deletion", 3: "19q duplication or trisomy",
        4: "19q duplication", 5: "gain of 19", 6: "1p deletion", 7: "tetraploid",
        8: "19q trisomy", 9: "abnormal karyotype", 10: "unknown",
    },
    "ATRX mutation": {0: "negative", 1: "positive", 2: "mosaic", 3: "possible mosaicism", 4: "unknown"},
    "MGMT methylation": {0: "unmethylated", 1: "methylated", 2: "indeterminate", 3: "unable to assess", 4: "unknown"},
    "BRAF V600E mutation": {0: "negative", 1: "positive", 2: "unknown"},
    "TERT promoter mutation": {0: "negative", 1: "positive", 2: "unknown"},
    "Chromosome 7 gain and Chromosome 10 loss": {0: "negative", 1: "positive", 2: "unknown"},
    "H3-3A mutation": {0: "negative", 1: "positive", 2: "unknown"},
    "EGFR amplification": {0: "negative", 1: "positive", 2: "unknown"},
    "PTEN mutation": {0: "negative", 1: "positive", 2: "unknown"},
    "CDKN2A/B deletion": {0: "negative", 1: "positive", 2: "unknown"},
    "TP53 alteration": {0: "negative", 1: "positive", 2: "unknown"},
    "IDH1 mutation": MUTATION,
    "IDH2 mutation": MUTATION,
}

DEMOGRAPHIC_FIELDS = ["Sex at Birth", "Race", "Age at diagnosis"]
DIAGNOSIS_FIELDS = ["Primary Diagnosis", "Grade of Primary Brain Tumor"]
GENOMIC_FIELDS = [
    "IDH1 mutation", "IDH2 mutation", "1p/19q", "ATRX mutation", "MGMT methylation",
    "BRAF V600E mutation", "TERT promoter mutation",
    "Chromosome 7 gain and Chromosome 10 loss", "H3-3A mutation", "EGFR amplification",
    "PTEN mutation", "CDKN2A/B deletion", "TP53 alteration", "Other mutations/alterations",
]
TREATMENT_GROUPS = {
    "surgery": ["Number of days from Diagnosis to First surgery or procedure "],
    "chemo": [
        "Initial Chemo Therapy", "Name of Initial Chemo Therapy",
        "Number of days from Diagnosis to Initial Chemo Therapy Start date",
        "Number of days from Diagnosis to Initial Chemo Therapy end date",
    ],
    "radiation": [
        "Radiation Therapy", "Number of days from Diagnosis to Radiation Therapy Start date",
        "Number of days from Diagnosis to Radiation Therapy end date", "Dose", "Number of Fractions",
    ],
    "additional_1": [
        "Additional Therapy", "Cycle length of Additional Therapy (q days)",
        "Number of Days from Diagnosis to Starting Additional Therapy ",
        "Number of Days from Diagnosis to Complete Additional Therapy ",
        "Number of Cycles of Additional Therapy",
    ],
    "additional_2": [
        "2nd_Additional Therapy", "Cycle length of 2nd_Additional Therapy (q days)",
        "Number of Days from Diagnosis to Starting 2nd_Additional Therapy ",
        "Number of Days from Dagnosis to Complete 2nd_Additional Therapy ",
        "Number of Cycles of 2nd_Additional Therapy",
    ],
    "immunotherapy": [
        "Immuno therapy", "Cycle length of Immunotherapy (q days)",
        "Number of Days from Diagnosis to Start Immunotherapy ",
        "Number of Days from Diagnosis to Complete Immunotherapy ",
        "Number of Cycles of Immunotherapy",
    ],
    "brachytherapy": ["Brachy therapy", "Number of Days from Diagnosis to the day of Insertion of Brachytherapy "],
    "other": [
        "Other Types of Therapy (LITT, more chemo, proton therapy)",
        "Number of Days from Diagnosis to Start Other Additional Therapy ",
        "Number of Days from Diagnosis to Complete Other Additional Therapy ",
    ],
}
MRI_DAY_COLUMNS = [
    "Number of Days from Diagnosis to 1st MRI (Timepoint_1) ",
    "Number of Days from Diagnosis to 2nd MRI (Timepoint_2) ",
    "Number of Days from Diagnosis to 3rd MRI (Timepoint_3) ",
    "Number of Days from Diagnosis to 4th MRI (Timepoint_4) ",
    "Number of Days from Diagnosis to 5th MRI (Timepoint_5) ",
    "Number of Days from Diagnosis to 6th MRI (Timepoint_6) ",
]

FIELD_GROUPS = {
    "demographics": DEMOGRAPHIC_FIELDS,
    "diagnosis": DIAGNOSIS_FIELDS,
    "genomics": GENOMIC_FIELDS,
    "treatment": [f for fields in TREATMENT_GROUPS.values() for f in fields],
}


def is_missing(v) -> bool:
    if v is None:
        return True
    if isinstance(v, float) and math.isnan(v):
        return True
    if isinstance(v, str) and v.strip() in ("", "NA", "N/A", "Unknown", "unknown", "-"):
        return True
    return False


def _to_int_day(v):
    if is_missing(v):
        return None
    try:
        return int(float(v))
    except (ValueError, TypeError):
        return None


class ClinicalTable:
    def __init__(self, excel_path: str):
        df = pd.read_excel(excel_path, sheet_name="MU Glioma Post")
        df.columns = [str(c) for c in df.columns]
        self.df = df.set_index("Patient_ID")
        # Support both exact and stripped column names (the sheet has trailing spaces).
        self._col = {}
        stripped = {c.strip(): c for c in self.df.columns}
        for want in (DEMOGRAPHIC_FIELDS + DIAGNOSIS_FIELDS + GENOMIC_FIELDS
                     + FIELD_GROUPS["treatment"] + MRI_DAY_COLUMNS):
            self._col[want] = self.df.columns.get_loc(stripped[want.strip()]) if want.strip() in stripped else None

    def patient_ids(self):
        return list(self.df.index)

    def get(self, pid: str, field: str):
        """Raw cell value; column lookup tolerant to trailing spaces."""
        if pid not in self.df.index:
            return None
        cols = {c.strip(): c for c in self.df.columns}
        col = cols.get(field.strip())
        if col is None:
            return None
        v = self.df.loc[pid, col]
        return None if is_missing(v) else v

    def mri_days(self, pid: str) -> dict:
        """{timepoint_label: days_from_diagnosis} for available entries.

        Keys are like 'Timepoint_1'. Missing/NA entries are omitted.
        """
        out = {}
        for i, col in enumerate(MRI_DAY_COLUMNS, start=1):
            v = _to_int_day(self.get(pid, col))
            if v is not None:
                out[f"Timepoint_{i}"] = v
        return out

    def rebased_days(self, pid: str, present_timepoints: list) -> dict:
        """Rebase MRI days so the earliest available timepoint is day 0.

        Args:
            present_timepoints: sorted list like ['Timepoint_1','Timepoint_2',...].
        Returns:
            {timepoint_label: rebased_days} or None if days are unavailable.
        """
        days = self.mri_days(pid)
        if not present_timepoints:
            return None
        if present_timepoints[0] not in days:
            return None
        d0 = days[present_timepoints[0]]
        return {tp: days[tp] - d0 for tp in present_timepoints if tp in days}

    def record(self, pid: str, drop_groups: list = None) -> dict:
        """Structured clinical record with codings resolved.

        Args:
            drop_groups: subset of ['demographics','diagnosis','genomics','treatment']
                to mask out (ablation / unseen-treatment zero-shot tests).
        """
        drop_groups = set(drop_groups or [])
        rec = {"patient_id": pid}
        if "demographics" not in drop_groups:
            rec["sex"] = self.get(pid, "Sex at Birth")
            rec["race"] = self.get(pid, "Race")
            rec["age"] = _to_int_day(self.get(pid, "Age at diagnosis"))
        if "diagnosis" not in drop_groups:
            rec["primary_diagnosis"] = self.get(pid, "Primary Diagnosis")
            g = self.get(pid, "Grade of Primary Brain Tumor")
            rec["grade"] = _to_int_day(g)
        if "genomics" not in drop_groups:
            gen = {}
            for f in GENOMIC_FIELDS:
                v = self.get(pid, f)
                if v is None:
                    continue
                if f == "Other mutations/alterations":
                    gen[f] = str(v)
                else:
                    iv = _to_int_day(v)
                    gen[f] = FIELD_CODINGS.get(f, {}).get(iv, str(v))
            rec["genomics"] = gen
        if "treatment" not in drop_groups:
            rec["treatment"] = {g: {f: self.get(pid, f) for f in fields} for g, fields in TREATMENT_GROUPS.items()}
        return rec
