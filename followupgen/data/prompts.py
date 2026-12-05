"""Prompt builder: inject the structured clinical record into text templates.

Generates the conditioning prompt from the Excel-derived record. Supports:
- multiple paraphrase templates (offline augmentation),
- field-group dropping (ablation / unseen-treatment zero-shot),
- optional LLM paraphrase is done offline by scripts/build_prompts.py; this
  module only builds deterministic template prompts.
"""
import random

from .clinical import is_missing

TEMPLATES = [
    (
        "A {age}-year-old {sex} patient ({race}) diagnosed with {diagnosis}, WHO grade {grade}. "
        "Genomic profile: {genomics}. Treatment history: {treatment}. "
        "Predict the follow-up brain MRI at day {target_day} after the first scan in the sequence."
    ),
    (
        "Patient: {age} years old, {sex}, {race}. Primary brain tumor: {diagnosis} (grade {grade}). "
        "Molecular markers: {genomics}. Treatments received: {treatment}. "
        "Generate the brain MRI expected at day {target_day} relative to the earliest provided scan."
    ),
    (
        "{sex} patient, {race}, age {age} at diagnosis of {diagnosis} (WHO grade {grade}). "
        "Tumor genomics: {genomics}. Clinical course: {treatment}. "
        "Target follow-up scan time: day {target_day} from the first historical scan."
    ),
]

GENOMIC_LABELS = {
    "IDH1 mutation": "IDH1", "IDH2 mutation": "IDH2", "1p/19q": "1p/19q",
    "ATRX mutation": "ATRX", "MGMT methylation": "MGMT methylation",
    "BRAF V600E mutation": "BRAF V600E", "TERT promoter mutation": "TERT promoter",
    "Chromosome 7 gain and Chromosome 10 loss": "chromosome 7 gain/10 loss",
    "H3-3A mutation": "H3-3A", "EGFR amplification": "EGFR amplification",
    "PTEN mutation": "PTEN", "CDKN2A/B deletion": "CDKN2A/B deletion",
    "TP53 alteration": "TP53", "Other mutations/alterations": "other alterations",
}


def _fmt_genomics(gen: dict) -> str:
    parts = [f"{GENOMIC_LABELS.get(k, k)}: {v}" for k, v in gen.items() if not is_missing(v)]
    return "; ".join(parts) if parts else "not available"


def _fmt_days(a, b=None):
    if is_missing(a):
        return None
    a = int(float(a))
    if b is None or is_missing(b):
        return f"day {a} after diagnosis"
    return f"days {a} to {int(float(b))} after diagnosis"


def _fmt_treatment(tr: dict) -> str:
    if not tr:
        return "not available"
    parts = []
    surg = _fmt_days(tr["surgery"].get("Number of days from Diagnosis to First surgery or procedure "))
    if surg:
        parts.append(f"surgical resection on {surg}")
    chemo = tr["chemo"]
    if not is_missing(chemo.get("Initial Chemo Therapy")) and str(chemo.get("Initial Chemo Therapy")).lower() == "yes":
        name = chemo.get("Name of Initial Chemo Therapy")
        when = _fmt_days(chemo.get("Number of days from Diagnosis to Initial Chemo Therapy Start date"),
                         chemo.get("Number of days from Diagnosis to Initial Chemo Therapy end date"))
        parts.append(f"chemotherapy{f' ({name})' if not is_missing(name) else ''}"
                     + (f" on {when}" if when else ""))
    rad = tr["radiation"]
    if not is_missing(rad.get("Radiation Therapy")) and str(rad.get("Radiation Therapy")).lower() == "yes":
        dose = rad.get("Dose")
        fr = rad.get("Number of Fractions")
        when = _fmt_days(rad.get("Number of days from Diagnosis to Radiation Therapy Start date"),
                         rad.get("Number of days from Diagnosis to Radiation Therapy end date"))
        desc = "radiation therapy"
        if not is_missing(dose):
            desc += f" {dose}"
        if not is_missing(fr):
            desc += f" in {int(float(fr))} fractions"
        parts.append(desc + (f" on {when}" if when else ""))
    for key, label in [("additional_1", "additional therapy"), ("additional_2", "second additional therapy"),
                       ("immunotherapy", "immunotherapy")]:
        g = tr[key]
        name_col = [c for c in g if c.endswith("Therapy") or c == "Immuno therapy"][0]
        name = g.get(name_col)
        if is_missing(name):
            continue
        start = [v for k, v in g.items() if "Starting" in k or "Start" in k]
        when = _fmt_days(start[0]) if start else None
        parts.append(f"{label} ({name})" + (f" starting {when}" if when else ""))
    brachy = tr["brachytherapy"]
    if not is_missing(brachy.get("Brachy therapy")):
        when = _fmt_days(brachy.get("Number of Days from Diagnosis to the day of Insertion of Brachytherapy "))
        parts.append("brachytherapy" + (f" inserted {when}" if when else ""))
    other = tr["other"]
    if not is_missing(other.get("Other Types of Therapy (LITT, more chemo, proton therapy)")):
        parts.append(f"other therapy ({other['Other Types of Therapy (LITT, more chemo, proton therapy)']})")
    return "; ".join(parts) if parts else "not available"


def build_prompt(record: dict, target_day: int, template_idx: int = 0) -> str:
    """Render one prompt from a clinical record.

    Args:
        record: output of ClinicalTable.record() (fields already group-dropped if ablating).
        target_day: rebased day of the frame to predict.
        template_idx: which paraphrase template to use.
    """
    t = TEMPLATES[template_idx % len(TEMPLATES)]
    return t.format(
        age=record.get("age", "unknown age"),
        sex=record.get("sex", "unknown sex"),
        race=record.get("race", "unknown race"),
        diagnosis=record.get("primary_diagnosis", "glioma"),
        grade=record.get("grade", "unknown"),
        genomics=_fmt_genomics(record.get("genomics", {})),
        treatment=_fmt_treatment(record.get("treatment", {})),
        target_day=target_day,
    )


def augment_prompts(record: dict, target_day: int, n_variants: int = 3, seed: int = 0) -> list:
    """Offline augmentation: N paraphrase variants per (patient, target).

    Combines the paraphrase templates with a deterministic shuffle of the
    genomic field order to diversify surface forms.
    """
    rng = random.Random(seed)
    variants = []
    for i in range(n_variants):
        rec = dict(record)
        if "genomics" in rec:
            items = list(rec["genomics"].items())
            rng.shuffle(items)
            rec["genomics"] = dict(items)
        variants.append(build_prompt(rec, target_day, template_idx=i))
    return variants
