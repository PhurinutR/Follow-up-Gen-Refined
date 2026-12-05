"""Config loading: YAML base config + dot-key CLI overrides.

Every component switch (MLLM on/off, RoPE time mode, loss weights, GRPO ...)
lives in the config so ablations are pure config swaps from the same base
checkpoint.
"""
import argparse
import copy
import os

import yaml

DEFAULT_CONFIG = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "configs", "base.yaml"
)


def _set_by_dot(cfg: dict, dot_key: str, value):
    keys = dot_key.split(".")
    node = cfg
    for k in keys[:-1]:
        if k not in node or not isinstance(node[k], dict):
            node[k] = {}
        node = node[k]
    node[keys[-1]] = value


def _coerce(v: str):
    for cast in (int, float):
        try:
            return cast(v)
        except ValueError:
            pass
    if v.lower() in ("true", "false"):
        return v.lower() == "true"
    if v.lower() in ("none", "null"):
        return None
    return v


def _deep_merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in over.items():
        if k in out and isinstance(out[k], dict) and isinstance(v, dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_config(path: str = None, overrides: list = None) -> dict:
    """Load a YAML config and apply `key=value` dot-key overrides.

    Configs support `_base_: path/to/base.yaml` inheritance (deep-merged).
    """
    path = path or DEFAULT_CONFIG
    with open(path) as f:
        cfg = yaml.safe_load(f)
    cfg = cfg or {}
    if "_base_" in cfg:
        base_path = cfg.pop("_base_")
        if not os.path.isabs(base_path):
            base_path = os.path.join(os.path.dirname(path), base_path)
        cfg = _deep_merge(load_config(base_path), cfg)
    for item in overrides or []:
        k, _, v = item.partition("=")
        _set_by_dot(cfg, k, _coerce(v))
    return cfg


def config_argparser(description: str = "") -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--config", type=str, default=DEFAULT_CONFIG, help="YAML config path")
    p.add_argument(
        "--override",
        action="append",
        default=[],
        help="Dot-key overrides, e.g. --override text_encoder.mode=clip",
    )
    return p
