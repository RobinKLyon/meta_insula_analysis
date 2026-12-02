"""Task definitions shared by epoch extraction and group analysis."""

import json
from pathlib import Path
import re


TASKS = Path(__file__).resolve().parents[1] / "task_configs"
SAFE_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]*\Z")


def event_value(value):
    """Normalize integer codes, including values promoted to floats by pandas."""
    text = str(value).strip()
    match = re.fullmatch(r"([+-]?\d+)(?:\.0+)?", text)
    return str(int(match[1])) if match else text


def event_mapping(definition):
    return {event_value(value): int(code) for code, outcome in definition["events"]["outcomes"].items()
            for value in outcome["values"]}


def outcome_labels(definition):
    return {int(code): outcome["label"] for code, outcome in definition["events"]["outcomes"].items()}


def require_contrasts(names, contrasts, section):
    if (not isinstance(names, list) or any(not isinstance(name, str) for name in names)
            or len(set(names)) != len(names) or set(names) - contrasts.keys()):
        raise ValueError(f"{section}.contrasts must list distinct contrast IDs declared in the task JSON")


def load_task(config, yaml_path):
    task = config.setdefault("task", "PBLT")
    if not isinstance(task, str) or not re.fullmatch(r"[A-Za-z0-9]+", task):
        raise ValueError("task must be an alphanumeric BIDS task label")
    task_path = config.get("task_config")
    source = (yaml_path.parent / task_path).resolve() if task_path else TASKS / f"{task.lower()}.json"
    definition = json.loads(source.read_text(encoding="utf-8-sig"))
    if definition["task"].casefold() != task.casefold():
        raise ValueError(f"Task {task!r} in {yaml_path} does not match {source}")

    events = definition["events"]
    if not isinstance(events.get("column"), str) or not events["column"].strip():
        raise ValueError(f"Set events.column in {source}")
    outcomes = outcome_labels(definition)
    values = [event_value(value) for item in events["outcomes"].values() for value in item["values"]]
    reserved_labels = {"method", "region", "selected_sites", "tested_sites", "patients", "unique_trials", "observations"}
    if (len(outcomes) < 2 or len(outcomes) != len(events["outcomes"]) or len(set(outcomes.values())) != len(outcomes)
            or any(not isinstance(label, str) or not label.strip() or label in reserved_labels for label in outcomes.values())
            or any(not item["values"] for item in events["outcomes"].values()) or len(set(values)) != len(values)):
        raise ValueError(f"Use distinct outcome IDs, labels and non-overlapping event values in {source}")

    contrasts = definition["contrasts"]
    if not contrasts:
        raise ValueError(f"Define at least one contrast in {source}")
    for name, spec in contrasts.items():
        for field in (name, spec.setdefault("response_key", name), spec.setdefault("figure", name),
                      spec.setdefault("electrode_export", spec["figure"]), spec.setdefault("model_name", spec["figure"])):
            if not isinstance(field, str) or not SAFE_NAME.fullmatch(field):
                raise ValueError(f"Invalid contrast ID or output name {field!r} in {source}")
        pair = spec["outcomes"]
        if len(pair) != 2 or pair[0] == pair[1] or set(pair) - outcomes.keys():
            raise ValueError(f"Contrast {name!r} needs two distinct declared outcomes in {source}")
        spec.setdefault("label", f"{outcomes[pair[0]]} vs {outcomes[pair[1]]}")
        order = spec.setdefault("model_outcomes", pair[::-1])
        if sorted(order) != sorted(pair):
            raise ValueError(f"model_outcomes for {name!r} must use the same two outcomes")
        spec.setdefault("model_label", spec["label"])
    for field in ("response_key", "figure", "electrode_export", "model_name"):
        if len({spec[field] for spec in contrasts.values()}) != len(contrasts):
            raise ValueError(f"Use distinct {field} values for the contrasts in {source}")

    definition.setdefault("response_directory", "responses")
    if not SAFE_NAME.fullmatch(definition["response_directory"]):
        raise ValueError(f"Invalid response_directory in {source}")
    if categories := definition.get("response_categories"):
        require_contrasts([categories[key] for key in ("gain", "loss", "overall")], contrasts, "response_categories")
        if categories["trace_reference"] not in outcomes:
            raise ValueError(f"Unknown response_categories.trace_reference in {source}")
        codes = [contrasts[categories[key]]["outcomes"][0] for key in ("gain", "loss")]
        labels = categories.setdefault("trace_labels", [outcomes[code] for code in codes])
        if len(labels) != 2 or len(set(labels)) != 2 or len(set(codes)) != 2:
            raise ValueError(f"Response-category traces require two distinct events and labels in {source}")
    if definition.get("map_contrast") is not None:
        require_contrasts([definition["map_contrast"]], contrasts, "map_contrast")

    if "tfr_analysis" in config:
        settings = config["tfr_analysis"]
        settings.setdefault("contrasts", definition.get("tfr_contrasts", list(contrasts)))
        require_contrasts(settings["contrasts"], contrasts, "tfr_analysis")
    defaults = {"barplots": {"enabled": True}, "models": {"per_band": True, "all_bands": False}}
    for section in defaults:
        if section in config:
            config[section] = {"contrasts": list(contrasts), "measures": "all", **defaults[section],
                               **definition.get(section, {}), **config[section]}
            require_contrasts(config[section]["contrasts"], contrasts, section)
    config["task_config"], config["task_definition"] = str(source), definition


def requested_measures(selection, available, section):
    measures = list(available) if selection == "all" else selection
    if not isinstance(measures, list) or not measures or len(set(measures)) != len(measures):
        raise ValueError(f"{section} needs a non-empty list of distinct measures, or 'all'")
    if missing := set(measures) - set(available):
        raise ValueError(f"{section} requires unavailable intermediate measures: {sorted(missing)}")
    return measures
