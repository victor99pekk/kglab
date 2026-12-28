"""Load offline experiment settings for BenchmarkRunner.from_config."""

from __future__ import annotations

from dataclasses import dataclass, field
from importlib.resources import files
from pathlib import Path
from typing import Any

import yaml

from kglab._shared.stage_config import BuildConfig, ExtractionConfig, ResolutionConfig
from kglab.kg_build.extract.document_relation import DOC_RELATION_METHODS
from kglab.pipelines import PIPELINE_REGISTRY


@dataclass
class ExperimentConfig:
    """Single-pipeline settings. Python callers can also provide custom runner options."""

    name: str
    description: str = ""
    pipeline_variant: str = "baseline"
    input_paths: list[Path] = field(default_factory=list)
    output_dir: Path = Path("outputs")
    ontology_path: Path | None = None
    dataset_name: str | None = None
    dataset_params: dict[str, Any] = field(default_factory=dict)
    upload_neo4j: bool = False
    clear_neo4j: bool = False
    llm_judge: bool = False
    extraction: ExtractionConfig = field(default_factory=ExtractionConfig)
    resolution: ResolutionConfig = field(default_factory=ResolutionConfig)
    build: BuildConfig = field(default_factory=BuildConfig)
    extra: dict[str, Any] = field(default_factory=dict)

    def info(self) -> str:
        """Summarize the request without exposing adapter options or credentials."""
        lines = [
            f"Experiment: {self.name}",
            f"Description: {self.description or '(none provided)'}",
            f"Variant: {self.pipeline_variant}",
            f"Input: {self.dataset_name or ', '.join(map(str, self.input_paths))}",
            f"Output: {self.output_dir}",
        ]
        if self.ontology_path:
            lines.append(f"Ontology: {self.ontology_path}")
        if self.extraction and (
            "extraction" in self.extra or self.extraction != ExtractionConfig()
        ):
            lines.append(
                f"Extraction: {self.extraction.mode}, {self.extraction.entity_method}, "
                f"{self.extraction.relation_method}"
            )
        if self.resolution and (
            "resolution" in self.extra or self.resolution != ResolutionConfig()
        ):
            lines.append(
                f"Resolution: {self.resolution.method} (threshold={self.resolution.threshold})"
            )
        lines.append(f"Build: {self.build.method}" + (" + GraphML" if self.build.graphml else ""))
        return "\n".join(lines)

    @classmethod
    def from_yaml(cls, path: str | Path) -> ExperimentConfig:
        """Read one experiment. Resolve file paths relative to its YAML file.

        Supply either local paths or the packaged sample. The file reader checks
        the documents at execution time. For other sources, fetch them explicitly
        first and use input.paths. Omit model stages to use the local recipe.

        Example::

            name: local
            pipeline: {variant: baseline}
            input: {dataset: {name: tiny}}
            output: {dir: outputs}
        """
        path = Path(path).resolve()
        with path.open(encoding="utf-8") as handle:
            raw = _mapping(
                yaml.load(handle, Loader=_ConfigLoader),
                "experiment",
                "name",
                "description",
                "pipeline",
                "input",
                "output",
                "ontology",
                "neo4j",
                "evaluation",
            )
        name = _text(raw.get("name"), "name")
        description = raw.get("description", "")
        if not isinstance(description, str):
            raise ValueError("description must be a string")
        for key, flags in (("neo4j", ("upload", "clear")), ("evaluation", ("llm_judge",))):
            options = _mapping(raw.get(key, {}), key, *flags)
            if any(value is not False for value in options.values()):
                raise ValueError(f"{key} flags must be false. Run external services separately")

        pipeline = _mapping(
            raw.get("pipeline", {}), "pipeline", "variant", "extraction", "resolution", "build"
        )
        variant = _text(pipeline.get("variant", "baseline"), "pipeline.variant")
        if variant not in PIPELINE_REGISTRY:
            raise ValueError(
                f"Unknown pipeline variant {variant!r}. Choose from {sorted(PIPELINE_REGISTRY)}"
            )

        extraction = _extraction(pipeline.get("extraction", {}))
        resolution = _resolution(pipeline.get("resolution", {}))
        build = _mapping(pipeline.get("build", {}), "pipeline.build", "method", "graphml")
        if build.get("method", "networkx") not in ("networkx", "sqlite"):
            raise ValueError("pipeline.build.method must be networkx or sqlite")
        if not isinstance(build.get("graphml", False), bool):
            raise ValueError("pipeline.build.graphml must be a boolean")

        output = _mapping(raw.get("output", {}), "output", "dir")
        output_dir = _text(output.get("dir", "results"), "output.dir")
        ontology = _text(raw["ontology"], "ontology") if "ontology" in raw else None

        # The legacy runner treats default-valued stages as omitted. Forward
        # explicit choices even if they happen to match a dataclass default.
        explicit = {
            key: value
            for key, value in (("extraction", extraction), ("resolution", resolution))
            if pipeline.get(key)
        }
        return cls(
            name=name,
            description=description,
            pipeline_variant=variant,
            input_paths=_inputs(raw.get("input", {}), path.parent),
            output_dir=(path.parent / output_dir).resolve(),
            ontology_path=(path.parent / ontology).resolve() if ontology else None,
            extraction=extraction,
            resolution=resolution,
            build=BuildConfig.from_dict(build),
            extra=explicit,
        )


class _ConfigLoader(yaml.SafeLoader):
    """Reject duplicate keys instead of silently discarding part of a request."""

    def construct_mapping(self, node, deep=False):
        result = super().construct_mapping(node, deep=deep)
        if len(result) != len(node.value):
            raise ValueError(f"Duplicate YAML key near line {node.start_mark.line + 1}")
        return result


def _mapping(value: Any, location: str, *known: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{location} must be a mapping")
    for key in value:
        if key not in known:
            raise ValueError(f"Unknown {location} key {key!r}")
    return value


def _text(value: Any, location: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{location} must be a nonempty string")
    return value


def _inputs(value: Any, directory: Path) -> list[Path]:
    source = _mapping(value, "input", "paths", "dataset")
    if len(source) != 1:
        raise ValueError("Specify exactly one of input.paths or input.dataset")
    if "dataset" in source:
        dataset = _mapping(source["dataset"], "input.dataset", "name")
        if dataset.get("name") != "tiny":
            raise ValueError("input.dataset.name must be tiny. Use input.paths for downloaded data")
        return [Path(str(files("kglab.data") / "fixtures" / "tiny.json"))]
    paths = source["paths"]
    if not isinstance(paths, list) or not paths:
        raise ValueError("input.paths must be a nonempty list")
    return [(directory / _text(item, "input.paths entry")).resolve() for item in paths]


def _extraction(value: Any) -> ExtractionConfig:
    data = _mapping(
        value,
        "pipeline.extraction",
        "mode",
        "entity_method",
        "relation_method",
        "entity_options",
        "relation_options",
        "document_relation",
    )
    options = _mapping(data.get("entity_options", {}), "entity_options", "model_name")
    if options:
        _text(options["model_name"], "entity_options.model_name")
    _mapping(data.get("relation_options", {}), "relation_options")
    doc = _mapping(data.get("document_relation", {}), "document_relation", "methods", "enabled")
    if not isinstance(doc.get("enabled", True), bool):
        raise ValueError("document_relation.enabled must be a boolean")
    config = ExtractionConfig.from_dict(data)
    if config.mode != "composed" or config.relation_method != "ontology_rules":
        raise ValueError(
            "YAML supports composed ontology_rules extraction. Use Python for remote methods"
        )
    if config.entity_method not in ("spacy", "regex"):
        raise ValueError("entity_method must be spacy or regex")
    if config.entity_options and config.entity_method != "spacy":
        raise ValueError("entity_options.model_name requires spacy")
    for method in config.document_relation.methods:
        if method not in DOC_RELATION_METHODS or method == "composite":
            raise ValueError(f"Unknown document relation method {method!r}")
    return config


def _resolution(value: Any) -> ResolutionConfig:
    data = _mapping(value, "pipeline.resolution", "method", "threshold", "options")
    options = _mapping(data.get("options", {}), "resolution.options", "model_name")
    config = ResolutionConfig.from_dict(data)
    if config.method not in ("string", "embedding"):
        raise ValueError("resolution.method must be string or embedding")
    if options:
        _text(options["model_name"], "resolution.options.model_name")
        if config.method != "embedding":
            raise ValueError("resolution.options.model_name requires embedding")
    if type(config.threshold) not in (int, float) or not 0 <= config.threshold <= 1:
        raise ValueError("resolution.threshold must be between 0 and 1")
    return config
