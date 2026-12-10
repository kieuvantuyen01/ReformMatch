"""Generic, provenance-first LLM generation machinery for natural problems.

This module is the OptMATH60-independent core extracted from the former
``experiments/run_optmath60_generation.py``.  It is shared by Track C and any
other natural-language generation track: it plans immutable per-run artifacts,
validates them by hash without ever mutating an existing result, and executes
one plan item against an ``LLMRunner``.

The dataset argument is intentionally duck-typed: it only needs
``dataset_name``, ``path``, ``file_sha256``, ``source`` and (optionally)
``evaluation_status``, which both ``NaturalSourceDataset`` and ``TrackCDataset``
provide.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import tempfile
from typing import Any, Iterable, Sequence

from src.benchmark.llm_runner import LLMGenerationConfig, LLMRunner
from src.benchmark.output_parser import FormulationParser, ParsedFormulation
from src.prompts.strategies import PROMPT_TEMPLATES


SCHEMA_VERSION = "equiceval-natural-generation-v2"
REFERENCE_PENDING = "REFERENCE_IR_PENDING"
NATURAL_SERIALIZATION_CONTRACT = """Serialization requirements for this evaluator:
- Expand every indexed decision variable into one scalar JSON key per index combination, using the indices that appear in the problem statement.
- Instantiate every linear constraint separately; do not use summation notation or ellipses.
- Use only finite numeric coefficients and right-hand sides.
- Use null for an unbounded upper bound.
- Use == for equality constraints.
- Declare every variable referenced by the objective or constraints."""


@dataclass(frozen=True)
class PlanItem:
    problem: Any
    model: str
    prompt: str
    temperature: float
    max_output_tokens: int
    model_revision: str | None
    generation_seed: int
    top_p: float
    assignment_id: str | None
    operator_id: str | None

    @property
    def run_key(self) -> str:
        payload = "|".join(
            [
                self.problem.question_sha256,
                self.model,
                self.prompt,
                hashlib.sha256(PROMPT_TEMPLATES[self.prompt].encode("utf-8")).hexdigest(),
                format(self.temperature, ".17g"),
                str(self.max_output_tokens),
                self.model_revision or "",
                str(self.generation_seed),
                format(self.top_p, ".17g"),
                self.assignment_id or "",
                hashlib.sha256(NATURAL_SERIALIZATION_CONTRACT.encode("utf-8")).hexdigest(),
            ]
        ).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()[:16]


def build_plan(
    dataset: Any,
    statuses: Iterable[str],
    source_ids: Sequence[int] | None,
    models: Sequence[str],
    prompts: Sequence[str],
    temperature: float = 0.1,
    max_output_tokens: int = 8192,
    model_revision: str | None = None,
    generation_seed: int = 42,
    top_p: float = 0.95,
    assignment_id: str | None = None,
    operator_id: str | None = None,
) -> tuple[PlanItem, ...]:
    unknown_prompts = sorted(set(prompts) - set(PROMPT_TEMPLATES))
    if unknown_prompts:
        raise ValueError(f"Unknown prompts: {unknown_prompts}")
    if not models or any(not model.strip() for model in models):
        raise ValueError("At least one non-empty model is required")
    if not 0.0 <= temperature <= 2.0:
        raise ValueError("temperature must be between 0 and 2")
    if max_output_tokens <= 0:
        raise ValueError("max_output_tokens must be positive")
    if generation_seed < 0:
        raise ValueError("generation_seed must be non-negative")
    if not 0.0 < top_p <= 1.0:
        raise ValueError("top_p must be in (0, 1]")
    for label, value in (
        ("model_revision", model_revision),
        ("assignment_id", assignment_id),
        ("operator_id", operator_id),
    ):
        if value is not None and not value.strip():
            raise ValueError(f"{label} cannot be blank")
    problems = dataset.select(statuses=statuses, source_ids=source_ids)
    return tuple(
        PlanItem(
            problem=problem,
            model=model,
            prompt=prompt,
            temperature=temperature,
            max_output_tokens=max_output_tokens,
            model_revision=model_revision,
            generation_seed=generation_seed,
            top_p=top_p,
            assignment_id=assignment_id,
            operator_id=operator_id,
        )
        for problem in problems
        for model in models
        for prompt in prompts
    )


def shard_plan(
    plan: Sequence[PlanItem],
    shard_count: int,
    shard_index: int,
) -> tuple[PlanItem, ...]:
    """Assign whole problems, including all model/prompt runs, to one worker."""
    if shard_count <= 0:
        raise ValueError("shard_count must be positive")
    if not 0 <= shard_index < shard_count:
        raise ValueError("shard_index must be in [0, shard_count)")
    ordered_source_ids = sorted({item.problem.source_id for item in plan})
    assigned_ids = set(ordered_source_ids[shard_index::shard_count])
    return tuple(item for item in plan if item.problem.source_id in assigned_ids)


def formulation_diagnostics(
    formulation: ParsedFormulation | None,
) -> dict[str, Any]:
    if formulation is None:
        return {
            "parse_success": False,
            "structurally_valid": False,
            "variable_count": 0,
            "constraint_count": 0,
            "objective_sense": None,
            "structural_issues": ["output_not_parseable_as_required_json"],
        }

    raw = formulation._raw
    variables = raw.get("variables", {})
    objective = raw.get("objective", {})
    constraints = raw.get("constraints", [])
    issues: list[str] = []

    def finite_number(value: Any) -> bool:
        try:
            return not isinstance(value, bool) and math.isfinite(float(value))
        except (TypeError, ValueError):
            return False

    if not isinstance(variables, dict):
        issues.append("variables_not_an_object")
        variables = {}
    if not isinstance(objective, dict):
        issues.append("objective_not_an_object")
        objective = {}
    if not isinstance(constraints, list):
        issues.append("constraints_not_an_array")
        constraints = []
    if not variables:
        issues.append("no_variables_declared")
    if not constraints:
        issues.append("no_constraints_declared")

    for variable_name, specification in variables.items():
        if not isinstance(variable_name, str) or not variable_name:
            issues.append("invalid_variable_name")
        if isinstance(specification, str):
            variable_type = specification.lower()
        elif isinstance(specification, dict):
            variable_type = str(specification.get("type", "continuous")).lower()
            if "lb" in specification and not finite_number(specification["lb"]):
                issues.append(f"variable_{variable_name}_invalid_lower_bound")
            if (
                "ub" in specification
                and specification["ub"] is not None
                and not finite_number(specification["ub"])
            ):
                issues.append(f"variable_{variable_name}_invalid_upper_bound")
        else:
            issues.append(f"variable_{variable_name}_invalid_specification")
            continue
        if variable_type not in {"binary", "bin", "integer", "int", "continuous"}:
            issues.append(f"variable_{variable_name}_invalid_type")

    objective_sense = objective.get("sense")
    if objective_sense not in {"minimize", "maximize"}:
        issues.append("invalid_objective_sense")
    objective_coeffs = objective.get("coefficients", {})
    if not isinstance(objective_coeffs, dict):
        issues.append("objective_coefficients_not_an_object")
        objective_coeffs = {}
    if not objective_coeffs:
        issues.append("no_objective_coefficients")
    for variable_name, coefficient in objective_coeffs.items():
        if not finite_number(coefficient):
            issues.append(f"objective_coefficient_{variable_name}_not_finite")

    declared = set(variables)
    referenced: set[str] = set(objective_coeffs)
    for index, constraint in enumerate(constraints):
        if not isinstance(constraint, dict):
            issues.append(f"constraint_{index}_not_an_object")
            continue
        if constraint.get("sense") not in {"<=", ">=", "=", "=="}:
            issues.append(f"constraint_{index}_invalid_sense")
        if not finite_number(constraint.get("rhs")):
            issues.append(f"constraint_{index}_rhs_not_finite")
        coefficients = constraint.get("coefficients", {})
        if not isinstance(coefficients, dict):
            issues.append(f"constraint_{index}_coefficients_not_an_object")
            continue
        for variable_name, coefficient in coefficients.items():
            if not finite_number(coefficient):
                issues.append(
                    f"constraint_{index}_coefficient_{variable_name}_not_finite"
                )
        referenced.update(coefficients)

    undeclared = sorted(referenced - declared)
    if undeclared:
        issues.append("undeclared_variables:" + ",".join(undeclared))
    unused = sorted(declared - referenced)
    if unused:
        issues.append("unused_variables:" + ",".join(unused))

    try:
        formulation.variable_specs
        formulation.objective_coeffs
        formulation.constraints_for_solver()
    except (AttributeError, TypeError, ValueError) as exc:
        issues.append(f"typed_conversion_failed:{type(exc).__name__}")

    return {
        "parse_success": True,
        "structurally_valid": not issues,
        "variable_count": len(variables),
        "constraint_count": len(constraints),
        "objective_sense": objective_sense,
        "structural_issues": issues,
    }


def _slug(value: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("._-")
    return slug or "unnamed"


def result_path(output_dir: Path, item: PlanItem) -> Path:
    return (
        output_dir
        / _slug(item.problem.problem_id)
        / _slug(item.model)
        / f"{item.prompt}_{item.run_key}.json"
    )


def generation_config(item: PlanItem) -> LLMGenerationConfig:
    source_namespace = getattr(item.problem, "source_namespace", "OptMATH")
    return LLMGenerationConfig(
        model_name=item.model,
        prompt_strategy=item.prompt,
        problem_name=item.problem.problem_id,
        problem_text=item.problem.question,
        source_id=f"{source_namespace}:{item.problem.source_id}",
        extra_instructions=NATURAL_SERIALIZATION_CONTRACT,
        temperature=item.temperature,
        max_output_tokens=item.max_output_tokens,
        model_revision=item.model_revision,
        generation_seed=item.generation_seed,
        top_p=item.top_p,
    )


def validate_result_file(
    path: Path,
    item: PlanItem,
    dataset: Any,
) -> list[str]:
    """Validate provenance and hashes without changing an existing result."""
    try:
        result = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return [f"unreadable_result:{type(exc).__name__}"]

    issues: list[str] = []
    if result.get("schema_version") != SCHEMA_VERSION:
        issues.append("wrong_schema_version")
    if result.get("run_key") != item.run_key:
        issues.append("wrong_run_key")

    input_data = result.get("input", {})
    if not isinstance(input_data, dict):
        issues.append("input_not_an_object")
        input_data = {}
    expected_input = {
        "dataset_sha256": dataset.file_sha256,
        "source_revision": dataset.source.get("revision"),
        "source_sha256": dataset.source.get("sha256"),
        "problem_id": item.problem.problem_id,
        "source_id": item.problem.source_id,
        "family": item.problem.family,
        "question_sha256": item.problem.question_sha256,
        "self_containment_status": item.problem.self_containment_status,
        "reference_optimal_value": item.problem.reference_optimal_value,
    }
    for optional_key in ("pool", "base_instance_id", "reference_ir_sha256"):
        if hasattr(item.problem, optional_key):
            expected_input[optional_key] = getattr(item.problem, optional_key)
    for key, expected in expected_input.items():
        if input_data.get(key) != expected:
            issues.append(f"wrong_input_{key}")

    config = result.get("config", {})
    expected_config = {
        "model": item.model,
        "prompt": item.prompt,
        "temperature": item.temperature,
        "max_output_tokens": item.max_output_tokens,
        "model_revision": item.model_revision,
        "generation_seed": item.generation_seed,
        "top_p": item.top_p,
        "assignment_id": item.assignment_id,
        "operator_id": item.operator_id,
    }
    if not isinstance(config, dict):
        issues.append("config_not_an_object")
        config = {}
    for key, expected in expected_config.items():
        if config.get(key) != expected:
            issues.append(f"wrong_config_{key}")

    request = result.get("request", {})
    if not isinstance(request, dict):
        issues.append("request_not_an_object")
        request = {}
    message = request.get("message")
    if not isinstance(message, str):
        issues.append("request_message_missing")
    else:
        expected_message, _ = LLMRunner.build_message(generation_config(item))
        if message != expected_message:
            issues.append("request_message_does_not_match_plan")
        if request.get("request_sha256") != hashlib.sha256(
            message.encode("utf-8")
        ).hexdigest():
            issues.append("request_hash_mismatch")
    source_namespace = getattr(item.problem, "source_namespace", "OptMATH")
    expected_request_metadata = {
        "model_name": item.model,
        "prompt_strategy": item.prompt,
        "problem_name": item.problem.problem_id,
        "source_id": f"{source_namespace}:{item.problem.source_id}",
        "problem_text_source": "explicit",
        # build_message() strips surrounding whitespace before sending the
        # problem. Hash that exact request text; the raw source hash is already
        # checked separately under ``input.question_sha256``.
        "problem_text_sha256": hashlib.sha256(
            item.problem.question.strip().encode("utf-8")
        ).hexdigest(),
        "extra_instructions_sha256": hashlib.sha256(
            NATURAL_SERIALIZATION_CONTRACT.encode("utf-8")
        ).hexdigest(),
        "max_output_tokens": item.max_output_tokens,
        "model_revision": item.model_revision,
        "generation_seed": item.generation_seed,
        "top_p": item.top_p,
    }
    for key, expected in expected_request_metadata.items():
        if request.get(key) != expected:
            issues.append(f"wrong_request_{key}")
    for key in (
        "effective_request_parameters",
        "generation_seed_supported",
        "generation_seed_applied",
        "provider_region",
        "stop_reason",
    ):
        if key not in request:
            issues.append(f"missing_request_{key}")

    response = result.get("response", {})
    if not isinstance(response, dict):
        issues.append("response_not_an_object")
        response = {}
    for key in ("stop_reason", "provider_region", "request_parameters"):
        if key not in response:
            issues.append(f"missing_response_{key}")
    if request.get("effective_request_parameters") != response.get("request_parameters"):
        issues.append("effective_request_parameters_mismatch")
    seed_supported = request.get("generation_seed_supported")
    seed_applied = request.get("generation_seed_applied")
    effective = request.get("effective_request_parameters")
    if isinstance(effective, dict):
        if seed_supported is True:
            if effective.get("seed") != item.generation_seed or seed_applied is not True:
                issues.append("generation_seed_not_applied")
        elif seed_supported is False:
            if effective.get("seed") is not None or seed_applied is not False:
                issues.append("unsupported_generation_seed_recorded_as_applied")
    provider = response.get("provider")
    if provider == "vllm-openai-compatible":
        if seed_supported is not True or seed_applied is not True:
            issues.append("vllm_generation_seed_not_verified")
        if not isinstance(effective, dict) or effective.get("top_p") != item.top_p:
            issues.append("vllm_top_p_not_verified")
    if provider == "bedrock" and seed_supported is not False:
        issues.append("bedrock_seed_support_misreported")
    raw_text = response.get("raw_text")
    if not isinstance(raw_text, str):
        issues.append("raw_response_missing")
    elif response.get("raw_sha256") != hashlib.sha256(
        raw_text.encode("utf-8")
    ).hexdigest():
        issues.append("raw_response_hash_mismatch")
    if isinstance(raw_text, str):
        expected_diagnostics = formulation_diagnostics(
            FormulationParser.parse(raw_text, warn_on_failure=False)
        )
        if result.get("candidate_diagnostics") != expected_diagnostics:
            issues.append("candidate_diagnostics_mismatch")

    evaluation = result.get("evaluation", {})
    if not isinstance(evaluation, dict):
        issues.append("evaluation_not_an_object")
        evaluation = {}
    expected_evaluation_status = getattr(dataset, "evaluation_status", REFERENCE_PENDING)
    if evaluation.get("status") != expected_evaluation_status:
        issues.append("unexpected_evaluation_status")
    if evaluation.get("correctness_metrics_computed") is not False:
        issues.append("correctness_metrics_must_be_false")
    return issues


def _write_new_json(path: Path, payload: dict[str, Any]) -> None:
    """Atomically create a result without overwriting an earlier run."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    fd, temporary_name = tempfile.mkstemp(
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        # An atomic hard link fails instead of overwriting if another worker
        # completed the same deterministic run first.
        os.link(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def adopt_compatible_result(
    source_path: Path,
    source_item: PlanItem,
    target_path: Path,
    target_item: PlanItem,
    dataset: Any,
) -> str:
    """Reuse an identical earlier request while preserving its provenance.

    The source file is never modified.  A new target artifact is created only
    when every generation parameter and the exact request message are the same;
    only the assignment identifier may differ.
    """
    if not source_path.exists():
        return "missing_source"
    source_issues = validate_result_file(source_path, source_item, dataset)
    if source_issues:
        raise ValueError(
            f"Legacy result failed validation ({source_path}): "
            + ", ".join(source_issues)
        )

    comparable_source = (
        source_item.problem.source_id,
        source_item.model,
        source_item.prompt,
        source_item.temperature,
        source_item.max_output_tokens,
        source_item.model_revision,
        source_item.generation_seed,
        source_item.top_p,
        source_item.operator_id,
    )
    comparable_target = (
        target_item.problem.source_id,
        target_item.model,
        target_item.prompt,
        target_item.temperature,
        target_item.max_output_tokens,
        target_item.model_revision,
        target_item.generation_seed,
        target_item.top_p,
        target_item.operator_id,
    )
    if comparable_source != comparable_target:
        raise ValueError("Legacy and target generation parameters differ")
    source_message, _ = LLMRunner.build_message(generation_config(source_item))
    target_message, _ = LLMRunner.build_message(generation_config(target_item))
    if source_message != target_message:
        raise ValueError("Legacy and target request messages differ")

    if target_path.exists():
        target_issues = validate_result_file(target_path, target_item, dataset)
        if target_issues:
            raise ValueError(
                f"Existing target failed validation ({target_path}): "
                + ", ".join(target_issues)
            )
        return "skipped_existing"

    source_bytes = source_path.read_bytes()
    payload = json.loads(source_bytes)
    original_run_key = payload["run_key"]
    original_assignment_id = payload["config"]["assignment_id"]
    payload["run_key"] = target_item.run_key
    payload["config"]["assignment_id"] = target_item.assignment_id
    payload["execution"]["assignment_id"] = target_item.assignment_id
    payload["reuse_provenance"] = {
        "method": "identical_request_adoption_v1",
        "source_path": str(source_path),
        "source_file_sha256": hashlib.sha256(source_bytes).hexdigest(),
        "source_run_key": original_run_key,
        "source_assignment_id": original_assignment_id,
        "adopted_utc": datetime.now(timezone.utc).isoformat(),
    }
    _write_new_json(target_path, payload)
    target_issues = validate_result_file(target_path, target_item, dataset)
    if target_issues:
        raise RuntimeError(
            f"Adopted result failed validation ({target_path}): "
            + ", ".join(target_issues)
        )
    return "adopted"


def execute_item(
    item: PlanItem,
    dataset: Any,
    output_dir: Path,
    runner: LLMRunner | None = None,
) -> tuple[str, Path]:
    path = result_path(output_dir, item)
    if path.exists():
        issues = validate_result_file(path, item, dataset)
        if issues:
            raise ValueError(
                f"Existing result failed validation ({path}): {', '.join(issues)}"
            )
        return "skipped_existing", path

    runner = runner or LLMRunner()
    started_utc = datetime.now(timezone.utc).isoformat()
    config = generation_config(item)
    full_message, _ = runner.build_message(config)
    formulation, response, metadata = runner.run(config)
    raw_text = response.raw_text or ""
    completed_utc = datetime.now(timezone.utc).isoformat()
    payload = {
        "schema_version": SCHEMA_VERSION,
        "run_key": item.run_key,
        "execution": {
            "started_utc": started_utc,
            "completed_utc": completed_utc,
            "operator_id": item.operator_id,
            "assignment_id": item.assignment_id,
        },
        "input": {
            "dataset_name": dataset.dataset_name,
            "dataset_path": str(dataset.path),
            "dataset_sha256": dataset.file_sha256,
            "source_revision": dataset.source.get("revision"),
            "source_sha256": dataset.source.get("sha256"),
            "problem_id": item.problem.problem_id,
            "source_id": item.problem.source_id,
            "family": item.problem.family,
            "question_sha256": item.problem.question_sha256,
            "self_containment_status": item.problem.self_containment_status,
            "reference_optimal_value": item.problem.reference_optimal_value,
            **(
                {"pool": item.problem.pool}
                if hasattr(item.problem, "pool")
                else {}
            ),
            **(
                {"base_instance_id": item.problem.base_instance_id}
                if hasattr(item.problem, "base_instance_id")
                else {}
            ),
            **(
                {"reference_ir_sha256": item.problem.reference_ir_sha256}
                if hasattr(item.problem, "reference_ir_sha256")
                else {}
            ),
        },
        "config": {
            "model": item.model,
            "prompt": item.prompt,
            "temperature": item.temperature,
            "max_output_tokens": item.max_output_tokens,
            "model_revision": item.model_revision,
            "generation_seed": item.generation_seed,
            "top_p": item.top_p,
            "assignment_id": item.assignment_id,
            "operator_id": item.operator_id,
        },
        "request": {**metadata, "message": full_message},
        "response": {
            "provider": response.provider,
            "model_name": response.model_name,
            "latency_s": response.latency_s,
            "input_tokens": response.input_tokens,
            "output_tokens": response.output_tokens,
            "stop_reason": response.stop_reason,
            "provider_region": response.provider_region,
            "request_parameters": response.request_parameters,
            "raw_sha256": hashlib.sha256(raw_text.encode("utf-8")).hexdigest(),
            "raw_text": raw_text,
        },
        "candidate_diagnostics": formulation_diagnostics(formulation),
        "evaluation": {
            "status": getattr(dataset, "evaluation_status", REFERENCE_PENDING),
            "correctness_metrics_computed": False,
            "reason": (
                "Generation artifacts are immutable inputs to a separate "
                "evaluation stage; no correctness metric is computed here."
            ),
        },
    }
    try:
        _write_new_json(path, payload)
    except FileExistsError:
        issues = validate_result_file(path, item, dataset)
        if issues:
            raise ValueError(
                f"Concurrent result failed validation ({path}): {', '.join(issues)}"
            )
        return "skipped_existing", path
    return "written", path


def _is_network_model(model: str) -> bool:
    name = model.lower()
    if "mock" in name:
        return False
    if (
        name.startswith("vllm:")
        or "bedrock" in name
        or "gemini" in name
        or "gpt" in name
    ):
        return True
    return False  # Default runner route is local Ollama.
