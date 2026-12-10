"""Validated, hashable configuration for relational mapping experiments."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Tuple


SCHEMA_VERSION = "equiceval-mapping-config-v2"
DEFAULT_GRAPH_CEGIS_CONFIG = (
    Path(__file__).resolve().parents[2] / "configs" / "mapping_graph_cegis_v2.json"
)
HYBRID_SCHEMA_VERSION = "equiceval-hybrid-mapping-config-v1"
DEFAULT_HYBRID_MAPPING_CONFIG = (
    Path(__file__).resolve().parents[2] / "configs" / "mapping_hybrid_llm_v2.json"
)


@dataclass(frozen=True)
class MappingConfig:
    """All settings that can change graph-guided mapping behaviour."""

    schema_version: str = SCHEMA_VERSION
    mapping_mode: str = "graph_cegis"
    graph_iterations: int = 3
    # Zero means no score-based candidate pruning.  Resource limits may stop a
    # search, but an incomplete search can only return UNKNOWN.
    max_candidates_per_variable: int = 0
    max_group_size: int = 3
    # Retained for CLI compatibility.  v2 performs no beam pruning.
    beam_width: int = 0
    max_hypotheses: int = 256
    # Retained in the serialized config for v1 CLI compatibility. It has no
    # decision role in v2; heuristic score gaps never create a verdict.
    ambiguity_margin: float = 0.0
    counterexample_feedback: bool = True
    solver_tolerance: float = 1e-5
    solver_timeout_seconds: float = 30.0

    def validate(self) -> "MappingConfig":
        if self.schema_version != SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported mapping config schema {self.schema_version!r}; "
                f"expected {SCHEMA_VERSION!r}"
            )
        if self.mapping_mode != "graph_cegis":
            raise ValueError("mapping_mode must be 'graph_cegis'")
        integer_fields = {
            "graph_iterations": self.graph_iterations,
            "max_candidates_per_variable": self.max_candidates_per_variable,
            "max_group_size": self.max_group_size,
            "beam_width": self.beam_width,
            "max_hypotheses": self.max_hypotheses,
        }
        for name, value in integer_fields.items():
            if not isinstance(value, int) or isinstance(value, bool):
                raise ValueError(f"{name} must be an integer")
        if self.graph_iterations < 0:
            raise ValueError("graph_iterations must be nonnegative")
        if self.max_candidates_per_variable < 0:
            raise ValueError("max_candidates_per_variable must be nonnegative")
        if self.max_group_size < 0:
            raise ValueError("max_group_size must be nonnegative")
        if self.beam_width < 0 or self.max_hypotheses < 1:
            raise ValueError("beam_width must be nonnegative and max_hypotheses positive")
        if not isinstance(self.counterexample_feedback, bool):
            raise ValueError("counterexample_feedback must be boolean")
        for name, value in {
            "ambiguity_margin": self.ambiguity_margin,
            "solver_tolerance": self.solver_tolerance,
            "solver_timeout_seconds": self.solver_timeout_seconds,
        }.items():
            if not isinstance(value, (int, float)) or isinstance(value, bool):
                raise ValueError(f"{name} must be numeric")
            if not isfinite(float(value)):
                raise ValueError(f"{name} must be finite")
        if self.ambiguity_margin < 0 or self.solver_tolerance < 0:
            raise ValueError("ambiguity_margin and solver_tolerance must be nonnegative")
        if self.solver_timeout_seconds <= 0:
            raise ValueError("solver_timeout_seconds must be positive")
        return self

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "MappingConfig":
        if not isinstance(payload, dict):
            raise ValueError("Mapping config must be a JSON object")
        allowed = set(cls.__dataclass_fields__)
        unknown = sorted(set(payload) - allowed)
        if unknown:
            raise ValueError(f"Unknown mapping config fields: {', '.join(unknown)}")
        return cls(**payload).validate()

    @classmethod
    def load(cls, path: Path) -> "MappingConfig":
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError as exc:
            raise ValueError(f"Mapping config does not exist: {path}") from exc
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON in mapping config {path}: {exc}") from exc
        return cls.from_dict(payload)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def digest(self) -> str:
        payload = json.dumps(
            self.to_dict(), sort_keys=True, separators=(",", ":"), ensure_ascii=False
        )
        return sha256(payload.encode("utf-8")).hexdigest()

    def with_overrides(
        self,
        *,
        max_hypotheses: Optional[int] = None,
        solver_timeout_seconds: Optional[float] = None,
        counterexample_feedback: Optional[bool] = None,
    ) -> "MappingConfig":
        updates: Dict[str, Any] = {}
        if max_hypotheses is not None:
            updates["max_hypotheses"] = max_hypotheses
        if solver_timeout_seconds is not None:
            updates["solver_timeout_seconds"] = solver_timeout_seconds
        if counterexample_feedback is not None:
            updates["counterexample_feedback"] = counterexample_feedback
        return replace(self, **updates).validate()

    def evaluator_kwargs(self) -> Dict[str, Any]:
        """Translate the public config names to evaluator constructor names."""
        return {
            "solver_tolerance": self.solver_tolerance,
            "solver_time_limit": self.solver_timeout_seconds,
            "mapping_mode": self.mapping_mode,
            "mapping_graph_iterations": self.graph_iterations,
            "mapping_max_candidates_per_variable": self.max_candidates_per_variable,
            "mapping_max_group_size": self.max_group_size,
            "mapping_beam_width": self.beam_width,
            "mapping_max_hypotheses": self.max_hypotheses,
            "mapping_ambiguity_margin": self.ambiguity_margin,
            "mapping_counterexample_feedback": self.counterexample_feedback,
        }


@dataclass(frozen=True)
class HybridProviderConfig:
    provider_id: str
    provider: str
    model_id: str
    revision: Optional[str] = None
    seed: Optional[int] = None
    disable_thinking: Optional[bool] = None
    region: Optional[str] = None
    service_tier: Optional[str] = None

    @classmethod
    def from_dict(cls, provider_id: str, payload: Mapping[str, Any]):
        if not isinstance(payload, Mapping):
            raise ValueError(
                f"Hybrid provider {provider_id} must be a JSON object"
            )
        allowed = {
            "provider", "model_id", "revision", "seed", "disable_thinking",
            "region", "service_tier",
        }
        unknown = sorted(set(payload) - allowed)
        if unknown:
            raise ValueError(
                f"Unknown fields for hybrid provider {provider_id}: {', '.join(unknown)}"
            )
        item = cls(provider_id=provider_id, **dict(payload))
        if item.provider not in {"vllm-openai-compatible", "bedrock"}:
            raise ValueError(f"Unsupported hybrid provider: {item.provider!r}")
        if not item.model_id.strip():
            raise ValueError("Hybrid provider model_id must be non-empty")
        if item.seed is not None and (
            not isinstance(item.seed, int) or isinstance(item.seed, bool) or item.seed < 0
        ):
            raise ValueError("Hybrid provider seed must be a nonnegative integer or null")
        return item


@dataclass(frozen=True)
class HybridMappingConfig:
    """Frozen provider and cache policy for the optional Hybrid evaluator."""

    schema_version: str
    mapping_mode: str
    core_config: str
    prompt_path: str
    proposal_schema_path: str
    cache_dir: str
    max_proposals_per_call: int
    temperature: float
    top_p: float
    max_output_tokens: int
    technical_retries: int
    retry_bad_content: bool
    cascade_order: Tuple[str, ...]
    providers: Mapping[str, HybridProviderConfig]

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "HybridMappingConfig":
        if not isinstance(payload, Mapping):
            raise ValueError("Hybrid mapping config must be a JSON object")
        required = {
            "schema_version", "mapping_mode", "core_config", "prompt_path",
            "proposal_schema_path", "cache_dir", "max_proposals_per_call",
            "temperature", "top_p", "max_output_tokens", "technical_retries",
            "retry_bad_content", "cascade_order", "providers",
        }
        unknown = sorted(set(payload) - required)
        missing = sorted(required - set(payload))
        if unknown or missing:
            raise ValueError(
                f"Hybrid mapping config fields invalid; missing={missing}, unknown={unknown}"
            )
        if not isinstance(payload["providers"], Mapping):
            raise ValueError("Hybrid mapping providers must be a JSON object")
        if not isinstance(payload["cascade_order"], (list, tuple)):
            raise ValueError("Hybrid mapping cascade_order must be a JSON array")
        providers = {
            name: HybridProviderConfig.from_dict(name, config)
            for name, config in payload["providers"].items()
        }
        config = cls(
            **{name: payload[name] for name in required - {"cascade_order", "providers"}},
            cascade_order=tuple(payload["cascade_order"]),
            providers=providers,
        )
        return config.validate()

    @classmethod
    def load(cls, path: Path = DEFAULT_HYBRID_MAPPING_CONFIG) -> "HybridMappingConfig":
        try:
            payload = json.loads(Path(path).read_text(encoding="utf-8"))
        except FileNotFoundError as exc:
            raise ValueError(f"Hybrid mapping config does not exist: {path}") from exc
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid hybrid mapping JSON: {exc}") from exc
        return cls.from_dict(payload)

    def validate(self) -> "HybridMappingConfig":
        if self.schema_version != HYBRID_SCHEMA_VERSION:
            raise ValueError(f"Unsupported hybrid schema: {self.schema_version!r}")
        if self.mapping_mode != "hybrid_llm":
            raise ValueError("Hybrid mapping_mode must be 'hybrid_llm'")
        if not 1 <= self.max_proposals_per_call <= 8:
            raise ValueError("max_proposals_per_call must be between 1 and 8")
        if self.temperature != 0:
            raise ValueError("Hybrid mapping temperature is frozen at 0")
        if not 0 < self.top_p <= 1:
            raise ValueError("Hybrid mapping top_p must be in (0, 1]")
        if self.max_output_tokens < 1 or self.technical_retries not in {0, 1, 2}:
            raise ValueError("Invalid token or technical retry limit")
        if self.retry_bad_content is not False:
            raise ValueError("Hybrid mapping must not retry bad model content")
        if not self.providers:
            raise ValueError("At least one hybrid mapping provider is required")
        if len(self.cascade_order) != len(set(self.cascade_order)):
            raise ValueError("cascade_order contains duplicates")
        if set(self.cascade_order) != set(self.providers):
            raise ValueError("cascade_order must name every configured provider exactly once")
        return self

    def resolve_path(self, value: str, repo_root: Path) -> Path:
        path = Path(value)
        return path if path.is_absolute() else repo_root / path

    def digest(self) -> str:
        payload = {
            **asdict(self),
            "cascade_order": list(self.cascade_order),
            "providers": {
                name: asdict(provider) for name, provider in self.providers.items()
            },
        }
        return sha256(json.dumps(
            payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False
        ).encode("utf-8")).hexdigest()
