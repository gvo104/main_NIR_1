"""Resource accounting for completed requests and recorded transport failures."""

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class RequestUsage:
    input_tokens: int | None = None
    output_tokens: int | None = None
    reasoning_tokens: int | None = None
    request_seconds: float | None = None
    cost_rub: float | None = None

    @classmethod
    def from_record(cls, record):
        values = {name: record.get(name) for name in cls.__dataclass_fields__}
        for name, value in values.items():
            if value is None:
                continue
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value < 0
            ):
                raise ValueError(f"invalid request resource: {name}")
            if name.endswith("_tokens") and not isinstance(value, int):
                raise ValueError(f"token usage must be an integer: {name}")
        return cls(**values)


def summarize_usage(requests):
    requests = tuple(requests)
    result = {"requests": len(requests)}
    for name in RequestUsage.__dataclass_fields__:
        known = [getattr(r, name) for r in requests if getattr(r, name) is not None]
        total = math.fsum(known) if name == "cost_rub" else sum(known)
        result[f"known_{name}"] = total
        result[f"{name}_coverage"] = len(known)
        result[name] = total if len(known) == len(requests) else None
    # Reasoning is a subset of output_tokens, never an additional charge.
    result["total_tokens"] = (
        result["input_tokens"] + result["output_tokens"]
        if result["input_tokens"] is not None and result["output_tokens"] is not None
        else None
    )
    result["cost_usd"] = None
    return result


def resource_groups(planning, generation):
    planning, generation = tuple(planning), tuple(generation)
    return {
        "planning": summarize_usage(planning),
        "generation": summarize_usage(generation),
        "total": summarize_usage(planning + generation),
    }
