from __future__ import annotations

import os

import pytest

from nir_stage0.llm_client import create_openai_client
from nir_stage1.prepare import ROOT, load_verified_dataset
from nir_stage2.config import load_stage2_config
from nir_stage2.generator import generate_candidate
from nir_stage2.prompts import build_data_overview, build_prompt

pytestmark = pytest.mark.live_llm


def test_live_qwen_generates_one_parseable_candidate():
    if os.environ.get("RUN_LIVE_LLM") != "1":
        pytest.skip("set RUN_LIVE_LLM=1 and enable VPN for live checks")
    config = load_stage2_config(
        env_file=os.environ.get("NIR_ENV_FILE", "../.env"),
        settings_file=os.environ.get("NIR_SETTINGS_FILE", "config/stage2.toml"),
        repo_root=ROOT,
    )
    baseline = (ROOT / "scripts/stage1/baseline.py").read_text(encoding="utf-8")
    data_overview = build_data_overview(load_verified_dataset())
    prompt = build_prompt(
        profile=config.prompt.profile,
        operator="improve",
        parent_code=baseline,
        sample_id="live-smoke",
        data_overview=data_overview,
        parent_validation={
            "mae": 6332.714285714285,
            "successful_weeks": 35,
            "total_weeks": 35,
        },
    )
    result = generate_candidate(
        create_openai_client(config.llm, timeout=config.llm.request_timeout),
        config.llm,
        prompt,
        attempts=config.tree.transport_attempts,
    )
    assert result.plan.strip()
    assert result.code.strip()
