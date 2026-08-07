from __future__ import annotations

import pytest
from pydantic import ValidationError

from coderdrift.calibration.profile import list_profiles, load_profile
from coderdrift.config import AuditConfig
from coderdrift.eligibility import evaluate_eligibility


def audit_config(**updates: object) -> AuditConfig:
    payload: dict[str, object] = {
        "data": "unused.parquet",
        "dataset_role": "multipref",
        "label_type": "ordinal",
        "label_order": ("1", "2", "3", "4", "5"),
        "dimension": "overall",
        "evidence_channel": "peer",
        "requested_mode": "primary",
        "profile_id": "multipref_overall_peer",
        "family_size": 64,
    }
    payload.update(updates)
    return AuditConfig.model_validate(payload)


def test_all_three_builtin_profiles_are_present() -> None:
    assert list_profiles() == [
        "multipref_overall_peer",
        "webcrowd_binary_reference",
        "webcrowd_peer_n500",
    ]


def test_multipref_overall_primary_at_250() -> None:
    profile = load_profile("multipref_overall_peer")
    result = evaluate_eligibility(coder_id="e1", n=250, config=audit_config(), profile=profile)
    assert result.permitted_mode == "primary"
    assert result.profile_compatible


def test_multipref_other_dimension_is_not_primary() -> None:
    profile = load_profile("multipref_overall_peer")
    result = evaluate_eligibility(
        coder_id="e1",
        n=500,
        config=audit_config(dimension="helpfulness"),
        profile=profile,
    )
    assert result.permitted_mode == "exploratory"
    assert "primary dimension" in result.downgrade_reason


def test_web_peer_250_to_499_is_downgraded() -> None:
    profile = load_profile("webcrowd_peer_n500")
    config = audit_config(
        dataset_role="webcrowd25k",
        label_order=("0", "1", "2", "3"),
        dimension="relevance_ordinal",
        profile_id="webcrowd_peer_n500",
        family_size=17,
    )
    for n in (250, 499):
        result = evaluate_eligibility(coder_id="w1", n=n, config=config, profile=profile)
        assert result.permitted_mode == "exploratory"
        assert "minimum sequence length" in result.downgrade_reason
    assert (
        evaluate_eligibility(coder_id="w1", n=500, config=config, profile=profile).permitted_mode
        == "primary"
    )


def test_web_binary_reference_primary_at_250() -> None:
    profile = load_profile("webcrowd_binary_reference")
    config = audit_config(
        dataset_role="webcrowd25k",
        label_order=("nonrelevant", "relevant"),
        dimension="relevance_binary",
        evidence_channel="binary_reference",
        profile_id="webcrowd_binary_reference",
        family_size=28,
        reference={
            "provenance": "TREC assessor judgments",
            "annotators_saw_reference": False,
            "independent": True,
            "expected_fallibility": "assessor disagreement",
        },
    )
    result = evaluate_eligibility(coder_id="w1", n=250, config=config, profile=profile)
    assert result.permitted_mode == "primary"


def test_generic_primary_request_requires_profile() -> None:
    with pytest.raises(ValidationError, match="locked calibration profile"):
        audit_config(profile_id=None)


def test_profile_hash_is_stable() -> None:
    first = load_profile("multipref_overall_peer")
    second = load_profile("multipref_overall_peer")
    assert first.sha256 == second.sha256
    assert len(first.sha256) == 64
