"""
Pytest Benchmark & Verification Suite for the 4-GPU CloudStack Cluster:
  - End-to-end execution across Basilisk + GROK-XL3 + AMORE + BlueBerry
  - Bit-exact URSI Merkle root determinism across repeated benchmark runs
  - TRIT5 1.25x codec integrity & NaT corruption trap verification
  - BOGERT-GOV-001 security boundary enforcement (forged signature, replay nonce,
    and RECONFIGURE permission escalation blocked before warp allocation)
"""

import pytest

from bogert_cap_registry import CapFlag
from bogert_e2e_cluster_runner import (
    BogertAcceleratorNode,
    ExecutionAuthorityToken,
    GovernanceFault,
    build_hybrid_ternary_tensor_kernel,
    pack_trit5,
    run_four_gpu_cloudstack_benchmark,
    unpack_trit5,
)


def test_e2e_four_gpu_cluster_benchmark_and_ursi_merkle_determinism():
    receipt_run1 = run_four_gpu_cloudstack_benchmark(nonce=100)
    receipt_run2 = run_four_gpu_cloudstack_benchmark(nonce=100)

    # All 4 distinct 5th-Gen architectures executed the unified ISA binary
    assert receipt_run1.node_families == ("Basilisk", "GROK-XL3", "AMORE", "BlueBerry")
    assert len(receipt_run1.per_node_chkpts) == 4
    assert len(set(receipt_run1.per_node_chkpts.values())) == 4  # distinct shards -> distinct node digests

    # Bit-exact URSI Merkle root reproducibility
    assert receipt_run1.ursi_merkle_root_sha256 == receipt_run2.ursi_merkle_root_sha256
    assert receipt_run1.consensus_ternary_vector == receipt_run2.consensus_ternary_vector
    assert receipt_run1.consensus_tensor_vector == receipt_run2.consensus_tensor_vector
    assert receipt_run1.trit5_compression_ratio == 1.25
    assert receipt_run1.total_cluster_cycles > 0


def test_trit5_codec_roundtrip_and_nat_trap():
    sample = [-1, 0, 1, -1, 1, 0, 0, -1, 1, 0]
    packed = pack_trit5(sample)
    assert len(packed) == 2  # 10 trits -> 2 bytes (1.25x denser than 20 bits)
    assert unpack_trit5(packed) == sample

    # Bytes 243..255 are reserved NaT sentinels and must trap
    with pytest.raises(ValueError, match="NAT_CORRUPTION_TRAP"):
        unpack_trit5(bytes([243]))


def test_gov_security_boundaries_block_replay_forgery_and_scope_escalation():
    secret = b"test-secret-key"
    node = BogertAcceleratorNode("gpu-0", "Basilisk", signing_secret=secret)
    kernel = build_hybrid_ternary_tensor_kernel()

    valid_tok = ExecutionAuthorityToken.mint_signed(
        signing_secret=secret,
        token_id="TOK-1",
        issuer="Ryan",
        permission="EXECUTE",
        nonce=5,
        allowed_families=["Basilisk"],
        required_caps=CapFlag.CCL_TMU_TRIT2 | CapFlag.TENSOR_FP8,
    )
    node.authorize_dispatch(valid_tok, kernel)

    # 1. Replay attack with same or lower nonce must fail
    with pytest.raises(GovernanceFault) as e_replay:
        node.authorize_dispatch(valid_tok, kernel)
    assert e_replay.value.stage == "REPLAY_NONCE_REJECTED"

    # 2. Privilege escalation: RECONFIGURE token cannot launch EXECUTE compute kernels
    recfg_tok = ExecutionAuthorityToken.mint_signed(
        signing_secret=secret,
        token_id="TOK-2",
        issuer="Ryan",
        permission="RECONFIGURE",
        nonce=6,
        allowed_families=["Basilisk"],
        required_caps=CapFlag.CCL_TMU_TRIT2,
    )
    with pytest.raises(GovernanceFault) as e_scope:
        node.authorize_dispatch(recfg_tok, kernel)
    assert e_scope.value.stage == "AUTHORITY_SCOPE_DENIED"

    # 3. Forged signature must fail before touching instruction decode
    forged_tok = ExecutionAuthorityToken(
        token_id="TOK-3",
        issuer="Attacker",
        permission="EXECUTE",
        nonce=999,
        allowed_families=("Basilisk",),
        required_caps=CapFlag.SCALAR_INT,
        max_cycles=1000,
        kernel_seed=1,
        signature_hex="00" * 32,
    )
    with pytest.raises(GovernanceFault) as e_sig:
        node.authorize_dispatch(forged_tok, kernel)
    assert e_sig.value.stage == "TOKEN_SIGNATURE_INVALID"
