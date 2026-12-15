"""
Pytest verification suite for CLOUDSTACK-ARCH-001:
  - Fabric capability enforcement (blocks non-fabric families like Kestrel-B)
  - Multi-tenant hardware slice isolation (prevents cross-tenant routing)
  - Bit-exact deterministic FP32 Ring-AllReduce regardless of input dict order
  - CCL-001 Ternary Majority AllReduce with TRIT5 wire compression
"""

import pytest

from bogert_cloudstack import CloudStackFabric, CloudStackFault


def test_fabric_rejects_non_cloudstack_families():
    cs = CloudStackFabric("cs-cluster-01")
    with pytest.raises(CloudStackFault) as exc:
        cs.register_endpoint("edge-0", "Kestrel-B")
    assert exc.value.code == "ILLEGAL_CAPABILITY"


def test_multi_tenant_slice_isolation_blocks_cross_tenant_collectives():
    cs = CloudStackFabric("cs-multitenant")
    cs.register_endpoint("gpu-0", "GROK-XL3", rack_id="r0", node_id="n0", slot_index=0, tenant_slice_id=101)
    cs.register_endpoint("gpu-1", "GROK-XL3", rack_id="r0", node_id="n0", slot_index=1, tenant_slice_id=202)

    with pytest.raises(CloudStackFault) as exc:
        cs.allreduce_fp32(
            ["gpu-0", "gpu-1"],
            {"gpu-0": [1.0, 2.0], "gpu-1": [3.0, 4.0]},
        )
    assert exc.value.code == "SLICE_ISOLATION_VIOLATION"


def test_deterministic_fp32_allreduce_is_invariant_to_call_order():
    cs = CloudStackFabric("cs-determ", deterministic_mode=True)
    cs.register_endpoint("n0-g0", "Basilisk", rack_id="r0", node_id="n0", slot_index=0)
    cs.register_endpoint("n0-g1", "AMORE", rack_id="r0", node_id="n0", slot_index=1)
    cs.register_endpoint("n1-g0", "BlueBerry", rack_id="r0", node_id="n1", slot_index=0)

    data = {
        "n0-g0": [1e16, 1.0, -0.25],
        "n0-g1": [-1e16, 2.5, 0.75],
        "n1-g0": [3.0, -1.5, 0.50],
    }

    out_a, rec_a = cs.allreduce_fp32(["n1-g0", "n0-g0", "n0-g1"], data)
    out_b, rec_b = cs.allreduce_fp32(["n0-g1", "n1-g0", "n0-g0"], data)

    assert out_a["n0-g0"] == [3.0, 2.0, 1.0]
    assert out_a == out_b
    assert rec_a.state_digest_sha256 == rec_b.state_digest_sha256
    assert rec_a.participant_ids == ("n0-g0", "n0-g1", "n1-g0")


def test_ccl_ternary_majority_allreduce_with_trit5_wire_compression():
    cs = CloudStackFabric("cs-ternary")
    cs.register_endpoint("g0", "Basilisk", slot_index=0)
    cs.register_endpoint("g1", "GROK-XL3", slot_index=1)
    cs.register_endpoint("g2", "Apex", slot_index=2)

    trits = {
        "g0": [1, -1, 0, 1, -1, 1, 1, 0, -1, 0],
        "g1": [1, -1, 1, -1, 0, 1, -1, 0, -1, 1],
        "g2": [-1, 0, -1, 0, -1, 1, 1, 0, 0, 1],
    }
    # Column sums: [+1, -2, 0, 0, -2, +3, +1, 0, -2, +2]
    # Majority:    [+1, -1, 0, 0, -1, +1, +1, 0, -1, +1]
    out, receipt = cs.allreduce_ternary_majority(["g0", "g1", "g2"], trits)
    assert out["g0"] == [1, -1, 0, 0, -1, 1, 1, 0, -1, 1]
    # 10 trits packed in TRIT5 = 2 bytes per rank; ring transfer = ceil(2*(2/3)*2) = 3 bytes/rank * 3 = 9 bytes
    assert receipt.wire_bytes_total == 9
    assert receipt.op_name == "CS.ALLREDUCE.tmaj.trit5"
