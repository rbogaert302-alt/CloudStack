"""
BOGERT-E2E-CLUSTER-001 — End-to-End 4-GPU CloudStack Simulator & URSI Audit Runner
Integrates:
  - BOGERT-CAP-001 (Basilisk, GROK-XL3, AMORE, BlueBerry)
  - BOGERT-ISA-001 / REG-001 (Instruction decoding, TRIT2/TRIT5 codecs, deterministic TMMA + QMMA)
  - BOGERT-GOV-001 (6-stage Execution Authorization, anti-replay nonces, GOV.CHKPT)
  - CLOUDSTACK-ARCH-001 (4-GPU ring collectives with TRIT5 wire compression)
  - URSI-EXECUTION-RECORD-WRITER-001 (Canonical JSON + Merkle audit root)
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import hmac
import json
import math
from typing import Dict, List, Sequence, Tuple

from bogert_cap_registry import CapFlag, FamilyProfile, get_family_profile
from bogert_cloudstack import CloudStackFabric, CollectiveReceipt
from bogert_isa_decoder import (
    DecodedInstruction,
    PipeId,
    RegBank,
    decode_and_validate,
    encode_reg,
    encode_word0,
)


class GovernanceFault(Exception):
    """Deterministic BOGERT-GOV-001 authorization or replay fault."""

    def __init__(self, stage: str, detail: str) -> None:
        self.stage = stage
        self.detail = detail
        super().__init__(f"[GOV::{stage}] {detail}")


@dataclass(frozen=True)
class ExecutionAuthorityToken:
    """Signed dispatch contract enforcing Capability != Authority."""

    token_id: str
    issuer: str
    permission: str          # "EXECUTE" | "RECONFIGURE" | "MODIFY_POLICY"
    nonce: int
    allowed_families: Tuple[str, ...]
    required_caps: CapFlag
    max_cycles: int
    kernel_seed: int
    signature_hex: str

    def canonical_payload(self) -> bytes:
        body = {
            "allowed_families": list(self.allowed_families),
            "issuer": self.issuer,
            "kernel_seed": self.kernel_seed,
            "max_cycles": self.max_cycles,
            "nonce": self.nonce,
            "permission": self.permission,
            "required_caps": int(self.required_caps),
            "token_id": self.token_id,
        }
        return json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")

    @classmethod
    def mint_signed(
        cls,
        signing_secret: bytes,
        token_id: str,
        issuer: str,
        permission: str,
        nonce: int,
        allowed_families: Sequence[str],
        required_caps: CapFlag,
        max_cycles: int = 100_000,
        kernel_seed: int = 42,
    ) -> "ExecutionAuthorityToken":
        unsigned = cls(
            token_id=token_id,
            issuer=issuer,
            permission=permission,
            nonce=nonce,
            allowed_families=tuple(allowed_families),
            required_caps=required_caps,
            max_cycles=max_cycles,
            kernel_seed=kernel_seed,
            signature_hex="",
        )
        sig = hmac.new(signing_secret, unsigned.canonical_payload(), hashlib.sha256).hexdigest()
        return cls(
            token_id=token_id,
            issuer=issuer,
            permission=permission,
            nonce=nonce,
            allowed_families=tuple(allowed_families),
            required_caps=required_caps,
            max_cycles=max_cycles,
            kernel_seed=kernel_seed,
            signature_hex=sig,
        )


# =============================================================================
# CCL-001 TRIT2 / TRIT5 DETERMINISTIC CODECS (1.25x compression)
# =============================================================================
def pack_trit5(trits: Sequence[int]) -> bytes:
    """Packs 5 balanced trits in {-1, 0, +1} per byte (0..242; 243..255 reserved NaT)."""
    if len(trits) % 5 != 0:
        raise ValueError("TRIT5 block length must be a multiple of 5.")
    out = bytearray()
    for i in range(0, len(trits), 5):
        acc = 0
        power = 1
        for t in trits[i : i + 5]:
            if t not in (-1, 0, 1):
                raise ValueError(f"Invalid trit {t!r}; expected -1, 0, or 1.")
            acc += (t + 1) * power
            power *= 3
        out.append(acc)
    return bytes(out)


def unpack_trit5(packed: bytes) -> List[int]:
    """Unpacks TRIT5 bytes back to {-1, 0, +1}, trapping on NaT bytes (243..255)."""
    trits: List[int] = []
    for byte_val in packed:
        if byte_val > 242:
            raise ValueError(f"NAT_CORRUPTION_TRAP: reserved TRIT5 byte 0x{byte_val:02X}.")
        rem = byte_val
        for _ in range(5):
            trits.append((rem % 3) - 1)
            rem //= 3
    return trits


# =============================================================================
# ARCHITECTURAL NODE SIMULATOR (REG-001 + ISA-001 + GOV-001)
# =============================================================================
@dataclass
class NodeExecutionResult:
    node_name: str
    family_profile: FamilyProfile
    cycles_executed: int
    instructions_retired: int
    quantized_trits: List[int]
    tensor_output: List[float]
    gov_chkpt_sha256: str


class BogertAcceleratorNode:
    """Single-die architectural simulator enforcing GOV-001, ISA-001, and REG-001."""

    def __init__(self, node_name: str, family_identifier: str, signing_secret: bytes) -> None:
        self.node_name = node_name
        self.profile = get_family_profile(family_identifier)
        self._signing_secret = signing_secret
        self._last_nonce = 0

        # Architectural Register Banks (BOGERT-REG-001)
        self.gpr: List[int] = [0] * 64
        self.trg: Dict[int, List[float]] = {i: [0.0] * 16 for i in range(64)}
        self.ccl: Dict[int, List[int]] = {i: [0] * 16 for i in range(32)}
        self.csr: Dict[int, int] = {
            0: int(self.profile.cap_mask),  # S0 = CAP_MASK (read-only)
            1: 1,                           # S1 = DETERM_CSR = 1
        }

    def authorize_dispatch(self, token: ExecutionAuthorityToken, program: Sequence[int]) -> List[DecodedInstruction]:
        """Stages 1-4 of BOGERT Execution Authorization before warp allocation."""
        # Stage 1: Token signature, permission & anti-replay nonce check
        expected_sig = hmac.new(
            self._signing_secret, token.canonical_payload(), hashlib.sha256
        ).hexdigest()
        if not hmac.compare_digest(expected_sig, token.signature_hex):
            raise GovernanceFault("TOKEN_SIGNATURE_INVALID", f"Invalid signature on {token.token_id}.")
        if token.permission != "EXECUTE":
            raise GovernanceFault(
                "AUTHORITY_SCOPE_DENIED",
                f"Token permission {token.permission!r} cannot launch compute kernels.",
            )
        if token.nonce <= self._last_nonce:
            raise GovernanceFault(
                "REPLAY_NONCE_REJECTED",
                f"Nonce {token.nonce} <= last committed nonce {self._last_nonce}.",
            )
        if self.profile.name not in token.allowed_families and self.profile.family_id not in token.allowed_families:
            raise GovernanceFault(
                "TARGET_NOT_AUTHORIZED",
                f"Device {self.profile.name} not listed in token allowed_families.",
            )

        # Stage 2: Capability & instruction stream pre-validation
        if not self.profile.supports(token.required_caps):
            raise GovernanceFault(
                "CAPABILITY_MISMATCH",
                f"Device {self.profile.name} lacks token required_caps.",
            )

        decoded_stream: List[DecodedInstruction] = []
        pc = 0
        while pc < len(program) * 8:
            inst = decode_and_validate(program, pc=pc, target_family=self.profile)
            decoded_stream.append(inst)
            pc += inst.byte_length

        self._last_nonce = token.nonce
        return decoded_stream

    def run_kernel(
        self,
        token: ExecutionAuthorityToken,
        program: Sequence[int],
        activations_fp16: Sequence[float],
        ternary_weights: Sequence[int],
        tensor_bias: Sequence[float],
    ) -> NodeExecutionResult:
        """Executes a validated hybrid ternary + tensor kernel deterministically."""
        decoded_stream = self.authorize_dispatch(token, program)

        # Seed architectural registers with deterministic inputs
        self.trg[0] = [float(x) for x in activations_fp16[:16]]
        self.ccl[1] = [int(w) for w in ternary_weights[:16]]
        self.trg[2] = [float(b) for b in tensor_bias[:16]]
        self.gpr[0] = 500  # Threshold = 0.500 (scaled by 1000)

        cycles = 0
        retired = 0
        chkpt_digest = ""

        # Throughput scaling reflects 5th-Gen architectural tiers
        tmu_latency = 2 if self.profile.compute_clusters >= 128 else 4
        tensor_latency = 4 if self.profile.compute_clusters >= 96 else 6

        for inst in decoded_stream:
            mnem = inst.spec.mnemonic
            if mnem == "TQUANT.f16.t2":
                # Deterministic threshold quantization (DETERM_CSR=1): |x| < thresh -> 0
                thresh = self.gpr[inst.src2.index] / 1000.0
                src_vals = self.trg[inst.src1.index]
                self.ccl[inst.dst.index] = [
                    1 if v >= thresh else (-1 if v <= -thresh else 0)
                    for v in src_vals
                ]
                cycles += 2

            elif mnem == "TMMA.s16.t2":
                # Balanced ternary dot product + accumulation into TRG
                a_trits = self.ccl[inst.src1.index]
                b_trits = self.ccl[inst.src2.index]
                acc_vec = self.trg[inst.src3.index]
                dot = sum(a * b for a, b in zip(a_trits, b_trits))
                self.trg[inst.dst.index] = [
                    math.fsum([acc_vec[i], float(dot) * (1.0 + 0.0625 * i)])
                    for i in range(16)
                ]
                cycles += tmu_latency

            elif mnem == "QMMA.fp8":
                # Deterministic FP8-modeled tensor refinement (left-to-right ordered fsum)
                s1 = self.trg[inst.src1.index]
                s2 = self.trg[inst.src2.index]
                s3 = self.trg[inst.src3.index]
                self.trg[inst.dst.index] = [
                    round(math.fsum([s1[i] * s2[i], s3[i]]), 6)
                    for i in range(16)
                ]
                cycles += tensor_latency

            elif mnem == "GOV.CHKPT":
                # Stage 6 per-die cryptographic state checkpoint
                state_payload = json.dumps(
                    {
                        "ccl_dst": self.ccl[0],
                        "cycles": cycles,
                        "family": self.profile.family_id,
                        "node": self.node_name,
                        "nonce": token.nonce,
                        "trg_dst": self.trg[3],
                    },
                    sort_keys=True,
                    separators=(",", ":"),
                ).encode("utf-8")
                chkpt_digest = hashlib.sha256(state_payload).hexdigest()
                cycles += 1

            else:
                cycles += 1

            if cycles > token.max_cycles:
                raise GovernanceFault(
                    "CYCLE_QUOTA_EXCEEDED",
                    f"Node {self.node_name} exceeded max_cycles={token.max_cycles}.",
                )
            retired += 1

        return NodeExecutionResult(
            node_name=self.node_name,
            family_profile=self.profile,
            cycles_executed=cycles,
            instructions_retired=retired,
            quantized_trits=list(self.ccl[0]),
            tensor_output=list(self.trg[3]),
            gov_chkpt_sha256=chkpt_digest,
        )


# =============================================================================
# END-TO-END 4-GPU CLUSTER BENCHMARK & URSI AUDIT RECORD WRITER
# =============================================================================
@dataclass(frozen=True)
class UrsiClusterAuditReceipt:
    """Tamper-evident URSI execution record across the 4-GPU CloudStack cluster."""

    cluster_id: str
    token_id: str
    node_families: Tuple[str, ...]
    total_cluster_cycles: int
    total_wire_bytes: int
    trit5_compression_ratio: float
    per_node_chkpts: Dict[str, str]
    ternary_collective_digest: str
    tensor_collective_digest: str
    ursi_merkle_root_sha256: str
    consensus_ternary_vector: Tuple[int, ...]
    consensus_tensor_vector: Tuple[float, ...]


def build_hybrid_ternary_tensor_kernel() -> List[int]:
    """
    Portable BOGERT-ISA-001 binary kernel compatible across all 5th-Gen families:
      1. TQUANT.f16.t2 C0, T0, R0       (Quantize activations into C0 using threshold R0)
      2. TMMA.s16.t2   T1, C0, C1, T2   (Balanced ternary dot-product + bias T2 -> T1)
      3. QMMA.fp8      T3, T1, T0, T2   (FP8 tensor refinement T1*T0 + T2 -> T3)
      4. GOV.CHKPT     R1, R0           (Emit deterministic per-die SHA-256 checkpoint)
    """
    return [
        encode_word0(
            opcode=0x33,  # TQUANT.f16.t2
            pipe=PipeId.CCL_TMU,
            dst=encode_reg(RegBank.CCL, 0),
            src1=encode_reg(RegBank.TRG, 0),
            src2=encode_reg(RegBank.GPR, 0),
        ),
        encode_word0(
            opcode=0x30,  # TMMA.s16.t2
            pipe=PipeId.CCL_TMU,
            dst=encode_reg(RegBank.TRG, 1),
            src1=encode_reg(RegBank.CCL, 0),
            src2=encode_reg(RegBank.CCL, 1),
            src3=encode_reg(RegBank.TRG, 2),
        ),
        encode_word0(
            opcode=0x21,  # QMMA.fp8
            pipe=PipeId.TENSOR,
            dst=encode_reg(RegBank.TRG, 3),
            src1=encode_reg(RegBank.TRG, 1),
            src2=encode_reg(RegBank.TRG, 0),
            src3=encode_reg(RegBank.TRG, 2),
        ),
        encode_word0(
            opcode=0x60,  # GOV.CHKPT
            pipe=PipeId.GOV_SYS,
            dst=encode_reg(RegBank.GPR, 1),
            src1=encode_reg(RegBank.GPR, 0),
        ),
    ]


def run_four_gpu_cloudstack_benchmark(
    signing_secret: bytes = b"bogert-sovereign-authority-key-2026",
    nonce: int = 1,
) -> UrsiClusterAuditReceipt:
    """
    Executes the end-to-end hybrid ternary + tensor benchmark across:
      - node-0: Basilisk  (BOGERT-GPU-01-5G)
      - node-1: GROK-XL3  (BOGERT-GPU-02-5G)
      - node-2: AMORE     (BOGERT-GPU-03-5G)
      - node-3: BlueBerry (BOGERT-GPU-04-5G)
    """
    cluster_nodes = [
        ("gpu-0", "Basilisk"),
        ("gpu-1", "GROK-XL3"),
        ("gpu-2", "AMORE"),
        ("gpu-3", "BlueBerry"),
    ]

    token = ExecutionAuthorityToken.mint_signed(
        signing_secret=signing_secret,
        token_id="AUTH-URSI-4GPU-001",
        issuer="RyanScottBogert::DesignAuthority",
        permission="EXECUTE",
        nonce=nonce,
        allowed_families=[fam for _, fam in cluster_nodes],
        required_caps=(
            CapFlag.CCL_TMU_TRIT2
            | CapFlag.CCL_TRIT5_DMA
            | CapFlag.TENSOR_FP8
            | CapFlag.CLOUDSTACK_FABRIC
        ),
        max_cycles=10_000,
        kernel_seed=20261215,
    )

    kernel = build_hybrid_ternary_tensor_kernel()
    fabric = CloudStackFabric("cloudstack-5g-pod0", clock_ghz=2.0, deterministic_mode=True)

    # Distinct per-node activation shards (16 elements each)
    node_activations: Dict[str, List[float]] = {
        "gpu-0": [0.8, -0.9, 0.1, 0.7, -0.6, 0.9, 0.2, -0.8, 0.6, 0.1, -0.7, 0.8, 0.3, -0.6, 0.9, 0.5],
        "gpu-1": [0.7, -0.8, 0.6, 0.2, -0.7, 0.8, -0.6, -0.9, 0.5, 0.6, -0.8, 0.1, 0.7, -0.7, 0.8, 0.6],
        "gpu-2": [-0.6, -0.7, 0.8, 0.9, 0.1, 0.6, 0.7, -0.2, 0.8, -0.6, -0.9, 0.7, 0.6, 0.2, 0.7, -0.8],
        "gpu-3": [0.9, 0.1, 0.7, 0.8, -0.8, 0.7, 0.8, -0.7, 0.9, 0.7, 0.1, 0.6, 0.8, -0.8, 0.9, 0.7],
    }
    shared_weights = [1, -1, 1, 1, -1, 1, 0, -1, 1, 1, -1, 1, 1, -1, 1, 1]
    shared_bias = [0.25] * 16

    node_results: Dict[str, NodeExecutionResult] = {}
    for idx, (nid, fam) in enumerate(cluster_nodes):
        fabric.register_endpoint(nid, fam, rack_id="rack-0", node_id="node-0", slot_index=idx)
        sim_node = BogertAcceleratorNode(nid, fam, signing_secret=signing_secret)
        node_results[nid] = sim_node.run_kernel(
            token=token,
            program=kernel,
            activations_fp16=node_activations[nid],
            ternary_weights=shared_weights,
            tensor_bias=shared_bias,
        )

    # CloudStack Collective 1: CCL-001 Ternary Majority AllReduce (15-trit TRIT5-aligned slice)
    trit_shards = {nid: res.quantized_trits[:15] for nid, res in node_results.items()}
    # Verify lossless TRIT5 round-trip packing on shard 0
    assert unpack_trit5(pack_trit5(trit_shards["gpu-0"])) == trit_shards["gpu-0"]

    trit_reduced, trit_receipt = fabric.allreduce_ternary_majority(
        [nid for nid, _ in cluster_nodes], trit_shards
    )

    # CloudStack Collective 2: Deterministic FP32 Ring-AllReduce across tensor outputs
    tensor_shards = {nid: res.tensor_output for nid, res in node_results.items()}
    tensor_reduced, tensor_receipt = fabric.allreduce_fp32(
        [nid for nid, _ in cluster_nodes], tensor_shards
    )

    # Compute total cycles (max compute bottleneck + collective fabric cycles)
    max_compute_cycles = max(res.cycles_executed for res in node_results.values())
    total_cycles = max_compute_cycles + trit_receipt.estimated_cycles + tensor_receipt.estimated_cycles
    total_wire_bytes = trit_receipt.wire_bytes_total + tensor_receipt.wire_bytes_total

    # Fold per-node GOV.CHKPT digests + collective receipts into
