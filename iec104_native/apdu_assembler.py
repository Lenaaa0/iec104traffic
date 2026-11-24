"""IEC-104 **APCI 拼接器**（v3 架构的规则层）。

与原始 TrafficLLM 里 ``tutorials/generation.py::build_header()`` 的对位关系
===================================================================

原始 TrafficLLM 把模型生成的 IP/TCP 头交给 scapy：

.. code-block:: python

    def build_header(header, hex_data):
        ip_pkt_len = 16 + int(len(hex_data) / 2)          # ← scapy 算 IP 长度
        pkt = Ether() / IP(src=..., dst=..., len=ip_pkt_len) / TCP(...)
        return header + hex_data

scapy 替模型做了三件事：
1. **重算 IP 的 Total Length 字段**（纯算术）；
2. **填 TCP 的 seq/ack**（会话级状态，从 0 自增）；
3. **重算 TCP/IP 的校验和**。

**scapy 不认识 IEC-104**，所以 APCI 这一层要自己写 —— 这就是本模块。
它对模型生成的 APCI 头做同样的三件事：

1. **回填 APCI 的长度字段**（``= 4 + len(ASDU)``，纯算术）；
2. **N(S)/N(R) 保持占位 0**（会话级，组流时由
   :mod:`iec104_generation.protocol_state` 覆盖）；
3. **拼接 APCI + ASDU**。

详见 ``docs/IEC104_APCI_HEADER_GENERATION_PLAN.md``。
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from typing import Optional

from iec104_generation.constants import (
    APDU_LENGTH_FIELD_COVERAGE,
    APCI_LEN,
    APCI_START,
    ApduType,
)


class ApduAssemblyError(ValueError):
    """APDU 拼接失败。"""


@dataclass(frozen=True)
class AssembledApdu:
    """拼接结果。

    Attributes:
        apdu_bytes: 完整 APDU 字节（APCI + ASDU）。
        apci_bytes: 回填长度后的 APCI 头（6 字节）。
        asdu_bytes: 拼接进去的 ASDU 字节。
        declared_length: 实际写入长度字段的值。
        model_length_field: 模型**原本**输出的长度字段（仅供诊断，
            **不用于生成最终字节**）。
    """

    apdu_bytes: bytes
    apci_bytes: bytes
    asdu_bytes: bytes
    declared_length: int
    model_length_field: Optional[int]


def extract_model_apci(model_output: str) -> bytes:
    """从模型输出文本里提取 **6 字节 APCI 头**。

    模型实际会产出好几种写法，**按可靠性从高到低**依次尝试：

    1. ``iec104.apci: 0x68 0xLL`` —— **首选**。实测（ckpt-4000，200 样本）
       这个字段**100% 正确**（首字节恒为 0x68、长度恒合法）。
    2. ``raw: <hex>`` —— 只有当它确实是**完整的 6 字节**且首字节为 0x68
       时才采用。
    3. 文本里任何 ``0x68 0xLL`` 形式。

    .. important::
       **为什么 ``raw:`` 不是首选** —— 实测（ckpt-8000，200 样本）：

       * 模型**经常省略 ``raw:``**（153/200）；
       * 模型写出的 ``raw:`` **经常不完整**（如 ``raw: 0x0e`` ——
         只有长度字节，没有 0x68 和控制域），其中 **29/200 的首字节
         不是 0x68**（如 ``raw: 0x04``）。

       若优先取 ``raw:``，这些**其实 ``iec104.apci`` 字段已经写对**的样本
       会被误判为失败（实测会让 ckpt-8000 的 ``apci_valid_rate``
       从 0.98 掉到 0.835）。

    .. note::
       **不信任模型输出的长度字段** —— 它会被拼接器回填。
       但**首字节与控制域**是要保留的。
    """
    import re

    # ---- 路径 1：iec104.apci 字段（实测 100% 可靠）----
    match = re.search(
        r"iec104\.apci\s*:\s*(?:0x)?68\s*(?:0x)?([0-9a-fA-F]{1,2})",
        model_output,
    )
    if match:
        try:
            length = int(match.group(1), 16)
        except ValueError:
            length = -1
        if 0 <= length <= 0xFF:
            ctrl = _extract_control_domain(model_output)
            return bytes([APCI_START, length]) + ctrl

    # ---- 路径 2：raw: 字段（仅当是完整合法的 6 字节）----
    match = re.search(r"raw\s*:\s*(?:0x)?([0-9a-fA-F]+)", model_output)
    if match:
        cleaned = match.group(1)
        if len(cleaned) % 2 != 0:
            cleaned = cleaned[:-1]
        try:
            raw = bytes.fromhex(cleaned)
        except ValueError:
            raw = b""
        if len(raw) >= APCI_LEN and raw[0] == APCI_START:
            # raw 可能是「APCI+ASDU」或「仅 APCI」—— 取前 6 字节。
            return raw[:APCI_LEN]

    # ---- 路径 3：任意 0x68 0xLL 形式 ----
    match = re.search(r"0x68\s*(?:0x)?([0-9a-fA-F]{1,2})", model_output)
    if match:
        try:
            length = int(match.group(1), 16)
        except ValueError:
            return b""
        if length > 0xFF:
            return b""
        ctrl = _extract_control_domain(model_output)
        return bytes([APCI_START, length]) + ctrl

    return b""


def _extract_control_domain(model_output: str) -> bytes:
    """从模型输出里尽力还原 4 字节控制域。

    依次尝试：

    1. ``iec104.ctrl: 0xAABBCCDD`` —— 训练目标里的规范写法；
    2. ``iec104.frame_type: X`` —— 帧类型（I/S/U）→ 填控制域低 2 位；
    3. 都不行 → 返回 4 个 0（占位）。
    """
    import re

    match = re.search(r"iec104\.ctrl\s*:\s*(?:0x)?([0-9a-fA-F]{1,8})", model_output)
    if match:
        try:
            value = int(match.group(1), 16)
        except ValueError:
            value = 0
        if value <= 0xFFFFFFFF:
            return struct.pack("<I", value)

    # 用帧类型补控制域低 2 位。
    match = re.search(r"iec104\.frame_type\s*:\s*([ISU])", model_output)
    if match:
        code = {"I": 0x00, "S": 0x01, "U": 0x03}[match.group(1)]
        return struct.pack("<I", code)

    return b"\x00" * 4


def backfill_length(model_apci: bytes, asdu_bytes: bytes) -> bytes:
    """回填 APCI 长度字段，返回新的 6 字节 APCI 头。

    长度字段的协议定义：

    * I 帧：``= 4（控制域） + len(ASDU)``
    * S/U 帧：``= 4``（无 ASDU）

    Args:
        model_apci: 模型生成的 APCI 头（至少 2 字节；首字节应为目标字节）。
        asdu_bytes: 拼接进去的 ASDU（可为空）。

    Raises:
        ApduAssemblyError: APCI 头太短，或长度字段越界。
    """
    if len(model_apci) < 2:
        raise ApduAssemblyError(
            f"APCI 头至少需要 2 字节，实际 {len(model_apci)} 字节"
        )
    if model_apci[0] != APCI_START:
        raise ApduAssemblyError(
            f"APCI 起始标识应为 0x{APCI_START:02x}，实际 0x{model_apci[0]:02x}"
        )

    if asdu_bytes:
        declared_length = APDU_LENGTH_FIELD_COVERAGE + len(asdu_bytes)
    else:
        declared_length = APDU_LENGTH_FIELD_COVERAGE

    # 头部长度固定 4 + ASDU 长度，落在 [4, 253]。
    from iec104_generation.constants import APDU_MAX_LEN, APDU_MIN_LEN

    if not APDU_MIN_LEN <= declared_length <= APDU_MAX_LEN:
        raise ApduAssemblyError(
            f"APDU 长度 {declared_length} 越界（应在 {APDU_MIN_LEN}..{APDU_MAX_LEN}）"
        )

    ctrl = model_apci[2:6].ljust(4, b"\x00")
    return bytes([APCI_START, declared_length]) + ctrl


def infer_frame_type(model_apci: bytes) -> Optional[ApduType]:
    """从 APCI 头推断帧类型。

    **长度字段是最可靠的信号**（IEC 60870-5-104）：

    * ``length == 4`` → 无 ASDU → **S 帧或 U 帧**；
    * ``length >= 10``（4 + 最短 ASDU 6 字节） → 带 ASDU → **I 帧**。

    为什么需要这个推断
    ------------------
    实测（ckpt-8000，200 样本）模型**经常省略 ``iec104.frame_type`` 字段**
    （136/200），只写 ``iec104.apci: 0x68 0x04``。若此时按控制域默认
    （全 0 ⇒ I 帧）处理，就会给 S/U 帧错配一个 ASDU，
    导致 ``assemble_apdu`` 抛「S/U 帧不应携带 ASDU」。

    Args:
        model_apci: 模型生成的 APCI 头。

    Returns:
        推断出的帧类型；无法判断时返回 ``None``。
    """
    if len(model_apci) < 2:
        return None
    length = model_apci[1]
    if length == APDU_LENGTH_FIELD_COVERAGE:
        # S 还是 U？看控制域里的 U 功能码位。
        ctrl = int.from_bytes(model_apci[2:6].ljust(4, b"\x00"), "little")
        if ctrl & 0x03 == int(ApduType.U):
            return ApduType.U
        return ApduType.S
    if length > APDU_LENGTH_FIELD_COVERAGE:
        return ApduType.I
    return None


def assemble_apdu(
    model_apci: bytes,
    asdu_bytes: bytes = b"",
    *,
    reconcile_frame_type: bool = True,
) -> AssembledApdu:
    """把模型生成的 APCI 头与规则生成的 ASDU 拼成完整 APDU。

    这是 v3 架构里**唯一**的字节拼装入口 —— 长度字段在这里回填，
    **不信任模型输出的长度值**。

    Args:
        model_apci: 模型生成的 APCI 头（6 字节）。
        asdu_bytes: 规则生成的 ASDU 字节（I 帧必填，S/U 帧留空）。
        reconcile_frame_type: 当**控制域的帧类型**与**长度字段**矛盾时，
            是否以长度字段为准修正控制域。

            实测（ckpt-6000/8000）：模型有时写出
            ``iec104.frame_type: S`` 但长度字段是 ``0x0e``（I 帧的长度），
            两者矛盾约 15%。**长度字段是更可靠的信号** ——
            ``length == 4`` 必然是 S/U 帧（无 ASDU），
            ``length >= 10`` 必然是 I 帧。

    Returns:
        :class:`AssembledApdu`。

    Raises:
        ApduAssemblyError: APCI 头不合法或长度越界。
    """
    if not model_apci:
        raise ApduAssemblyError("APCI 头为空")

    model_length_field = model_apci[1] if len(model_apci) > 1 else None
    apci = backfill_length(model_apci, asdu_bytes)

    # ---- 帧类型一致性校正 ----
    #
    # 控制域的帧类型与长度字段可能矛盾（实测约 15%）。
    # 长度字段是**协议上更可靠**的信号：
    #   length == 4  → S/U 帧（无 ASDU）
    #   length >= 10 → I 帧（带 ASDU）
    ctrl = int.from_bytes(apci[2:6], "little")
    ctrl_frame = ApduType(ctrl & 0x03) if (ctrl & 0x01) else ApduType.I
    length_frame = infer_frame_type(model_apci)

    if (
        reconcile_frame_type
        and length_frame is not None
        and ctrl_frame != length_frame
    ):
        # 以长度字段为准：修正控制域的低 2 位。
        # 注意 I 帧（低 2 位 = 0）与 S 帧（= 1）/ U 帧（= 3）之间
        # 不能简单改低 2 位 —— I 帧的低 2 位是 00，改成 S/U 会破坏
        # n_s/n_r 的位布局。因此这里**只做降级修正**：
        # 把「I ↔ S/U」的矛盾统一成「按长度字段走」，
        # 即长度说 I 就当 I（保留 ctrl 低 2 位 = 00）。
        if length_frame == ApduType.I:
            # 长度说 I 帧 → 控制域必须是 I 帧（低 2 位 = 00）。
            ctrl = ctrl & ~0x03
        else:
            # 长度说 S/U 帧 → 控制域不能是 I 帧（低 2 位 = 00）。
            ctrl = (ctrl & ~0x03) | int(length_frame)
        apci = bytes([apci[0], apci[1]]) + struct.pack("<I", ctrl & 0xFFFFFFFF)

    frame_type = ApduType(ctrl & 0x03) if (ctrl & 0x01) else ApduType.I
    if frame_type in (ApduType.S, ApduType.U) and asdu_bytes:
        raise ApduAssemblyError(
            f"{frame_type.name} 帧不应携带 ASDU（收到 {len(asdu_bytes)} 字节）"
        )

    apdu = apci + asdu_bytes
    return AssembledApdu(
        apdu_bytes=apdu,
        apci_bytes=apci,
        asdu_bytes=asdu_bytes,
        declared_length=apci[1],
        model_length_field=model_length_field,
    )


def override_sequence_numbers(
    apci_bytes: bytes,
    n_s: Optional[int] = None,
    n_r: Optional[int] = None,
) -> bytes:
    """覆盖 APCI 控制域里的 N(S) / N(R)（组流阶段用）。

    这是 **流级**操作：单报文生成阶段保持占位 0，
    组装成会话时由 :mod:`iec104_generation.protocol_state` 推进。

    布局（``iec104_generation/apdu_encoder._pack_control``）::

        bit 0        帧类型最低位（I=0, S=1, U=3）
        bit 1..15    N(S)
        bit 17..31   N(R)

    Args:
        apci_bytes: 6 字节 APCI 头。
        n_s: 新的 N(S)；``None`` 表示不改。
        n_r: 新的 N(R)；``None`` 表示不改。

    Returns:
        新的 6 字节 APCI 头。
    """
    if len(apci_bytes) < APCI_LEN:
        raise ApduAssemblyError(
            f"APCI 头需要 {APCI_LEN} 字节，实际 {len(apci_bytes)} 字节"
        )

    ctrl = struct.unpack("<I", apci_bytes[2:6])[0]
    frame_type = ApduType(ctrl & 0x03) if (ctrl & 0x01) else ApduType.I

    if n_s is not None:
        if frame_type != ApduType.I:
            raise ApduAssemblyError("只有 I 帧有 N(S)")
        if not 0 <= n_s < 0x8000:
            raise ApduAssemblyError(f"N(S) 越界: {n_s}")
        ctrl = (ctrl & ~(0x7FFF << 1)) | ((n_s & 0x7FFF) << 1)

    if n_r is not None:
        if frame_type not in (ApduType.I, ApduType.S):
            raise ApduAssemblyError("只有 I/S 帧有 N(R)")
        if not 0 <= n_r < 0x8000:
            raise ApduAssemblyError(f"N(R) 越界: {n_r}")
        ctrl = (ctrl & ~(0x7FFF << 17)) | ((n_r & 0x7FFF) << 17)

    return bytes([apci_bytes[0], apci_bytes[1]]) + struct.pack("<I", ctrl & 0xFFFFFFFF)
