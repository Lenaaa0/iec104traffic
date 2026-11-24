"""IEC-104 v3 双向会话编排器（组流阶段）。

单报文阶段 N(S)/N(R) 保持占位 0，本模块在组装成会话时覆盖它们。
双向序号由 :class:`ProtocolState` 的 client/server 状态统一维护。
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import List, Optional

from iec104_generation.apdu_encoder import encode_u_frame
from iec104_generation.constants import ApduType, UFrameFunction
from iec104_generation.protocol_state import ProtocolState
from iec104_native.apdu_assembler import (
    assemble_apdu,
    extract_model_apci,
    infer_frame_type,
    override_sequence_numbers,
)
from iec104_native.corpus_builder_v3 import generate_random_asdu


class FlowAssemblyError(RuntimeError):
    """双向会话编排失败。"""


@dataclass
class SessionFrame:
    apdu: bytes
    direction: str  # "control_to_monitor" | "monitor_to_control"
    frame_type: ApduType
    n_s: Optional[int]
    n_r: Optional[int]
    source: str  # "model" | "rule"
    u_function: Optional[int] = None


class Iec104SessionBuilder:
    """把模型生成的 APCI 头编排成双向 IEC-104 会话。"""

    def __init__(self, *, seed: int = 20261111) -> None:
        self.rng = random.Random(seed)
        self.state = ProtocolState()

    def build_handshake(self) -> List[SessionFrame]:
        act = encode_u_frame(int(UFrameFunction.STARTDT_ACT))
        con = encode_u_frame(int(UFrameFunction.STARTDT_CON))
        self.state.on_startdt_act("client")
        self.state.on_startdt_con("server")
        return [
            SessionFrame(
                apdu=act, direction="control_to_monitor",
                frame_type=ApduType.U, n_s=None, n_r=None,
                source="rule", u_function=int(UFrameFunction.STARTDT_ACT),
            ),
            SessionFrame(
                apdu=con, direction="monitor_to_control",
                frame_type=ApduType.U, n_s=None, n_r=None,
                source="rule", u_function=int(UFrameFunction.STARTDT_CON),
            ),
        ]

    def build_data_frame(self, model_output: str) -> Optional[SessionFrame]:
        model_apci = extract_model_apci(model_output)
        if not model_apci:
            return None
        frame_type = infer_frame_type(model_apci)
        if frame_type is None:
            return None

        asdu_bytes = b""
        if frame_type == ApduType.I:
            asdu_bytes = generate_random_asdu(self.rng).asdu_bytes

        try:
            assembled = assemble_apdu(model_apci, asdu_bytes)
        except Exception:
            return None

        apci = assembled.apci_bytes
        n_s: Optional[int] = None
        n_r: Optional[int] = None
        direction = "client"

        try:
            if frame_type == ApduType.I:
                n_s = self.state.next_ns_for_tx("client")
                n_r = self.state.current_nr_for_tx("client")
            elif frame_type == ApduType.S:
                direction = "server"
                n_r = self.state.current_nr_for_tx("server")
            else:  # U 帧：会话中途的控制过程
                n_s, n_r = None, None
            apci = override_sequence_numbers(apci, n_s=n_s, n_r=n_r)
        except Exception:
            return None

        u_function = None
        if frame_type == ApduType.U:
            ctrl = int.from_bytes(apci[2:6], "little")
            u_function = (ctrl >> 2) & 0x3F

        return SessionFrame(
            apdu=apci + assembled.asdu_bytes,
            direction=direction, frame_type=frame_type,
            n_s=n_s, n_r=n_r, source="model", u_function=u_function,
        )

    def build_session(
        self, model_outputs: List[str], *, handshake: bool = True
    ) -> List[SessionFrame]:
        frames: List[SessionFrame] = []
        if handshake:
            frames.extend(self.build_handshake())
        for out in model_outputs:
            fr = self.build_data_frame(out)
            if fr is not None:
                frames.append(fr)
        return frames
