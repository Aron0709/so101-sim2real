"""Minimal Feetech STS/SMS serial protocol (as used by the STS3215 servos).

Implemented from the documented packet format so it has no dependency other
than a byte transport (``pyserial.Serial`` or the in-memory
:class:`~so101_sim2real.mock_serial.MockServoBus`)::

    instruction: 0xFF 0xFF ID LEN INSTR P1..Pn CHK      LEN = n + 2
    status:      0xFF 0xFF ID LEN ERR   P1..Pn CHK
    CHK = ~(ID + LEN + INSTR/ERR + sum(P)) & 0xFF

Multi-byte registers on the STS series are little-endian. Signed registers
use sign-magnitude with the sign bit at bit 15 (velocity/load) or bit 11
(homing offset).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol


class Transport(Protocol):
    """The subset of ``serial.Serial`` that the bus needs."""

    def write(self, data: bytes) -> int | None: ...

    def read(self, size: int = 1) -> bytes: ...

    def reset_input_buffer(self) -> None: ...

    def close(self) -> None: ...


HEADER = b"\xff\xff"
BROADCAST_ID = 0xFE


class Instruction:
    PING = 0x01
    READ = 0x02
    WRITE = 0x03
    REG_WRITE = 0x04
    ACTION = 0x05
    SYNC_READ = 0x82
    SYNC_WRITE = 0x83


@dataclass(frozen=True)
class Register:
    address: int
    size: int


class STS3215:
    """Control table of the STS3215 (addresses as in Feetech's SMS_STS memory map)."""

    ID = Register(5, 1)
    BAUD_RATE = Register(6, 1)
    MIN_POSITION_LIMIT = Register(9, 2)
    MAX_POSITION_LIMIT = Register(11, 2)
    MAX_TORQUE_LIMIT = Register(16, 2)  # EEPROM, 0..1000 (0.1 %)
    P_COEFFICIENT = Register(21, 1)
    D_COEFFICIENT = Register(22, 1)
    I_COEFFICIENT = Register(23, 1)
    CW_DEAD_ZONE = Register(26, 1)
    CCW_DEAD_ZONE = Register(27, 1)
    PROTECTION_CURRENT = Register(28, 2)
    HOMING_OFFSET = Register(31, 2)
    OPERATING_MODE = Register(33, 1)
    TORQUE_ENABLE = Register(40, 1)
    ACCELERATION = Register(41, 1)
    GOAL_POSITION = Register(42, 2)
    GOAL_TIME = Register(44, 2)
    GOAL_VELOCITY = Register(46, 2)
    TORQUE_LIMIT = Register(48, 2)  # RAM copy of MAX_TORQUE_LIMIT
    LOCK = Register(55, 1)
    PRESENT_POSITION = Register(56, 2)
    PRESENT_VELOCITY = Register(58, 2)
    PRESENT_LOAD = Register(60, 2)
    PRESENT_VOLTAGE = Register(62, 1)
    PRESENT_TEMPERATURE = Register(63, 1)
    MOVING = Register(66, 1)
    PRESENT_CURRENT = Register(69, 2)


class FeetechError(RuntimeError):
    pass


class FeetechTimeout(FeetechError):
    pass


STATUS_ERROR_BITS = {
    0: "voltage",
    1: "angle limit",
    2: "overheat",
    3: "range",
    4: "checksum",
    5: "overload",
    6: "instruction",
}


def checksum(body: bytes | bytearray) -> int:
    return (~sum(body)) & 0xFF


def build_packet(servo_id: int, instruction: int, params: bytes | Sequence[int] = b"") -> bytes:
    params = bytes(params)
    body = bytes([servo_id, len(params) + 2, instruction]) + params
    return HEADER + body + bytes([checksum(body)])


def encode_value(value: int, size: int) -> bytes:
    if not 0 <= value < (1 << (8 * size)):
        raise ValueError(f"value {value} does not fit in {size} byte(s)")
    return int(value).to_bytes(size, "little")


def decode_value(data: bytes) -> int:
    return int.from_bytes(data, "little")


def encode_sign_magnitude(value: int, sign_bit: int) -> int:
    mag = abs(int(value))
    if mag >= (1 << sign_bit):
        raise ValueError(f"|{value}| exceeds {sign_bit}-bit magnitude")
    return mag | ((1 << sign_bit) if value < 0 else 0)


def decode_sign_magnitude(raw: int, sign_bit: int) -> int:
    mag = raw & ((1 << sign_bit) - 1)
    return -mag if raw & (1 << sign_bit) else mag


@dataclass
class StatusPacket:
    servo_id: int
    error: int
    params: bytes

    def raise_for_error(self) -> None:
        if self.error:
            names = [n for b, n in STATUS_ERROR_BITS.items() if self.error & (1 << b)]
            raise FeetechError(f"servo {self.servo_id} reported error(s): {', '.join(names)}")


class FeetechBus:
    """Packet-level client for a chain of Feetech servos on one serial port."""

    def __init__(self, transport: Transport, retries: int = 2) -> None:
        self.port = transport
        self.retries = retries

    # ----------------------------------------------------------- low level
    def _send(self, packet: bytes) -> None:
        self.port.reset_input_buffer()
        self.port.write(packet)

    def _read_exact(self, n: int) -> bytes:
        data = self.port.read(n)
        if len(data) != n:
            raise FeetechTimeout(f"expected {n} bytes, got {len(data)}")
        return data

    def _receive(self) -> StatusPacket:
        # Resynchronise on the 0xFF 0xFF header (tolerates line noise).
        window = b""
        for _ in range(64):
            window = (window + self._read_exact(1))[-2:]
            if window == HEADER:
                break
        else:
            raise FeetechTimeout("no status header")
        sid, length = self._read_exact(2)
        rest = self._read_exact(length)
        err, params, chk = rest[0], rest[1:-1], rest[-1]
        if checksum(bytes([sid, length, err]) + params) != chk:
            raise FeetechError(f"bad checksum from servo {sid}")
        return StatusPacket(sid, err, bytes(params))

    def _transact(self, packet: bytes, expect_id: int) -> StatusPacket:
        last: Exception | None = None
        for _ in range(self.retries + 1):
            try:
                self._send(packet)
                status = self._receive()
                if status.servo_id != expect_id:
                    raise FeetechError(f"reply from id {status.servo_id}, expected {expect_id}")
                status.raise_for_error()
                return status
            except FeetechTimeout as e:  # retry only on timeouts
                last = e
        raise FeetechTimeout(f"servo {expect_id} did not answer") from last

    # ---------------------------------------------------------- operations
    def ping(self, servo_id: int) -> bool:
        try:
            self._transact(build_packet(servo_id, Instruction.PING), servo_id)
            return True
        except FeetechTimeout:
            return False

    def read(self, servo_id: int, reg: Register) -> int:
        status = self._transact(build_packet(servo_id, Instruction.READ, [reg.address, reg.size]), servo_id)
        if len(status.params) != reg.size:
            raise FeetechError(f"short read from servo {servo_id}")
        return decode_value(status.params)

    def write(self, servo_id: int, reg: Register, value: int) -> None:
        params = bytes([reg.address]) + encode_value(value, reg.size)
        self._transact(build_packet(servo_id, Instruction.WRITE, params), servo_id)

    def sync_write(self, reg: Register, values: Mapping[int, int]) -> None:
        """Write one register on many servos in a single broadcast packet (no reply)."""
        params = bytearray([reg.address, reg.size])
        for sid, v in values.items():
            params += bytes([sid]) + encode_value(v, reg.size)
        self._send(build_packet(BROADCAST_ID, Instruction.SYNC_WRITE, params))

    def sync_read(self, reg: Register, ids: Sequence[int]) -> dict[int, int]:
        """Read one register from many servos; each replies with its own status packet."""
        packet = build_packet(BROADCAST_ID, Instruction.SYNC_READ, bytes([reg.address, reg.size, *ids]))
        last: Exception | None = None
        for _ in range(self.retries + 1):
            try:
                self._send(packet)
                out: dict[int, int] = {}
                for _ in ids:
                    st = self._receive()
                    st.raise_for_error()
                    out[st.servo_id] = decode_value(st.params)
                if set(out) != set(ids):
                    raise FeetechError(f"sync_read answered by {sorted(out)}, expected {sorted(ids)}")
                return out
            except FeetechTimeout as e:
                last = e
        raise FeetechTimeout("sync_read timed out") from last

    def close(self) -> None:
        self.port.close()
