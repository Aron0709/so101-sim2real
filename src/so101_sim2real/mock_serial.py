"""In-memory emulation of a chain of STS3215 servos behind a serial port.

:class:`MockServoBus` parses the instruction packets written to it, updates a
256-byte register file per servo and queues the status packets a real servo
would send back. It lets the hardware stack (protocol, calibration,
:class:`~so101_sim2real.real.RealRobot`, teleop) be tested without hardware.

Motion model: each time positions are read, every torque-enabled servo moves
its present position toward its goal by at most ``ticks_per_read`` ticks.
Servos with torque disabled keep whatever position was injected with
:meth:`MockServoBus.set_present_position` (a human moving a leader arm).
"""

from __future__ import annotations

from .feetech import BROADCAST_ID, HEADER, STS3215, Instruction, Register, checksum


class MockServo:
    def __init__(self, servo_id: int, position: int = 2048) -> None:
        self.mem = bytearray(256)
        self.id = servo_id
        self._set(STS3215.ID, servo_id)
        self._set(STS3215.PRESENT_POSITION, position)
        self._set(STS3215.GOAL_POSITION, position)
        self._set(STS3215.MAX_POSITION_LIMIT, 4095)
        self._set(STS3215.MAX_TORQUE_LIMIT, 1000)
        self._set(STS3215.TORQUE_LIMIT, 1000)
        self._set(STS3215.P_COEFFICIENT, 32)
        self._set(STS3215.PRESENT_VOLTAGE, 120)  # 12.0 V
        self._set(STS3215.PRESENT_TEMPERATURE, 30)

    def _set(self, reg: Register, value: int) -> None:
        self.mem[reg.address : reg.address + reg.size] = value.to_bytes(reg.size, "little")

    def get(self, reg: Register) -> int:
        return int.from_bytes(self.mem[reg.address : reg.address + reg.size], "little")

    def step(self, max_ticks: int) -> None:
        if not self.get(STS3215.TORQUE_ENABLE):
            return
        cur, goal = self.get(STS3215.PRESENT_POSITION), self.get(STS3215.GOAL_POSITION)
        delta = max(-max_ticks, min(max_ticks, goal - cur))
        self._set(STS3215.PRESENT_POSITION, cur + delta)


class MockServoBus:
    """Byte-level stand-in for ``serial.Serial`` connected to STS3215 servos."""

    def __init__(self, ids: list[int] | tuple[int, ...] = (1, 2, 3, 4, 5, 6), ticks_per_read: int = 4096,
                 corrupt_next_reply: bool = False) -> None:
        self.servos = {i: MockServo(i) for i in ids}
        self.ticks_per_read = ticks_per_read
        self._rx = bytearray()
        self.corrupt_next_reply = corrupt_next_reply
        self.packets_received: list[bytes] = []
        self.is_open = True

    # ------------------------------------------------------ serial interface
    def write(self, data: bytes) -> int:
        self.packets_received.append(bytes(data))
        self._handle(bytes(data))
        return len(data)

    def read(self, size: int = 1) -> bytes:
        out, self._rx = bytes(self._rx[:size]), self._rx[size:]
        return out

    def reset_input_buffer(self) -> None:
        self._rx.clear()

    def close(self) -> None:
        self.is_open = False

    # --------------------------------------------------------------- helpers
    def set_present_position(self, servo_id: int, ticks: int) -> None:
        self.servos[servo_id]._set(STS3215.PRESENT_POSITION, ticks)

    def register(self, servo_id: int, reg: Register) -> int:
        return self.servos[servo_id].get(reg)

    def _reply(self, servo_id: int, params: bytes = b"", error: int = 0) -> None:
        body = bytes([servo_id, len(params) + 2, error]) + params
        chk = checksum(body)
        if self.corrupt_next_reply:
            chk ^= 0xFF
            self.corrupt_next_reply = False
        self._rx += HEADER + body + bytes([chk])

    def _handle(self, pkt: bytes) -> None:
        if len(pkt) < 6 or pkt[:2] != HEADER:
            return
        sid, length, instr = pkt[2], pkt[3], pkt[4]
        params = pkt[5 : 5 + length - 2]
        if checksum(pkt[2 : 5 + length - 2]) != pkt[5 + length - 2]:
            return  # real servos silently drop corrupt packets
        if instr == Instruction.SYNC_WRITE and sid == BROADCAST_ID:
            addr, size = params[0], params[1]
            for k in range(2, len(params), size + 1):
                tgt = params[k]
                if tgt in self.servos:
                    self.servos[tgt].mem[addr : addr + size] = params[k + 1 : k + 1 + size]
            return
        if instr == Instruction.SYNC_READ and sid == BROADCAST_ID:
            addr, size = params[0], params[1]
            for tgt in params[2:]:
                if tgt in self.servos:
                    s = self.servos[tgt]
                    s.step(self.ticks_per_read)
                    self._reply(tgt, bytes(s.mem[addr : addr + size]))
            return
        if sid not in self.servos:
            return  # no such servo -> timeout on the host
        s = self.servos[sid]
        if instr == Instruction.PING:
            self._reply(sid)
        elif instr == Instruction.READ:
            addr, size = params[0], params[1]
            if addr == STS3215.PRESENT_POSITION.address:
                s.step(self.ticks_per_read)
            self._reply(sid, bytes(s.mem[addr : addr + size]))
        elif instr == Instruction.WRITE:
            addr = params[0]
            s.mem[addr : addr + len(params) - 1] = params[1:]
            self._reply(sid)
        else:
            self._reply(sid, error=1 << 6)  # instruction error
