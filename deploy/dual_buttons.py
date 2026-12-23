"""Button-only Unitree wireless input; analog sticks never command motion."""

from numbers import Integral

from holosoma_inference.inputs.api.commands import StateCommand


A = 1 << 8
Y = 1 << 11
QUIT = (1 << 0) | (1 << 1)  # R1 + L1


class WirelessButtons:
    """Start in stand, toggle with A, hold with Y, and quit with L1+R1.

    Policy state is read back on every press, so a camera-triggered hold cannot
    leave a stale forward toggle armed. Release all buttons before initial
    activation or recovery from unavailable controller data.
    """

    def __init__(self, interface, active, forward):
        self.interface = interface
        self.active = active
        self.forward = forward
        self._previous = 0
        self._need_neutral = True
        self._initial_start = True
        self._unavailable = False

    def start(self):
        pass  # The robot SDK owns the receiver; no input thread is needed.

    def poll_velocity(self):
        return None

    def zero(self):
        pass  # No analog velocity accumulator.

    def poll_commands(self):
        message = self.interface.get_joystick_msg()
        keys = getattr(message, "keys", None)
        if not isinstance(keys, Integral) or not 0 <= keys <= 0xffff:
            self._previous = 0
            self._need_neutral = True
            # After initial activation, recovery must not auto-start the policy.
            if not self._unavailable:
                self._unavailable = True
                return [StateCommand.INIT] if self.active() else []
            return []
        self._unavailable = False
        previous, self._previous = self._previous, int(keys)

        # Exit wins over any simultaneous movement button, even before neutral.
        if keys & QUIT == QUIT:
            return [StateCommand.KILL]
        if keys & Y and not previous & Y:
            self._initial_start = False
            self._need_neutral = True
            return [StateCommand.INIT]

        if self._need_neutral:
            if keys:
                return []
            self._need_neutral = False
            if self._initial_start:
                self._initial_start = False
                return [StateCommand.STAND, StateCommand.START]
            return []
        if keys & A and not previous & A:
            if not self.active():
                return [StateCommand.STAND, StateCommand.START]
            return [StateCommand.STAND if self.forward() else StateCommand.WALK]
        return []
