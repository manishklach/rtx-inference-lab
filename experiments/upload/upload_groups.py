"""Two copies of each prompt group on different SSH connections."""
import struct

HEADER = struct.Struct("<IB")


def packets(rows, trial, encode):
    if len(rows) != 100:
        raise ValueError("Expected a 100-request burst")
    return [HEADER.pack(trial, group) + encode(rows[group*25:(group+1)*25])
            for group in range(4)]


class FirstCopy:
    """Each connection is ordered. A late copy can cross a burst boundary."""
    def __init__(self):
        self.trial = -1
        self.groups = set()

    def accept(self, trial, group):
        if group >= 4:
            raise ValueError("Unexpected group")
        if trial < self.trial:
            return False
        if trial > self.trial:
            if trial != self.trial + 1 or (self.trial >= 0 and len(self.groups) != 4):
                raise ValueError("Incomplete preceding burst")
            self.trial = trial
            self.groups.clear()
        if group in self.groups:
            return False
        self.groups.add(group)
        return True
