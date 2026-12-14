"""The court a camera is calibrated on: its named marks and lines, on the ground and in the air.

Sizes are those of the UNIF Laws of Futnet (valid from 2018): 12.8 x 9 m for singles and doubles, 18 x 9 m for
triples, the top of the net 1.10 m high (1 m for children up to 12).

Court frame, in metres: x across the court (0 on the left sideline seen from end A, `width` on the right one), y
along it (0 on end line A, `length` on end line B, the net above y = length / 2), z up from the floor.

On the ground: the corners, the points under the net on the sidelines, and the lines themselves. A singles court
also has a middle line, along its length, which splits each half into two service zones. No line is painted under
the net: that spot is a mark only. In the air: the top of the net above the sidelines. The poles are left out:
they should stand on the sidelines, but on a court set up for the day they often stand outside it.
"""

from dataclasses import dataclass

NET_HEIGHT_M = 1.10
CHILDREN_NET_HEIGHT_M = 1.00


@dataclass(frozen=True)
class Court:
    length: float = 12.8
    width: float = 9.0
    net_height: float = NET_HEIGHT_M
    middle_line: bool = False  # singles only

    @property
    def net_y(self) -> float:
        return self.length / 2

    def marks(self) -> dict[str, tuple[float, float, float]]:
        """Named points whose place is known: name -> (x, y, z)."""
        w, ln, net = self.width, self.length, self.net_y
        out = {
            "corner_a_left": (0.0, 0.0, 0.0),
            "corner_a_right": (w, 0.0, 0.0),
            "corner_b_left": (0.0, ln, 0.0),
            "corner_b_right": (w, ln, 0.0),
            "net_foot_left": (0.0, net, 0.0),
            "net_foot_right": (w, net, 0.0),
            "net_left": (0.0, net, self.net_height),
            "net_right": (w, net, self.net_height),
        }
        if self.middle_line:
            out |= {"middle_a": (w / 2, 0.0, 0.0), "middle_b": (w / 2, ln, 0.0)}
        return out

    def lines(self) -> dict[str, tuple[tuple[float, float, float], tuple[float, float, float]]]:
        """Named straight lines: name -> (one end, the other end), each (x, y, z)."""
        w, ln, net, top = self.width, self.length, self.net_y, self.net_height
        out = {
            "sideline_left": ((0.0, 0.0, 0.0), (0.0, ln, 0.0)),
            "sideline_right": ((w, 0.0, 0.0), (w, ln, 0.0)),
            "end_line_a": ((0.0, 0.0, 0.0), (w, 0.0, 0.0)),
            "end_line_b": ((0.0, ln, 0.0), (w, ln, 0.0)),
            "net_tape": ((0.0, net, top), (w, net, top)),
        }
        if self.middle_line:
            out["middle_line"] = ((w / 2, 0.0, 0.0), (w / 2, ln, 0.0))
        return out


SINGLES = Court(middle_line=True)
DOUBLES = Court()
TRIPLES = Court(length=18.0)
COURTS = {"singles": SINGLES, "doubles": DOUBLES, "triples": TRIPLES}
