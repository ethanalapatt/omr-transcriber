import cv2
import numpy as np
from dataclasses import dataclass


@dataclass
class StaffSystem:
    """Five staff lines for one system (one instrument row)."""
    line_y_positions: list[int]   # sorted y-coords of the 5 lines
    staff_space: float            # mean distance between adjacent lines
    top: int
    bottom: int

    @property
    def ledger_above(self) -> list[int]:
        """Positions for ledger lines above the staff (up to 3)."""
        sp = self.staff_space
        return [int(self.line_y_positions[0] - i * sp) for i in range(1, 4)]

    @property
    def ledger_below(self) -> list[int]:
        sp = self.staff_space
        return [int(self.line_y_positions[-1] + i * sp) for i in range(1, 4)]


def detect_staff_lines(binary: np.ndarray) -> list[StaffSystem]:
    """
    Detect staff line y-positions using horizontal run-length analysis.
    Returns a list of StaffSystem objects (one per system/row).
    """
    inv = cv2.bitwise_not(binary)  # black ink → white on black background
    h, w = inv.shape

    # Sum each row — staff lines produce strong horizontal peaks
    row_sums = inv.sum(axis=1).astype(np.float64)
    row_sums /= (w * 255)  # normalize to [0, 1]

    # A staff line row has >40% black pixels
    threshold = 0.4
    candidate_rows = np.where(row_sums > threshold)[0]

    if len(candidate_rows) == 0:
        return []

    # Group consecutive candidate rows into single line positions
    groups: list[list[int]] = []
    current_group = [candidate_rows[0]]
    for r in candidate_rows[1:]:
        if r - current_group[-1] <= 3:
            current_group.append(r)
        else:
            groups.append(current_group)
            current_group = [r]
    groups.append(current_group)

    line_centers = [int(np.mean(g)) for g in groups]

    # Group every 5 consecutive lines into a staff system
    systems: list[StaffSystem] = []
    i = 0
    while i + 4 < len(line_centers):
        five = line_centers[i:i + 5]
        spacings = [five[j + 1] - five[j] for j in range(4)]
        mean_space = float(np.mean(spacings))

        # Validate: all spacings should be roughly equal (±30%)
        if all(abs(s - mean_space) / mean_space < 0.30 for s in spacings):
            systems.append(StaffSystem(
                line_y_positions=five,
                staff_space=mean_space,
                top=five[0],
                bottom=five[-1],
            ))
            i += 5
        else:
            i += 1

    return systems


def remove_staff_lines(binary: np.ndarray, systems: list[StaffSystem]) -> np.ndarray:
    """
    Remove staff lines from binary image using morphological reconstruction.
    Preserves noteheads and other symbols that cross staff lines.
    """
    result = binary.copy()

    for system in systems:
        thickness = max(1, int(system.staff_space * 0.15))

        for y in system.line_y_positions:
            y_start = max(0, y - thickness)
            y_end = min(binary.shape[0], y + thickness + 1)

            for row in range(y_start, y_end):
                line_pixels = result[row, :]

                # Only erase pixels that belong to the line, not to noteheads.
                # A notehead pixel has vertical neighbors that are also dark —
                # staff line pixels typically have only horizontal neighbors.
                for x in range(binary.shape[1]):
                    if line_pixels[x] == 0:  # dark pixel
                        above = result[max(0, row - 3):row, x]
                        below = result[row + 1:min(binary.shape[0], row + 4), x]
                        vertical_dark = (above == 0).sum() + (below == 0).sum()
                        if vertical_dark < 2:
                            result[row, x] = 255  # erase: belongs to staff line

    return result
