import re
from typing import Optional

RESET: str = "\033[0m"
BOLD: str = "\033[1m"
DIM: str = "\033[2m"
ITALIC: str = "\033[3m"

GREEN: str = "\033[1;32m"
YELLOW: str = "\033[1;33m"
CYAN: str = "\033[1;36m"
GREY: str = "\033[0;90m"
ORANGE: str = "\033[38;5;208m"
LIME: str = "\033[38;5;154m"
PINK: str = "\033[38;5;213m"
VIOLET: str = "\033[38;5;135m"
SKY: str = "\033[38;5;117m"
GOLD: str = "\033[38;5;220m"
PEACH: str = "\033[38;5;216m"
MINT: str = "\033[38;5;121m"
AQUA: str = "\033[38;5;87m"
BLUE: str = "\033[38;5;75m"
MAGENTA: str = "\033[38;5;201m"
LAVENDER: str = "\033[38;5;183m"
RED: str = MAGENTA
WHITE: str = AQUA

_ANSI_RE = re.compile(r"\033\[[0-9;]*m")


def paint(text: str, color: str) -> str:
    return f"{color}{text}{RESET}"


def strip_ansi(text: str) -> str:
    return _ANSI_RE.sub("", text)


def prob_color(value: Optional[float]) -> str:
    if value is None:
        return GREY
    if value >= 0.65:
        return GREEN
    if value >= 0.50:
        return LIME
    if value >= 0.35:
        return YELLOW
    if value >= 0.20:
        return ORANGE
    return PINK
