"""Display helpers for ShaderForge CLI output."""

import sys

# ANSI codes
BOLD = "\033[1m"
DIM = "\033[2m"
RESET = "\033[0m"
CYAN = "\033[36m"
GREEN = "\033[32m"
YELLOW = "\033[33m"
RED = "\033[31m"
MAGENTA = "\033[35m"
BLUE = "\033[34m"


def banner(title: str):
    print(f"\n{BOLD}{CYAN}{'═' * 60}{RESET}")
    print(f"{BOLD}{CYAN}  {title}{RESET}")
    print(f"{BOLD}{CYAN}{'═' * 60}{RESET}\n")
    sys.stdout.flush()


def iteration_header(num: int, pivot_epoch: int):
    print(f"\n{BOLD}{'─' * 60}{RESET}")
    print(f"{BOLD}  Iteration {num}{RESET}  {DIM}(pivot epoch {pivot_epoch}){RESET}")
    print(f"{BOLD}{'─' * 60}{RESET}")
    sys.stdout.flush()


def round_header(num: int, phase: str):
    print(f"\n{BOLD}{'─' * 60}{RESET}")
    print(f"{BOLD}  Round {num}{RESET}  {DIM}(phase: {phase}){RESET}")
    print(f"{BOLD}{'─' * 60}{RESET}")
    sys.stdout.flush()


def phase(agent: str, detail: str = ""):
    label = f"{BOLD}{MAGENTA}[{agent}]{RESET}"
    if detail:
        print(f"  {label} {detail}")
    else:
        print(f"  {label}")
    sys.stdout.flush()


def metric(label: str, value, unit: str = ""):
    suffix = f" {unit}" if unit else ""
    print(f"  {label}: {BOLD}{value}{RESET}{suffix}")
    sys.stdout.flush()


def verdict(v: str, reasoning: str = ""):
    colors = {"DONE": GREEN, "ITERATE": YELLOW, "PIVOT": RED}
    c = colors.get(v, RESET)
    print(f"  Verdict: {c}{BOLD}{v}{RESET}")
    if reasoning:
        # Truncate long reasoning to one line
        short = reasoning.replace("\n", " ")[:120]
        print(f"  {DIM}{short}...{RESET}")
    sys.stdout.flush()


def success(msg: str):
    print(f"  {GREEN}{msg}{RESET}")
    sys.stdout.flush()


def error(msg: str):
    print(f"  {RED}{msg}{RESET}")
    sys.stdout.flush()


def warn(msg: str):
    print(f"  {YELLOW}{msg}{RESET}")
    sys.stdout.flush()


def dim(msg: str):
    print(f"  {DIM}{msg}{RESET}")
    sys.stdout.flush()


def separator():
    print(f"{DIM}{'─' * 60}{RESET}")
    sys.stdout.flush()


def llm_text(text: str):
    """Display streamed LLM response text in dimmed style."""
    for line in text.strip().splitlines():
        print(f"    {DIM}│{RESET} {DIM}{line}{RESET}")
    sys.stdout.flush()


def cost_summary(total_cost: float):
    print(f"\n  {DIM}Total LLM cost: ${total_cost:.4f}{RESET}")
    sys.stdout.flush()
