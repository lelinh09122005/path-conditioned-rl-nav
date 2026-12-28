import sys

from pathnav.cli import analyze, eval as eval_cli, random_steps, train, view


COMMANDS = {
    "train": train.main,
    "eval": eval_cli.main,
    "view": view.main,
    "random": random_steps.main,
    "analyze": analyze.main,
}


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] in ("-h", "--help"):
        names = ", ".join(COMMANDS)
        print(f"Usage: python -m pathnav <command> [args...]\nCommands: {names}")
        return
    cmd, rest = args[0], args[1:]
    if cmd not in COMMANDS:
        names = ", ".join(COMMANDS)
        raise SystemExit(f"Unknown command '{cmd}'. Choose from: {names}")
    COMMANDS[cmd](rest)


if __name__ == "__main__":
    main()
