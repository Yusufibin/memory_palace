"""Compatibility entry point; the installed command is `memory-palace`."""

from memory_palace.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
