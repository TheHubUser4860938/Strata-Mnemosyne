"""Check Nano opt-in dispatch on the ordinary executable, without weights."""
from pathlib import Path
import subprocess
import sys


def check(args, status, message):
    result = subprocess.run([sys.argv[1], *args], stdin=subprocess.DEVNULL,
                            capture_output=True, text=True)
    output = result.stderr if status else result.stdout
    if result.returncode != status or message not in output:
        raise AssertionError((status, message, result))


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[2] not in ("on", "off"):
        raise SystemExit("usage: test_nano_serve_cli.py EXECUTABLE on|off")

    flag = "--nano-shared"
    model = "/missing-nano-root"
    if Path(model).exists():
        raise SystemExit(f"expected absent model: {model}")
    options = ["--model", model, "--ctx", "2048",
               "--vram-gib", "20.5", "--ram-gib", "0"]
    for args in (["--version"], ["--prompt", flag, "--version"],
                 ["--version", "--chat", flag],
                 ["--serve", "--model", flag, "--version"]):
        check(args, 0, "strata-nemochonk ")

    enabled = sys.argv[2] == "on"
    for args in ([flag, "--serve", *options], ["--serve", flag, *options]):
        if enabled:
            check(args, 1, "Nano shared: model:")
        else:
            check(args, 2, "Unknown argument: --nano-shared")

    if enabled:
        check(["--serve", *options, flag], 1, "Nano shared: model:")
        for context in ("2049", "32768", "1048576"):
            check(["--serve", *options[:3], context, *options[4:], "--kv", "bf16", flag],
                  1, "Nano shared: model:")
            check(["--serve", *options[:3], context, *options[4:], "--kv", "q8_0", flag],
                  1, "Nano shared: model:")
        check(["--serve", *options[:3], "1048576", *options[4:], "--kv-resident", "32768",
               "--kv", "q8_0", flag], 1, "Nano shared: model:")
        check(["--serve", flag, *options, "--kv-resident", "0"], 1, "Nano shared: model:")
        check(["--serve", *options[:3], "2049", *options[4:], "--ordered-index", "1", flag],
              1, "Nano shared: model:")
        check(["--serve", flag, *options, "--ordered-index", "0"], 1, "Nano shared: model:")
        check(["--serve", *options[:3], "1048577", *options[4:], flag],
              2, "Nano shared: invalid arguments")
        check(["--serve", *options[:-1], "40", flag], 1, "Nano shared: model:")
        for workers in ("7", "8", "1"):
            check(["--serve", *options, "--cpu-threads", workers, flag], 1, "Nano shared: model:")
        for profile in ("seed counts.bin", "off", "0", "none"):
            check(["--serve", *options, "--expert-profile", profile, flag], 1, "Nano shared: model:")
        for value in ("0", "1"):
            check(["--serve", flag, *options, "--mapped-upload", value], 1, "Nano shared: model:")
            check(["--serve", *options, "--ordered-batches", value, flag], 1, "Nano shared: model:")
            check(["--serve", *options, "--overlap", value, flag], 1, "Nano shared: model:")
        for args in ([flag, *options], ["--serve", flag, *options, flag],
                     ["--version", flag], ["--help", flag],
                     ["--version", "--unknown", flag], ["--vram-gib", flag],
                     ["--kv", "bad", flag, "--serve", *options],
                     ["--serve", *options, flag, "--kv", "q4_0"],
                     ["--serve", flag, *options, "--kv", "bf16", "--kv", "q8_0"],
                     ["--serve", flag, *options, "--kv-resident", "1024"],
                     ["--serve", flag, *options, "--kv", "q8_0", "--kv-resident", "2049"],
                     ["--serve", flag, *options, "--kv", "q8_0", "--kv-resident", "1024"],
                     ["--prompt", flag, "--serve", flag, *options],
                     ["--serve", flag, *options, "--cpu-threads", "6"],
                     ["--serve", flag, *options, "--expert-profile", "auto"],
                     ["--serve", flag, *options, "--expert-profile", "off", "--expert-profile", "x"],
                     ["--serve", flag, *options, "--mapped-upload", "2"],
                     ["--serve", flag, *options, "--ordered-batches", "2"],
                     ["--serve", flag, *options, "--ordered-index", "1"],
                     ["--serve", flag, *options, "--ordered-index", "2"],
                     ["--serve", flag, *options, "--overlap", "2"],
                     ["--serve", flag, *options, "--mtp", "1"]):
            check(args, 2, "Nano shared: invalid arguments")
    else:
        check(["--serve", *options, flag], 2, "Unknown argument: --vram-gib")
