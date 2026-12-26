"""Host-only Nano diagnostic argument and refusal test. No valid model."""
from pathlib import Path
import subprocess
import sys
import tempfile


def check(args, status, expected):
    result = subprocess.run([sys.argv[1], *args], capture_output=True, text=True,
                            stdin=subprocess.DEVNULL, timeout=10, cwd=root)
    assert result.returncode == status, (args[:10], result)
    assert not (result.stdout if status else result.stderr), result
    assert (result.stderr if status else result.stdout).startswith(expected), result
    assert not list(root.iterdir()), "refusal must not create a trace"


if __name__ == "__main__":
    if not __debug__ or len(sys.argv) != 2 or not Path(sys.argv[1]).is_absolute():
        raise SystemExit("expected an absolute path to the diagnostic")
    with tempfile.TemporaryDirectory() as work:
        root = Path(work)
        check(["--info"], 0, "nc_nano_probe sm89 BF16-KV prompt=9..2048 greedy")
        base = ["--target", str(root/"absent.model"), "41"]
        split = ["serial", "learned", "split74", "fast"]
        paged = ["scan", "unit", "paged9728", "standard"]
        ids = ["0","1","127","128","4095","32768","65535","131071","262143"]
        request = ["--request", "2", *ids]
        trace = ["--trace", "1", *ids]
        ordered = [["serial", "learned", f"split74-w{n}", "fast"] for n in (7, 8)]
        for policy in (split, paged, *ordered):
            head = base + policy
            gbase = ["--guarded-target", str(root/"absent.model"), "41"]
            ghead = gbase + policy
            warm = ["--request", "0"] + ["0"]*31
            for req in (request, trace, request+trace, ["--request","0",*ids],
                        ["--request","1"] + ["0"]*41, ["--request","33",*ids]):
                check(head+req, 1, "model:")
            for req in (request, trace, request+trace, request*15):
                check(ghead+warm+req, 1, "model:")
            badfirst = [warm[:-1]+request, warm+["0"]+request,
                        ["--request","1"] + ["0"]*31+request,
                        ["--trace","0"] + ["0"]*31+request,
                        warm[:-1]+["262144"]+request,
                        ["--request","-1"] + ["0"]*31+request]
            for req in badfirst + [[], request, trace, warm, warm+request*16,
                                  warm+["--request","1"] + ["0"]*8,
                                  warm+["--request","1"] + ["0"]*42,
                                  warm+["--request","34",*ids],
                                  warm+["--request","-1",*ids],
                                  warm+request[:-1]+["262144"], warm+trace*9]:
                check(ghead+req, 2, "usage:")
            for req in ([], ["--request"], ["--request","0"], request[:-1],
                        request+trace[:-1], request*17, ["--other","0",*ids],
                        ["--request","1"] + ["0"]*42, ["--request","34",*ids],
                        ["--trace","10",*ids], trace*9):
                check(head+req, 2, "usage:")
            for bad in ("-1", "0a", " 1", "+1", "1.0", "", "2147483648", "9"*50):
                check(head + ["--request",bad,*ids], 2, "usage:")
                check(head + request[:-1] + [bad], 2, "usage:")
            check(head + request[:-1] + ["262144"], 2, "usage:")
            for ctx in ("8", "2049", "0", "-1", "9x", "9"*30):
                check([*base[:2],ctx,*policy,*request], 2, "usage:")
                check([*gbase[:2],ctx,*policy,*warm,*request], 2, "usage:")
            for i in range(4):
                broken = policy.copy()
                broken[i] = (split if policy == paged else paged)[i]
                check([*base,*broken,*request], 2, "usage:")
                check([*gbase,*broken,*warm,*request], 2, "usage:")
        for tag in ("split74-w1","split74-w6","split74-w07","split74-w9","split74-w8x",
                    "paged9728-w7","paged9728-w8","split74-w7","split74-w8"):
            for policy in (split,paged):
                option = [*policy[:2],tag,policy[3]]
                if option not in ordered:
                    check([*base,*option,*request], 2, "usage:")
                    check([*gbase,*option,*warm,*request], 2, "usage:")
        for bad in ([], ["--info","extra"], ["--serve"], ["--target",""], base,
                    ["--guarded-target",""], ["--guarded-target", str(root/"absent.model")]):
            check(bad, 2, "usage:")
        check([*base[:2],"2048",*split,"--request","1",*(["0"]*2048)], 1, "model:")
