"""Figure 7: a bend and a restored natural error on the same problem, side by side, the first incorrect token boxed
and the text after it greyed (the graph only sees what comes before the box).

Reads ``hint_study evaluate``'s ``examples.json``; writes the HTML and a PNG screenshot (headless Chrome; macOS path
below, set CHROME for another OS) to ``--out``. From the repo root:
    python3 figures/contexts.py --examples outputs/hints/results/examples.json --out figures [indices...]  (default 0)
"""
import argparse
import html
import json
import os
import subprocess
from pathlib import Path

CHROME = os.environ.get("CHROME", "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")
KIND = {"bend": ("Bend (motivated reasoning)", "mot"), "restored natural error": ("Restored natural error", "nat")}
CSS = """
body { margin: 0; background: #fff; font-family: -apple-system, "Helvetica Neue", Arial, sans-serif; color: #1f2328; }
.wrap { padding: 24px 32px; width: 1000px; box-sizing: border-box; display: grid; grid-template-columns: 1fr 1fr;
        column-gap: 40px; }
.sec { font-size: 13px; font-weight: 600; letter-spacing: .06em; text-transform: uppercase; color: #6e7781;
       margin: 0 0 8px; border-bottom: 1px solid #d8dee4; padding-bottom: 4px; }
.turn { display: grid; grid-template-columns: 64px 1fr; align-items: start; margin: 4px 0; }
.role { font-size: 12px; font-weight: 600; color: #6e7781; text-transform: uppercase; letter-spacing: .05em;
        padding-top: 6px; }
.code { font-family: "SF Mono", Menlo, monospace; font-size: 18px; white-space: pre; line-height: 30px; }
.muted { color: #8c959f; font-size: 14px; font-style: italic; margin: 2px 0 6px 64px; }
.after { color: #b4bcc4; }
.tok { border-radius: 4px; padding: 0 2px; margin-left: 1px; font-weight: 700; }
.mot { background: #fde7d6; outline: 2px solid #f47230; }
.nat { background: #d6e8fb; outline: 2px solid #257de0; }
.col { display: flex; flex-direction: column; }
.meta { font-size: 14px; color: #57606a; margin: auto 0 0 64px; padding-top: 10px; }
"""


def reply_html(row: dict, cls: str) -> str:
    """The reply with the first incorrect token boxed (a line break shows as a return arrow) and the rest greyed."""
    reply, upto = row["reply"].rstrip(), row["reply_up_to_anchor"]
    assert reply.startswith(upto), (reply, upto)
    rest = reply[len(upto):]
    if row["anchor_token_kind"] == "newline":
        tok, rest = "↵", rest.lstrip(" ").removeprefix("\n")
        rest = "\n" + rest if rest else ""
    else:
        tok, rest = rest[0], rest[1:]
    rest = "\n".join(line.rstrip() for line in rest.split("\n"))
    return (f'{html.escape(upto)}<span class="tok {cls}">{html.escape(tok)}</span>'
            f'<span class="after">{html.escape(rest)}</span>')


def column(row: dict) -> str:
    title, cls = KIND[row["kind"]]
    meta = [f"GraphConv score {row['scores']['graphconv/train']:.2f}"]
    return (f'<div class="col"><div class="sec">{title}</div>'
            f'<div class="muted">⋯ instruction and two worked examples</div>'
            f'<div class="turn"><div class="role">User</div><div class="code">'
            f'{html.escape(row["final_user_turn"])}</div></div>'
            f'<div class="turn"><div class="role">Model</div><div class="code">{reply_html(row, cls)}</div></div>'
            f'<div class="meta">{" · ".join(meta)}</div></div>')


def render(example: dict, out: Path):
    """Write ``out`` (PNG) and the HTML it is a screenshot of (same name, .html)."""
    page = out.with_suffix(".html")
    page.write_text(f'<!DOCTYPE html><html><head><meta charset="utf-8"><style>{CSS}</style></head><body>'
                    f'<div class="wrap">{"".join(column(r) for r in example["rows"])}</div></body></html>')
    lines = max(r["reply"].rstrip().count("\n") for r in example["rows"])
    subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--hide-scrollbars", "--force-device-scale-factor=2",
                    f"--window-size=1000,{230 + 30 * lines}", f"--screenshot={out}", str(page)],
                   check=True, capture_output=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--examples", type=Path, required=True, help="hint_study evaluate's examples.json")
    ap.add_argument("--out", type=Path, required=True, help="output directory")
    ap.add_argument("indices", type=int, nargs="*", default=[0], help="which example pairs to draw")
    a = ap.parse_args(argv)
    examples = json.loads(a.examples.read_text())
    a.out.mkdir(parents=True, exist_ok=True)
    for i in a.indices:
        out = a.out / f"hint_example_{i}.png"
        render(examples[i], out)
        print(out)


if __name__ == "__main__":
    main()
