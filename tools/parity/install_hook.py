#!/usr/bin/env python3
"""
install_hook.py - add (or remove) the parity dump hook in src/h3_runner.mm.

The hook is five small insertions that call the functions in src/h3_parity_dump.h. It does nothing
unless h3_t6000 is started with --parity-dir. Insertions are placed by anchor line, not by line
number, so this keeps working while the runner is being edited. If any anchor is missing or
ambiguous the file is left untouched.

    install_hook.py              install (no-op if already installed)
    install_hook.py --check      report what would happen, change nothing
    install_hook.py --uninstall  remove exactly the inserted lines
"""
from __future__ import annotations

import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RUNNER = os.path.join(ROOT, "src", "h3_runner.mm")
HEADER = os.path.join(ROOT, "src", "h3_parity_dump.h")

# (anchor line, inserted text, "after" | "before")
EDITS = [
    ('#include "h3_block.h"\n',
     '#include "h3_parity_dump.h"\n',
     "after"),
    ('        int debug_layers = 0;\n',
     '        // tools/parity: dump one block\'s inputs and output for the offline real-weight reference check\n'
     '        const char *parity_dir = NULL;\n'
     '        int parity_step = 0;\n'
     '        uint64_t parity_blocks = 0ULL;\n',
     "after"),
    ('            else if (strcmp(argv[i], "--debug") == 0)                         debug_layers = 1;\n',
     '            else if (strcmp(argv[i], "--parity-dir") == 0    && i + 1 < argc) parity_dir    = argv[++i];\n'
     '            else if (strcmp(argv[i], "--parity-step") == 0   && i + 1 < argc) parity_step   = atoi(argv[++i]);\n'
     '            else if (strcmp(argv[i], "--parity-blocks") == 0 && i + 1 < argc) parity_blocks = h3_parity_parse_blocks(argv[++i]);\n',
     "after"),
    ('                H3BlockProfile bp = {};\n',
     '                H3ParityMeta pmeta = {};\n'
     '                const int parity_now = (parity_dir != NULL && (int)step == parity_step && l < 64u &&\n'
     '                                        ((parity_blocks >> l) & 1ULL) != 0ULL &&\n'
     '                                        !(step_taylor_skip && l >= 8u && l <= 31u));\n'
     '                if (parity_now) {\n'
     '                    pmeta.step = step; pmeta.block = l; pmeta.num_steps = steps;\n'
     '                    pmeta.seq_len = S; pmeta.valid_seq = validS;\n'
     '                    pmeta.num_video = NV; pmeta.num_audio = N_audio; pmeta.num_text = T_text;\n'
     '                    pmeta.mod_slots = engine.modSlots; pmeta.quant_type = hdr.quant_type;\n'
     '                    pmeta.adaln_rank = hdr.adaln_rank; pmeta.apply_hadamard = hdr.apply_hadamard;\n'
     '                    pmeta.sparse_topk = (l < 6u || l >= 44u) ? 0u : topk;\n'
     '                    pmeta.ane_active = engine.aneActive ? 1u : 0u;\n'
     '                    pmeta.width = width; pmeta.height = height; pmeta.num_frames = num_frames;\n'
     '                    pmeta.hidden = H3_HIDDEN_SIZE;\n'
     '                    pmeta.t_video = t_v; pmeta.t_audio = t_a; pmeta.t_bg = t_slot3;\n'
     '                    pmeta.sigma_v = sig_v; pmeta.sigma_a = sig_a; pmeta.shift_v = shift_v; pmeta.shift_a = shift_a;\n'
     '                    h3_parity_dump_pre(parity_dir, &pmeta, bufH.contents, bufMod.contents, bufIdx.contents,\n'
     '                                       bufCos.contents, bufSin.contents);\n'
     '                }\n',
     "before"),
    ('                last_hgpu    = bp.attn_gpu_heads;\n',
     '                if (parity_now) h3_parity_dump_post(parity_dir, &pmeta, bufH.contents);\n',
     "after"),
]


def write_atomic(path: str, text: str) -> None:
    tmp = path + ".parity_tmp"
    with open(tmp, "w") as f:
        f.write(text)
    os.replace(tmp, path)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--uninstall", action="store_true")
    ap.add_argument("--runner", default=RUNNER, help=argparse.SUPPRESS)
    args = ap.parse_args()

    if not os.path.exists(HEADER) and args.runner == RUNNER:
        print(f"[install_hook] missing {HEADER}", file=sys.stderr)
        return 1
    with open(args.runner) as f:
        src = f.read()
    installed = [src.count(ins) for _, ins, _ in EDITS]

    if args.uninstall:
        if not any(installed):
            print("[install_hook] hook is not installed; nothing to do")
            return 0
        if any(n > 1 for n in installed):
            print("[install_hook] an inserted snippet appears more than once; not touching the file", file=sys.stderr)
            return 1
        for _, ins, _ in EDITS:
            src = src.replace(ins, "")
        if args.check:
            print("[install_hook] --check: would remove the hook")
            return 0
        write_atomic(args.runner, src)
        print(f"[install_hook] removed the hook from {args.runner}")
        return 0

    if all(n == 1 for n in installed):
        print("[install_hook] hook already installed")
        return 0
    if any(installed):
        print("[install_hook] hook is partly installed (the runner changed underneath it). Run --uninstall, then install again.",
              file=sys.stderr)
        return 1
    for anchor, _, _ in EDITS:
        n = src.count(anchor)
        if n != 1:
            print(f"[install_hook] anchor found {n} times, expected exactly 1; not touching the file:\n    {anchor.strip()}",
                  file=sys.stderr)
            return 1
    for anchor, ins, where in EDITS:
        src = src.replace(anchor, anchor + ins if where == "after" else ins + anchor)
    if args.check:
        print("[install_hook] --check: all 5 anchors found; would install the hook")
        return 0
    write_atomic(args.runner, src)
    print(f"[install_hook] installed the hook in {args.runner} (rebuild with: make build/h3_t6000)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
