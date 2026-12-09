"""
check_keyframe_layout.py - checks h3_layout_build_kf / h3_keyframe_pack_rows (src/dit_scheduler.c) against the
diffusers MiniMax-H3 fl2va layout, rotary embedding, patchify and noise mixing. No model files needed.

  cc -O2 -std=c11 -D_DARWIN_C_SOURCE -Isrc tools/parity/keyframe_layout_test.c src/dit_scheduler.c -o build/keyframe_layout_test
  uv run --with numpy --with torch --with diffusers --with transformers tools/parity/check_keyframe_layout.py build/keyframe_layout_test
"""
import os, subprocess, sys, tempfile, numpy as np, torch
from diffusers.modular_pipelines.minimax_h3 import before_denoise as BD
from diffusers.models.transformers.transformer_minimax_h3 import MiniMaxH3RotaryPosEmbed
from diffusers.schedulers.scheduling_minimax_h3 import MiniMaxH3Scheduler
BIN = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else "build/keyframe_layout_test")
os.chdir(tempfile.mkdtemp(prefix="h3_kf_layout_"))
rope = MiniMaxH3RotaryPosEmbed(16, 10000.0)
ok = True
for (W, H, frames, NT, anchors) in [(384, 256, 39, 103, ("first",)), (384, 256, 39, 103, ("last",)), (640, 384, 124, 97, ("first", "last")),
                                    (384, 256, 39, 50, ()), (640, 384, 73, 211, ("first", "last")), (448, 256, 22, 30, ("last",))]:
    T_lat = ((frames - 5) // 17) * 5 + 2; lat_h, lat_w = H // 16, W // 16; Hp, Wp = lat_h // 2, lat_w // 2
    na = int(round(frames / 24.0 * 40.0)); K = len(anchors)
    a = [1 if x == "last" else 0 for x in anchors] + [0, 0]
    rng = np.random.default_rng(0)
    if K:
        lat = rng.standard_normal((K, 24, lat_h, lat_w)).astype(np.float32); eps = rng.standard_normal(lat.shape).astype(np.float32)
        lat.tofile("t_lat.f32"); eps.tofile("t_eps.f32")
    out = subprocess.run([BIN, str(T_lat), str(Hp), str(Wp), str(2 * na), str(NT), str(K), str(a[0]), str(a[1]), "t"], capture_output=True, text=True)
    S, NV, k_, kr, ks, pad, S0 = map(int, out.stdout.split())
    tags = np.fromfile("t_tags.u8", np.uint8); cos = np.fromfile("t_cos.f32", np.float32).reshape(S, 96); sin = np.fromfile("t_sin.f32", np.float32).reshape(S, 96)
    m2r = np.fromfile("t_m2r.u32", np.uint32)
    # official layout: [text | keyframe conditions | audio | video]
    pos, otags, vidx, aidx, tidx, ncond, _ = BD.MiniMaxH3PrepareLayoutStep.build_packed_sequence(
        torch.ones(NT, dtype=torch.long), T_lat, lat_h, lat_w, na, (1, 2, 2), 2, 2, 0, tuple(anchors))
    oc, os_ = rope(pos); oc, os_ = oc.numpy(), os_.numpy()
    rpf = Hp * Wp
    cond_o = np.arange(NT, NT + K * rpf); aud_o = aidx.numpy(); vid_o = vidx.numpy()[ncond:]
    # engine order: [video (morton) | audio | text | keyframes | pad]
    eng_rows = np.concatenate([np.arange(NV), np.arange(NV, NV + 2 * na), np.arange(NV + 2 * na, NV + 2 * na + NT), np.arange(ks, ks + kr)])
    off_rows = np.concatenate([vid_o[m2r], aud_o, np.arange(NT), cond_o])
    dc = np.abs(cos[eng_rows] - oc[off_rows]).max(); ds = np.abs(sin[eng_rows] - os_[off_rows]).max()
    exp_tags = np.concatenate([np.zeros(NV), np.full(2 * na, 2), np.ones(NT), np.full(kr, 3), np.ones(pad)]).astype(np.uint8)
    tag_ok = np.array_equal(tags, exp_tags) and ncond == kr and ks == NV + 2 * na + NT
    # official tags for the cond rows are 'video' (0): our slot 3 = video weights at the keyframe timestep
    off_tag_ok = bool((otags[cond_o] == 0).all()) if K else True
    rows_ok = True
    if K:
        rows = np.fromfile("t_rows.f32", np.float32).reshape(kr, 96)
        sch = MiniMaxH3Scheduler()
        ref = torch.cat([BD.patchify_video_latents(sch.scale_noise(torch.from_numpy(lat[i:i+1, :, None]), torch.tensor(0.999), torch.from_numpy(eps[i:i+1, :, None])), (1, 2, 2)) for i in range(K)]).numpy()
        rows_ok = np.abs(rows - ref).max() < 1e-6
    # zero-keyframe call must equal the old function bit for bit
    same0 = True
    if K == 0:
        same0 = np.array_equal(tags, np.fromfile("t_tags0.u8", np.uint8)) and np.array_equal(cos, np.fromfile("t_cos0.f32", np.float32).reshape(S0, 96))
    good = dc < 2e-4 and ds < 2e-4 and tag_ok and off_tag_ok and rows_ok and same0 and S % 64 == 0
    ok &= good
    print(f"{'PASS' if good else 'FAIL'} {W}x{H} f={frames} text={NT} anchors={anchors}: S={S} kf_rows={kr} | rope max diff cos {dc:.1e} sin {ds:.1e} | tags {tag_ok} | pack {rows_ok}")
print("ALL PASS" if ok else "FAILURES"); sys.exit(0 if ok else 1)
