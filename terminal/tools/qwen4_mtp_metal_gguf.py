"""qwen4_mtp_metal_gguf.py - the in-file MTP block of a Qwen4-35B-A3B GGUF (blk.<trunk>.*) -> the mtp-q2_0.gguf the Metal
engine's draft layer reads.

Most community GGUFs of Qwen4-35B-A3B carry the draft layer as their last block.  qwen4_mtp_rt.py turns it into the rt/ folder of
the CUDA drafter; the Metal window (Window::mtp_load) reads a GGUF with the checkpoint's tensor names instead.  This writes that
file, so a Mac drafts from the model it already has, with no MTP.strata download:

    python terminal/tools/qwen4_mtp_metal_gguf.py --gguf <model shard 1> --out <D>/mtp/mtp-q2_0.gguf

(the engine finds it as <dir>/mtp-q2_0.gguf beside the rt folder given to --mtp, or through STRATA_METAL_MTP_GGUF.)

  * routed experts: the GGUF's own blocks, byte for byte ([gate rows | up rows] per expert, then down), never requantized;
  * projections and hyper-connection matrices: BF16 (the loader makes its Q8_0 copies from BF16);
  * norms: F32 minus 1, because llama.cpp's conversion folded Gemma's (1 + w) and the loader folds it again.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
from _paths import add_gguf_py  # noqa: E402

add_gguf_py()
import gguf  # noqa: E402
from gguf import quants  # noqa: E402

L0 = "mtp.layers.0."
Q = gguf.GGMLQuantizationType


def dequant(t, shape: tuple[int, ...]) -> np.ndarray:
    data = np.asarray(t.data)
    a = data if t.tensor_type == Q.F32 else quants.dequantize(data, t.tensor_type)
    a = np.ascontiguousarray(a, dtype=np.float32)
    if a.size != int(np.prod(shape)):
        raise ValueError(f"{t.name}: {a.size} values, expected {shape}")
    if not np.isfinite(a).all():
        raise ValueError(f"{t.name}: non-finite values")
    return a.reshape(shape)


def interleave_gate_up(gate: np.ndarray, up: np.ndarray, ne: int) -> np.ndarray:
    """[NE, FF * row] x 2 (raw bytes) -> [NE, 2 * FF * row]: each expert's gate rows, then its up rows."""
    return np.concatenate([gate.reshape(ne, -1), up.reshape(ne, -1)], axis=1)


def tensors(reader):
    """Yield (name, kind, array): kind "f32" / "bf16" (float32 arrays) or a GGML type (raw bytes, rows last)."""
    meta = {k: f.contents() for k, f in reader.fields.items() if not k.startswith("GGUF.")}
    if meta.get("general.architecture") != "qwen4exp":
        raise ValueError(f"expected a qwen4exp GGUF, got {meta.get('general.architecture')!r}")
    p = "qwen4exp."
    n_mtp = int(meta.get(p + "nextn_predict_layers", 0) or 0)
    if n_mtp < 1:
        raise ValueError("this GGUF has no MTP block (nextn_predict_layers is 0)")
    b = f"blk.{int(meta[p + 'block_count']) - n_mtp}."
    T = {t.name[len(b):]: t for t in reader.tensors if t.name.startswith(b)}
    N, NE = int(meta[p + "embedding_length"]), int(meta[p + "expert_count"])
    FF = int(meta[p + "expert_feed_forward_length"])
    HC, LR = int(meta[p + "hyper_connection.count"]), int(meta[p + "hyper_connection.low_rank"])
    HN = HC * N

    def t(name):
        if name not in T:
            raise KeyError(f"missing MTP tensor {b}{name}")
        return T[name]

    def rows(name):                       # the GGUF's own row count; the columns follow from the shape
        s = [int(x) for x in t(name).shape]
        return dequant(t(name), (s[1], s[0]))

    def norm(name):
        return dequant(t(name), (int(t(name).shape[0]),)) - np.float32(1.0)

    eh = dequant(t("nextn.eh_proj.weight"), (N, 2 * N))
    yield "mtp.fc_embedding.weight", "bf16", eh[:, :N]
    yield "mtp.fc_hidden.weight", "bf16", eh[:, N:]
    yield "mtp.pre_fc_norm_embedding.weight", "f32", norm("nextn.enorm.weight")
    yield "mtp.pre_fc_norm_hidden.weight", "f32", norm("nextn.hnorm.weight")
    mix = "mtp.hyper_connection_mixer."
    yield mix + "hc_norm.weight", "f32", norm("nextn.hc_head_norm.weight")
    yield mix + "input_mix_weight_down.weight", "bf16", rows("nextn.hc_head_down.weight")
    yield mix + "input_mix_weight_up.weight", "bf16", rows("nextn.hc_head_up.weight")
    for dst, src in (("attn_hyper_connection.", "hc_attn"), ("mlp_hyper_connection.", "hc_ffn")):
        di = dequant(t(src + "_down_inject.weight"), (LR + HC, HN))
        yield L0 + dst + "hc_norm.weight", "f32", norm(src + "_norm.weight")
        yield L0 + dst + "input_mix_weight_down.weight", "bf16", di[:LR]
        yield L0 + dst + "block_inject_weight.weight", "bf16", di[LR:]
        yield L0 + dst + "input_mix_weight_up.weight", "bf16", rows(src + "_up.weight")
    for dst, src in (("q_proj", "attn_q"), ("k_proj", "attn_k"), ("v_proj", "attn_v"), ("o_proj", "attn_output")):
        yield L0 + f"self_attn.{dst}.weight", "bf16", rows(src + ".weight")
    yield L0 + "self_attn.q_norm.weight", "f32", norm("attn_q_norm.weight")
    yield L0 + "self_attn.k_norm.weight", "f32", norm("attn_k_norm.weight")
    yield L0 + "self_attn.indexer.index_qk_proj.weight", "bf16", np.concatenate([rows("indexer.q_proj.weight"), rows("indexer.k_proj.weight")])
    yield L0 + "self_attn.indexer.q_layernorm.weight", "f32", norm("indexer.q_norm.weight")
    yield L0 + "self_attn.indexer.k_layernorm.weight", "f32", norm("indexer.k_norm.weight")
    yield L0 + "mlp.gate.weight", "bf16", dequant(t("ffn_gate_inp.weight"), (NE, N))
    yield L0 + "mlp.shared_expert_gate.weight", "bf16", dequant(t("ffn_gate_inp_shexp.weight"), (1, N))
    for dst, src in (("gate_proj", "ffn_gate_shexp"), ("up_proj", "ffn_up_shexp"), ("down_proj", "ffn_down_shexp")):
        yield L0 + f"mlp.shared_expert.{dst}.weight", "bf16", rows(src + ".weight")
    g, u, d = t("ffn_gate_exps.weight"), t("ffn_up_exps.weight"), t("ffn_down_exps.weight")
    if g.tensor_type != u.tensor_type:
        raise ValueError(f"gate and up experts differ in type: {g.tensor_type.name} / {u.tensor_type.name}")

    def raw(x):
        return np.asarray(x.data).view(np.uint8)
    yield L0 + "mlp.experts.gate_up_proj", g.tensor_type, interleave_gate_up(raw(g), raw(u), NE).reshape(NE, 2 * FF, -1)
    yield L0 + "mlp.experts.down_proj", d.tensor_type, raw(d).reshape(NE, N, -1)


def convert(src: Path, out: Path) -> int:
    reader = gguf.GGUFReader(str(src))
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".part")
    w = gguf.GGUFWriter(str(tmp), arch="qwen4exp")
    w.data_alignment = 16384
    w.add_key_value("general.alignment", 16384, gguf.GGUFValueType.UINT32)
    w.add_key_value("qwen4exp.mtp_tag", "in-file", gguf.GGUFValueType.STRING)
    n = 0
    for name, kind, a in tensors(reader):
        if kind == "f32":
            w.add_tensor(name, np.ascontiguousarray(a, dtype=np.float32))
        elif kind == "bf16":
            a = np.ascontiguousarray(a, dtype=np.float32)
            b = np.ascontiguousarray(quants.quantize(a, Q.BF16)).view(np.uint8).reshape(a.shape[:-1] + (2 * a.shape[-1],))
            w.add_tensor(name, b, raw_dtype=Q.BF16)
        else:
            w.add_tensor(name, np.ascontiguousarray(a), raw_dtype=kind)
        n += 1
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    tmp.replace(out)                      # a stopped run never leaves half a file under the name the engine opens
    return n


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--gguf", required=True, type=Path, help="shard 1 of the model (the one that holds the last block)")
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args(argv)
    n = convert(a.gguf, a.out)
    print(f"wrote {a.out}: {n} tensors, {a.out.stat().st_size / 1e6:.0f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
