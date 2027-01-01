"""qwen4_mtp_metal_gguf.py on a tiny qwen4exp GGUF: names, splits, the norm fold undone, and the experts' bytes."""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import qwen4_mtp_metal_gguf as M  # noqa: E402
import gguf  # noqa: E402

N, FF, NE, HC, LR, TRUNK = 64, 32, 3, 4, 32, 2
B = f"blk.{TRUNK}."


def source(path: Path, n_mtp: int = 1) -> dict:
    rng = np.random.default_rng(7)
    w = gguf.GGUFWriter(str(path), arch="qwen4exp")
    for k, v in (("block_count", TRUNK + 1), ("nextn_predict_layers", n_mtp), ("embedding_length", N), ("expert_count", NE),
                 ("expert_feed_forward_length", FF), ("hyper_connection.count", HC), ("hyper_connection.low_rank", LR)):
        w.add_uint32("qwen4exp." + k, v)
    t = {}

    def f32(name, *shape):
        t[name] = rng.standard_normal(shape).astype(np.float32)
        w.add_tensor(B + name, t[name])
    f32("nextn.eh_proj.weight", N, 2 * N)
    for name, size in (("nextn.enorm", N), ("nextn.hnorm", HC * N), ("nextn.hc_head_norm", HC * N), ("hc_attn_norm", HC * N), ("hc_ffn_norm", HC * N),
                       ("attn_q_norm", 16), ("attn_k_norm", 16), ("indexer.q_norm", 8), ("indexer.k_norm", 8)):
        f32(name + ".weight", size)
    f32("nextn.hc_head_down.weight", LR, HC * N)
    f32("nextn.hc_head_up.weight", HC * N, LR)
    for x in ("hc_attn", "hc_ffn"):
        f32(x + "_down_inject.weight", LR + HC, HC * N)
        f32(x + "_up.weight", HC * N, LR)
    for name, r, c in (("attn_q", 128, N), ("attn_k", 32, N), ("attn_v", 32, N), ("attn_output", N, 64), ("indexer.q_proj", 32, N), ("indexer.k_proj", 8, N),
                       ("ffn_gate_inp", NE, N), ("ffn_gate_shexp", FF, N), ("ffn_up_shexp", FF, N), ("ffn_down_shexp", N, FF)):
        f32(name + ".weight", r, c)
    f32("ffn_gate_inp_shexp.weight", N)
    for name, r, c in (("ffn_gate_exps", FF, N), ("ffn_up_exps", FF, N), ("ffn_down_exps", N, FF)):
        t[name] = gguf.quants.quantize(rng.standard_normal((NE, r, c)).astype(np.float32), M.Q.Q8_0)
        w.add_tensor(B + name + ".weight", t[name], raw_dtype=M.Q.Q8_0)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return t


class Convert(unittest.TestCase):
    def test_layout(self):
        with tempfile.TemporaryDirectory() as d:
            src, out = Path(d) / "m.gguf", Path(d) / "mtp" / "mtp-q2_0.gguf"
            t = source(src)
            self.assertEqual(M.convert(src, out), 31)
            self.assertEqual([p.name for p in out.parent.iterdir()], [out.name])      # no .part left behind
            r = {x.name: x for x in gguf.GGUFReader(str(out)).tensors}

            def bf16(name):
                return gguf.quants.dequantize(np.asarray(r[name].data), M.Q.BF16)

            def near(a, b):
                np.testing.assert_allclose(a, b, rtol=2 ** -8, atol=1e-30)
            eh = t["nextn.eh_proj.weight"]
            near(bf16("mtp.fc_embedding.weight"), eh[:, :N])
            near(bf16("mtp.fc_hidden.weight"), eh[:, N:])
            di = t["hc_ffn_down_inject.weight"]
            near(bf16(M.L0 + "mlp_hyper_connection.input_mix_weight_down.weight"), di[:LR])
            near(bf16(M.L0 + "mlp_hyper_connection.block_inject_weight.weight"), di[LR:])
            near(bf16(M.L0 + "self_attn.indexer.index_qk_proj.weight"), np.concatenate([t["indexer.q_proj.weight"], t["indexer.k_proj.weight"]]))
            np.testing.assert_allclose(np.asarray(r["mtp.pre_fc_norm_hidden.weight"].data) + 1, t["nextn.hnorm.weight"], atol=1e-6)
            gu = r[M.L0 + "mlp.experts.gate_up_proj"]
            self.assertEqual((gu.tensor_type, list(map(int, gu.shape))), (M.Q.Q8_0, [N, 2 * FF, NE]))
            got = np.asarray(gu.data).reshape(NE, 2, -1)
            for e in range(NE):
                np.testing.assert_array_equal(got[e, 0], t["ffn_gate_exps"][e].reshape(-1))
                np.testing.assert_array_equal(got[e, 1], t["ffn_up_exps"][e].reshape(-1))
            np.testing.assert_array_equal(np.asarray(r[M.L0 + "mlp.experts.down_proj"].data).reshape(-1), t["ffn_down_exps"].reshape(-1))

    def test_no_draft_layer(self):
        with tempfile.TemporaryDirectory() as d:
            source(Path(d) / "m.gguf", n_mtp=0)
            with self.assertRaisesRegex(ValueError, "no MTP block"):
                M.convert(Path(d) / "m.gguf", Path(d) / "o.gguf")


if __name__ == "__main__":
    unittest.main()
