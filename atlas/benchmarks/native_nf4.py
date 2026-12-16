"""Experimental NF4 donor for in-process training. No shared KV artifacts."""
import json

import torch

from atlas.kv_reader import CHAT_SINK_PREFIX, NativeKvReader, register_masked_sdpa


class NativeNF4Reader(NativeKvReader):
    def __init__(self, snapshot_path, *, device):
        super().__init__(snapshot_path, device=device, sink_prefix=CHAT_SINK_PREFIX)
        try:
            if self.model.config.model_type != "qwen3" or self.hidden_size != 4096 or self.n_layers != 36:
                raise ValueError("expected Qwen3-8B")
            for layer in self.model.model.layers:
                attn = layer.self_attn
                for proj in (attn.q_proj, attn.k_proj, attn.v_proj, attn.o_proj,
                             layer.mlp.up_proj, layer.mlp.down_proj, layer.mlp.gate_proj):
                    state = getattr(proj.weight, "quant_state", None)
                    if (state is None or state.quant_type != "nf4" or not state.nested
                            or proj.compute_dtype != torch.bfloat16 or proj.bias is not None):
                        raise ValueError("expected bias-free double NF4 with BF16 compute")
            self.model.requires_grad_(False)
        except Exception:
            self.close()
            raise

    def _load_model(self):
        from accelerate import init_empty_weights
        from transformers import GenerationConfig, Qwen3Config, Qwen3ForCausalLM

        root = self.snapshot_path
        if torch.device(self.device).type != "cpu":
            raise ValueError("streaming loader is CPU-only")
        cfg = Qwen3Config.from_pretrained(root, local_files_only=True)
        cfg._attn_implementation = register_masked_sdpa()
        with init_empty_weights(include_buffers=False):
            model = Qwen3ForCausalLM(cfg)
        model.generation_config = GenerationConfig.from_pretrained(root, local_files_only=True)
        return _pack_cpu(model, root)

    @property
    def fingerprint(self):
        raise RuntimeError("private NF4 reader cannot share dense bank fingerprints")


def _pack_cpu(model, root, prefix=""):
    from bitsandbytes.nn import Linear4bit, Params4bit
    from safetensors import safe_open

    index = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
    if prefix:
        index = {k[len(prefix):]: v for k, v in index.items() if k.startswith(prefix)}
    expected = dict(model.named_parameters())
    if expected.keys() != index.keys():
        raise ValueError("incomplete donor inventory")
    # Drop each mapping before opening the next tensor. Keep only the
    # embedding, head and norms in BF16. Rotary buffers stay FP32.
    for key, param in expected.items():
        with safe_open(root / index[key], framework="pt", device="cpu") as stream:
            value = stream.get_tensor(prefix + key)
            if value.shape != param.shape or value.dtype != torch.bfloat16:
                raise ValueError(f"unexpected donor tensor {key}")
            path, name = key.rsplit(".", 1)
            module = model.get_submodule(path)
            if isinstance(module, torch.nn.Linear) and path != "lm_head":
                if module.bias is not None or name != "weight":
                    raise ValueError("expected bias-free Qwen3 projections")
                layer = Linear4bit(module.in_features, module.out_features, bias=False, device="meta",
                                   compute_dtype=torch.bfloat16, quant_type="nf4", compress_statistics=True)
                layer.weight = Params4bit(value, requires_grad=False, module=layer,
                                          compress_statistics=True, quant_type="nf4").to("cpu")
                model.set_submodule(path, layer)
            else:
                setattr(module, name, torch.nn.Parameter(value.clone(), requires_grad=False))
            del value
    return model
