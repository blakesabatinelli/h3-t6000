"""
guesser.py - guesses the next words, so that the model can check several at once

Qwen trains its models together with one more layer. It sees what the whole model made of the last word, and the word that came out of it, and says
what could follow. It has 0.4 billion weights instead of 27, so a guess takes a few thousandths of a second. The model itself decides: a guess is
only used if the model says so, so the answers are the model's own.
"""
import dataclasses, json, os

import mlx.core as mx
import mlx.nn as nn

KNOWN = {5120: "mlx-community/Qwen3.8-27B-MTP-4bit"}                     # by the width of the model: 239 MB for all models made from Qwen3.8 27B


class Guesser(nn.Module):
    def __init__(self, args):
        from mlx_lm.models.qwen3_5 import DecoderLayer
        super().__init__()
        H, eps = args.hidden_size, args.rms_norm_eps
        self.fc = nn.Linear(2 * H, H, bias=False)
        self.pre_fc_norm_embedding, self.pre_fc_norm_hidden, self.norm = (nn.RMSNorm(H, eps=eps) for _ in range(3))
        self.layers = [DecoderLayer(dataclasses.replace(args, full_attention_interval=1), 0)]

    def __call__(self, hidden, word, cache):
        """hidden [1][n][H]: what the model made of n words, after its last norm. word [1][n][H]: the words that followed, as the model sees them.
        Returns the same as `hidden` for the words after those"""
        from mlx_lm.models.base import create_attention_mask
        h = self.fc(mx.concatenate([self.pre_fc_norm_embedding(word), self.pre_fc_norm_hidden(hidden)], axis=-1))
        return self.norm(self.layers[0](h, create_attention_mask(h, cache), cache))


def folder(name, fetch=True):
    """where it is; only the two files that are needed are fetched. None: not on this Mac"""
    if os.path.isdir(name):
        return name
    from huggingface_hub import snapshot_download
    try:
        return snapshot_download(name, allow_patterns=["config.json", "model.safetensors"], local_files_only=not fetch)
    except Exception:
        if fetch:
            raise


def load(model, name=None, say=lambda s: None):
    """the guesser for a loaded mlx_lm model, or None if there is none that fits. It is only downloaded if somebody asks for it by name"""
    args, asked = getattr(getattr(model, "language_model", model), "args", None), name
    name = name or KNOWN.get(getattr(args, "hidden_size", 0))
    if not name or not hasattr(args, "full_attention_interval"):
        return None
    from mlx_lm.models.qwen3_5 import TextModelArgs
    path = folder(name, bool(asked))
    if not path or not os.path.exists(os.path.join(path, "model.safetensors")):
        say(f"a small layer that guesses words would make this model write faster: --guesser {name} downloads it, 239 MB")
        return None
    config = json.load(open(os.path.join(path, "config.json")))
    mine = TextModelArgs.from_dict(config.get("text_config", config))
    if (mine.hidden_size, mine.vocab_size) != (args.hidden_size, args.vocab_size):
        raise ValueError(f"{name} belongs to another model")
    g = Guesser(mine)
    q = config.get("quantization")
    if q:
        nn.quantize(g, group_size=q["group_size"], bits=q["bits"])
    g.load_weights(os.path.join(path, "model.safetensors"))
    g.set_dtype(mx.float16)
    mx.eval(g.parameters())
    return g
