# Turns Hugging Face safetensors (single file or sharded model.safetensors.index.json) of a Qwen3
# model into one flat file of raw tensor data.
#   python3 flatten.py /path/to/Qwen3-0.6B/model.safetensors out.bf16 [layout.txt]
#   python3 flatten.py --config /path/to/config.json /path/to/model.safetensors.index.json out.bf16 [layout.txt]
#   python3 flatten.py --model qwen3-4b /path/to/Qwen3-4B out.bf16 [layout.txt]
# Needs only the Python standard library.
#
# The flat file has no header. The reader knows the architecture, so it knows the order:
#   the token embedding [VOCAB, HIDDEN];
#   then for each layer 0..LAYERS-1: input_layernorm.weight [HIDDEN],
#   q_proj [HEADS * HEAD_DIM, HIDDEN], k_proj [KV_HEADS * HEAD_DIM, HIDDEN],
#   v_proj [KV_HEADS * HEAD_DIM, HIDDEN], o_proj [HIDDEN, HEADS * HEAD_DIM],
#   q_norm.weight [HEAD_DIM], k_norm.weight [HEAD_DIM],
#   post_attention_layernorm.weight [HIDDEN], gate_proj [MLP, HIDDEN],
#   up_proj [MLP, HIDDEN], down_proj [HIDDEN, MLP];
#   then the final norm.weight [HIDDEN].
# Every weight is kept as the two bytes of its bf16 value, little-endian, exactly as stored.
# Matrices are row-major in PyTorch's [out, in] layout. Each tensor is padded with zero bytes to a
# multiple of 4096 bytes, so each starts on a page. q_proj, k_proj and v_proj need no padding and
# so lie back to back as one [(HEADS + 2 * KV_HEADS) * HEAD_DIM, HIDDEN] matrix. gate_proj and
# up_proj do the same as one [2 * MLP, HIDDEN] matrix. The shaders use both facts.
#
# The output embedding (lm_head.weight) is not written. The model ties it to the token embedding.
# This script checks that the two tensors in the source are the same bytes and stops if they are not.
import argparse, hashlib, json, os, struct, sys

PAGE = 4096
PRESETS = {
    "qwen3-0.6b": (28, 1024, 16, 8, 128, 3072, 151936),
    "qwen3-4b":   (36, 2560, 32, 8, 128, 9728, 151936),
}

def dims_from_config(path):
    cfg = json.load(open(path))
    if not cfg.get("tie_word_embeddings", True):
        sys.exit("%s: tie_word_embeddings is false (untied lm_head not supported)" % path)
    return (
        int(cfg["num_hidden_layers"]),
        int(cfg["hidden_size"]),
        int(cfg["num_attention_heads"]),
        int(cfg["num_key_value_heads"]),
        int(cfg["head_dim"]),
        int(cfg["intermediate_size"]),
        int(cfg["vocab_size"]),
    )

def wanted(dims):
    """The tensors in file order, as (name in the safetensors file, shape)."""
    layers, hidden, heads, kv_heads, head_dim, mlp, vocab = dims
    yield "model.embed_tokens.weight", [vocab, hidden]
    for l in range(layers):
        p = "model.layers.%d." % l
        yield p + "input_layernorm.weight", [hidden]
        yield p + "self_attn.q_proj.weight", [heads * head_dim, hidden]
        yield p + "self_attn.k_proj.weight", [kv_heads * head_dim, hidden]
        yield p + "self_attn.v_proj.weight", [kv_heads * head_dim, hidden]
        yield p + "self_attn.o_proj.weight", [hidden, heads * head_dim]
        yield p + "self_attn.q_norm.weight", [head_dim]
        yield p + "self_attn.k_norm.weight", [head_dim]
        yield p + "post_attention_layernorm.weight", [hidden]
        yield p + "mlp.gate_proj.weight", [mlp, hidden]
        yield p + "mlp.up_proj.weight", [mlp, hidden]
        yield p + "mlp.down_proj.weight", [hidden, mlp]
    yield "model.norm.weight", [hidden]

class SafetensorsStore:
    """Reads tensors from either a single .safetensors file or a sharded .index.json."""
    def __init__(self, path):
        if os.path.isdir(path):
            idx = os.path.join(path, "model.safetensors.index.json")
            single = os.path.join(path, "model.safetensors")
            path = idx if os.path.exists(idx) else single
        self.files = {}
        self.meta = {}
        if path.endswith(".index.json"):
            base_dir = os.path.dirname(os.path.abspath(path))
            index = json.load(open(path))
            shards = sorted(set(index["weight_map"].values()))
            for shard in shards:
                self._load_shard(os.path.join(base_dir, shard))
        else:
            self._load_shard(path)

    def _load_shard(self, path):
        f = open(path, "rb")
        n = struct.unpack("<Q", f.read(8))[0]
        head = json.loads(f.read(n))
        base = 8 + n
        self.files[path] = f
        for name, info in head.items():
            if name == "__metadata__":
                continue
            if name in self.meta:
                sys.exit("duplicate tensor %s across shards" % name)
            self.meta[name] = (f, base, info)

    def __contains__(self, name):
        return name in self.meta

    def keys(self):
        return self.meta.keys()

    def info(self, name):
        return self.meta[name][2]

    def read(self, name):
        f, base, info = self.meta[name]
        a, b = info["data_offsets"]
        f.seek(base + a)
        return f.read(b - a)

    def close(self):
        for f in self.files.values():
            f.close()

def main():
    ap = argparse.ArgumentParser(description="Flatten Qwen3 safetensors into one 4 KiB-aligned bf16 file.")
    ap.add_argument("--config", help="Hugging Face config.json for model dimensions")
    ap.add_argument("--model", choices=sorted(PRESETS), help="Built-in model preset (default: qwen3-0.6b)")
    ap.add_argument("src", help="Path to model.safetensors, model.safetensors.index.json, or model directory")
    ap.add_argument("dst", help="Output .bf16 file path")
    ap.add_argument("layout", nargs="?", help="Optional layout summary file path")
    args = ap.parse_args()

    if args.config and args.model:
        sys.exit("pass at most one of --config and --model")
    if args.config:
        dims = dims_from_config(args.config)
    elif args.model:
        dims = PRESETS[args.model]
    else:
        dims = PRESETS["qwen3-0.6b"]

    store = SafetensorsStore(args.src)
    try:
        # The tied output embedding: same bytes as the token embedding, or we stop.
        if "lm_head.weight" in store:
            same = hashlib.sha256(store.read("lm_head.weight")).digest() == \
                   hashlib.sha256(store.read("model.embed_tokens.weight")).digest()
            if not same:
                sys.exit("lm_head.weight differs from model.embed_tokens.weight: not tied")
            tied = "lm_head.weight is in the source file and is byte for byte the token embedding"
        else:
            tied = "lm_head.weight is not in the source file: the token embedding is the only copy"

        used = set()
        lines = ["%-52s %-14s %12s %12s" % ("name", "shape", "byte offset", "byte length")]
        with open(args.dst, "wb") as out:
            sha = hashlib.sha256()
            off = 0
            for name, shape in wanted(dims):
                if name not in store:
                    sys.exit("missing tensor: %s" % name)
                t = store.info(name)
                if t["dtype"] != "BF16" or t["shape"] != shape:
                    sys.exit("%s: expected BF16 %s, found %s %s" % (name, shape, t["dtype"], t["shape"]))
                data = store.read(name)
                count = 1
                for d in shape:
                    count *= d
                if len(data) != 2 * count:
                    sys.exit("%s: wrong length" % name)
                pad = b"\0" * (-len(data) % PAGE)
                out.write(data); out.write(pad)
                sha.update(data); sha.update(pad)
                lines.append("%-52s %-14s %12d %12d" % (name, "x".join(map(str, shape)), off, len(data)))
                off += len(data) + len(pad)
                used.add(name)

        left = sorted(set(store.keys()) - used - {"lm_head.weight"})
        if left:
            sys.exit("tensors in the source file that the flat file leaves out: %s" % left)
    finally:
        store.close()

    lines.append("")
    lines.append("total bytes: %d" % off)
    lines.append("sha256: %s" % sha.hexdigest())
    lines.append(tied)
    lines.append("each tensor is padded with zero bytes to a multiple of %d" % PAGE)
    text = "\n".join(lines) + "\n"
    sys.stdout.write(text)
    if args.layout:
        open(args.layout, "w").write(text)

if __name__ == "__main__":
    main()
