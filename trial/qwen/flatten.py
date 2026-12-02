# Turns the Hugging Face safetensors file of Qwen/Qwen3-0.6B into one flat file of raw tensor data.
#   python3 flatten.py /path/to/Qwen3-0.6B/model.safetensors out.bf16 [layout.txt]
# Needs only the Python standard library.
#
# The flat file has no header. The reader knows the architecture, so it knows the order:
#   the token embedding [151936, 1024];
#   then for each layer 0..27: input_layernorm.weight [1024], q_proj [2048, 1024],
#   k_proj [1024, 1024], v_proj [1024, 1024], o_proj [1024, 2048], q_norm.weight [128],
#   k_norm.weight [128], post_attention_layernorm.weight [1024], gate_proj [3072, 1024],
#   up_proj [3072, 1024], down_proj [1024, 3072];
#   then the final norm.weight [1024].
# Every weight is kept as the two bytes of its bf16 value, little-endian, exactly as stored.
# Matrices are row-major in PyTorch's [out, in] layout. Each tensor is padded with zero bytes to a
# multiple of 4096 bytes, so each starts on a page. q_proj, k_proj and v_proj need no padding and
# so lie back to back as one [4096, 1024] matrix. gate_proj and up_proj do the same as one
# [6144, 1024] matrix. The shaders use both facts.
#
# The output embedding (lm_head.weight) is not written. The model ties it to the token embedding.
# This script checks that the two tensors in the file are the same bytes and stops if they are not.
import sys, json, struct, hashlib

PAGE = 4096
LAYERS, HIDDEN, HEADS, KV_HEADS, HEAD_DIM, MLP, VOCAB = 28, 1024, 16, 8, 128, 3072, 151936

def wanted():
    """The tensors in file order, as (name in the safetensors file, shape)."""
    yield "model.embed_tokens.weight", [VOCAB, HIDDEN]
    for l in range(LAYERS):
        p = "model.layers.%d." % l
        yield p + "input_layernorm.weight", [HIDDEN]
        yield p + "self_attn.q_proj.weight", [HEADS * HEAD_DIM, HIDDEN]
        yield p + "self_attn.k_proj.weight", [KV_HEADS * HEAD_DIM, HIDDEN]
        yield p + "self_attn.v_proj.weight", [KV_HEADS * HEAD_DIM, HIDDEN]
        yield p + "self_attn.o_proj.weight", [HIDDEN, HEADS * HEAD_DIM]
        yield p + "self_attn.q_norm.weight", [HEAD_DIM]
        yield p + "self_attn.k_norm.weight", [HEAD_DIM]
        yield p + "post_attention_layernorm.weight", [HIDDEN]
        yield p + "mlp.gate_proj.weight", [MLP, HIDDEN]
        yield p + "mlp.up_proj.weight", [MLP, HIDDEN]
        yield p + "mlp.down_proj.weight", [HIDDEN, MLP]
    yield "model.norm.weight", [HIDDEN]

def main():
    src, dst = sys.argv[1], sys.argv[2]
    layout = sys.argv[3] if len(sys.argv) > 3 else None
    f = open(src, "rb")
    n = struct.unpack("<Q", f.read(8))[0]
    head = json.loads(f.read(n))
    base = 8 + n

    def read(name):
        a, b = head[name]["data_offsets"]
        f.seek(base + a)
        return f.read(b - a)

    # The tied output embedding: same bytes as the token embedding, or we stop.
    if "lm_head.weight" in head:
        same = hashlib.sha256(read("lm_head.weight")).digest() == \
               hashlib.sha256(read("model.embed_tokens.weight")).digest()
        if not same:
            sys.exit("lm_head.weight differs from model.embed_tokens.weight: not tied")
        tied = "lm_head.weight is in the source file and is byte for byte the token embedding"
    else:
        tied = "lm_head.weight is not in the source file: the token embedding is the only copy"

    used = set()
    lines = ["%-52s %-14s %12s %12s" % ("name", "shape", "byte offset", "byte length")]
    out = open(dst, "wb")
    sha = hashlib.sha256()
    off = 0
    for name, shape in wanted():
        t = head[name]
        if t["dtype"] != "BF16" or t["shape"] != shape:
            sys.exit("%s: expected BF16 %s, found %s %s" % (name, shape, t["dtype"], t["shape"]))
        data = read(name)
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
    out.close()

    left = sorted(set(head) - used - {"__metadata__", "lm_head.weight"})
    if left:
        sys.exit("tensors in the source file that the flat file leaves out: %s" % left)

    lines.append("")
    lines.append("total bytes: %d" % off)
    lines.append("sha256: %s" % sha.hexdigest())
    lines.append(tied)
    lines.append("each tensor is padded with zero bytes to a multiple of %d" % PAGE)
    text = "\n".join(lines) + "\n"
    sys.stdout.write(text)
    if layout:
        open(layout, "w").write(text)

main()
