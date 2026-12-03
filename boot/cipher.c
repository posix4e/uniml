/*
The processor's own instructions for AES and for multiplying without carries, for
Uniml/Crypto/Quick.lean. Two loops and a question, and no decision in them: which key, which
counter, what is hashed in which order, and whether a tag is right are all worked out in Lean.
Nothing here reads what the bytes mean. Nothing here branches on a byte or uses one as an address,
so the time taken does not depend on keys or data.

Uniml/Crypto/Aes.lean and Gcm.lean do the same in Lean alone, slowly. `lake exe crypto-check` holds
this file to them. The same file is built into the image and into the ordinary processes.
*/
#include <lean/lean.h>
#include <stdint.h>

#define WITH __attribute__((target("aes,pclmul,sse2")))

typedef long long two __attribute__((vector_size(16), aligned(1), may_alias));

/* Whether the processor has both instructions. */
uint8_t uniml_cipher_there(lean_obj_arg unit) {
    (void)unit;
    uint32_t eax = 1, ebx, ecx = 0, edx;
    __asm__ volatile("cpuid" : "+a"(eax), "=b"(ebx), "+c"(ecx), "=d"(edx));
    (void)ebx;
    (void)edx;
    return (ecx & (1u << 25)) != 0 && (ecx & (1u << 1)) != 0;
}

/* One block through AES-256, the fifteen round keys given one after another. */
WITH static inline two block(const uint8_t *keys, two in) {
    two state = in ^ *(const two *)keys;
    for (int round = 1; round < 14; round++)
        state = __builtin_ia32_aesenc128(state, *(const two *)(keys + 16 * round));
    return __builtin_ia32_aesenclast128(state, *(const two *)(keys + 16 * 14));
}

/* `data` with the key stream laid over it: block i of the stream is AES of the twelve bytes of
`nonce` and then first + i as four bytes, most significant first. `keys` is 240 bytes and `nonce`
12, or nothing is done. */
WITH lean_obj_res uniml_aes_ctr(b_lean_obj_arg keys, b_lean_obj_arg nonce, uint32_t first, lean_obj_arg data) {
    if (lean_sarray_size(keys) != 240 || lean_sarray_size(nonce) != 12) return data;
    if (!lean_is_exclusive(data)) {
        size_t size = lean_sarray_size(data);
        lean_object *own = lean_alloc_sarray(1, size, size);
        for (size_t i = 0; i < size; i++) lean_sarray_cptr(own)[i] = lean_sarray_cptr(data)[i];
        lean_dec_ref(data);
        data = own;
    }
    const uint8_t *k = lean_sarray_cptr(keys);
    uint8_t *at = lean_sarray_cptr(data);
    size_t size = lean_sarray_size(data);
    uint8_t counter[16];
    for (int i = 0; i < 12; i++) counter[i] = lean_sarray_cptr(nonce)[i];
    for (size_t done = 0; done < size; done += 16, first++) {
        counter[12] = (uint8_t)(first >> 24);
        counter[13] = (uint8_t)(first >> 16);
        counter[14] = (uint8_t)(first >> 8);
        counter[15] = (uint8_t)first;
        two stream = block(k, *(const two *)counter);
        if (size - done >= 16) {
            *(two *)(at + done) ^= stream;
        } else {
            const uint8_t *s = (const uint8_t *)&stream;
            for (size_t i = 0; done + i < size; i++) at[done + i] ^= s[i];
        }
    }
    return data;
}

WITH static inline void product(uint64_t a, uint64_t b, uint64_t *high, uint64_t *low) {
    two x = {(long long)a, 0}, y = {(long long)b, 0};
    two r = __builtin_ia32_pclmulqdq128(x, y, 0);
    *low = (uint64_t)r[0];
    *high = (uint64_t)r[1];
}

static inline uint64_t word(const uint8_t *at) {
    uint64_t x = 0;
    for (int i = 0; i < 8; i++) x = x << 8 | at[i];
    return x;
}

/* y times h in the field the tag is worked out in, both as two words, the first eight bytes of a
block in the high one with the first byte most significant. The whole product, moved up one bit
because the field's bits run the other way, and then brought back under the field's polynomial. */
WITH static void times(uint64_t *yh, uint64_t *yl, uint64_t hh, uint64_t hl) {
    uint64_t lowh, lowl, highh, highl, oneh, onel, otherh, otherl;
    product(*yl, hl, &lowh, &lowl);
    product(*yh, hh, &highh, &highl);
    product(*yl, hh, &oneh, &onel);
    product(*yh, hl, &otherh, &otherl);
    uint64_t x0 = lowl, x1 = lowh ^ onel ^ otherl, x2 = highl ^ oneh ^ otherh, x3 = highh;
    x3 = x3 << 1 | x2 >> 63;
    x2 = x2 << 1 | x1 >> 63;
    x1 = x1 << 1 | x0 >> 63;
    x0 = x0 << 1;
    uint64_t d = x1 ^ x0 << 63 ^ x0 << 62 ^ x0 << 57;
    *yh = x3 ^ d ^ d >> 1 ^ d >> 2 ^ d >> 7;
    *yl = x2 ^ x0 ^ (x0 >> 1 | d << 63) ^ (x0 >> 2 | d << 62) ^ (x0 >> 7 | d << 57);
}

/* The running value `y` taken on through `data`, sixteen bytes at a time, a short last piece
filled out with zeros: for each, y becomes (y xor piece) times h. `h` and `y` are 16 bytes, or what
comes back is 16 zeros. */
WITH lean_obj_res uniml_ghash(b_lean_obj_arg h, b_lean_obj_arg y, b_lean_obj_arg data) {
    lean_object *out = lean_alloc_sarray(1, 16, 16);
    uint8_t *to = lean_sarray_cptr(out);
    for (int i = 0; i < 16; i++) to[i] = 0;
    if (lean_sarray_size(h) != 16 || lean_sarray_size(y) != 16) return out;
    uint64_t hh = word(lean_sarray_cptr(h)), hl = word(lean_sarray_cptr(h) + 8);
    uint64_t yh = word(lean_sarray_cptr(y)), yl = word(lean_sarray_cptr(y) + 8);
    const uint8_t *at = lean_sarray_cptr(data);
    size_t size = lean_sarray_size(data);
    for (size_t done = 0; done < size; done += 16) {
        uint8_t piece[16] = {0};
        for (size_t i = 0; i < 16 && done + i < size; i++) piece[i] = at[done + i];
        yh ^= word(piece);
        yl ^= word(piece + 8);
        times(&yh, &yl, hh, hl);
    }
    for (int i = 0; i < 8; i++) {
        to[i] = (uint8_t)(yh >> (56 - 8 * i));
        to[8 + i] = (uint8_t)(yl >> (56 - 8 * i));
    }
    return out;
}
