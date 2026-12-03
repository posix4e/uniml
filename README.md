# uniml

A language model on a graphics card, driven from a Lean 4 unikernel inside an Intel TDX trust domain.

The aim is private inference with proof: **Qwen3-4B** (202 tok/s in confidential mode, 96.7% of
CUDA CC) and **Qwen3-0.6B** (353–398 tok/s in confidential mode) running on a passed-through NVIDIA H100
from a ~2.3 MB bare-metal Lean 4 EFI image, with no Linux, no C library, no NVIDIA driver, and no CUDA in
the guest. In the card's confidential mode, prompts, multi-turn OS shell sessions (`'o'`), and answers are
sealed end-to-end with HPKE (RFC 9180) to an ephemeral X25519 key vouched for by both an Intel TDX quote
and the card's signed SPDM attestation.

- **Results & overview:** [`docs/index.html`](docs/index.html)
- **Measured runs, timings, and what was not run:** [`TODO.md`](TODO.md)
- **What is trusted, verified, and left unchecked:** [`THREAT_MODEL.md`](THREAT_MODEL.md)

## What is in the guest

- [silo-os](https://github.com/posix4e/cluck), a unikernel written in Lean 4, pinned at one commit
  in `lakefile.lean`. It provides the minimal Lean runtime, EFI start-up, virtio-net + TCP/IP,
  RFC 9180 HPKE (`Tls.Hpke`), TDX reports, and host quoting (`Kernel/Quote.lean`).
- What driving an H100 adds, in this repository: a second claimed PCI device with its own DMA
  arena (`boot/hw.c`), AES-NI / PCLMUL inner loops (`boot/cipher.c`), the Lean GPU driver
  (SPDM 1.1 key exchange, encrypted GSP RPC queues, 6-level page tables, compute and enciphering
  copy-engine channels), Qwen3-4B and Qwen3-0.6B's Lean tokenizer, 4,096-position KV cache, and job
  scheduler, and Hopper compute shaders compiled offline by Mesa (`Uniml/Model/QwenPrograms.lean`).

## What is trusted, and what is not

A user trusts Intel's TDX trust domain, the measured 2.3 MB Lean EFI image (and the offline Mesa
compilation of its 13 embedded shaders), and NVIDIA's H100 with its signed closed GSP firmware on
the card's SPDM attestation. The host, its operating system, and its operator are not trusted with
prompts or answers in confidential mode.

In ordinary mode (`mode = 0`), nothing sent to the card is private from the host: results are
"proven what ran in the guest", not private. `THREAT_MODEL.md` states the exact guarantees and
remaining gaps (no default RIM comparison unless `--gpu-rim` is supplied, no cert revocation or
date checks, `MRTD` not computed from `OVMF.fd`, and unaddressed length/timing/doorbell side
channels).

## Build and run

On x86-64 Linux with [elan](https://github.com/leanprover/elan):

    lake build                        # type-checks and builds everything as ordinary programs
    lake exe model-check              # SHA-256, statement (v1/v2/key), and HPKE checks
    lake exe crypto-check             # AES-256-GCM, HKDF-SHA-384, P-384, RSA-PSS checks
    scripts/build-efi tdx gpu-boot    # .lake/build/efi/tdx/gpu-boot/BOOTX64.EFI

To run on hardware you need an Intel TDX host, QEMU with TDX support, TDVF firmware built as
silo-os's `TDX.md` describes, a TDX quoting service (`SILO_TDX_QGS`), and an NVIDIA H100 bound to
`vfio-pci`:

    SILO_GPU=0000:0d:00.0 SILO_TDVF=/path/to/OVMF.fd \
      SILO_TDX_QGS=/var/run/tdx-qgs/qgs.socket \
      scripts/run-gpu gpu-boot

### Sealed Q&A in confidential mode

With the H100 in confidential mode and confidential first-stage images extracted by
`scripts/cc-images` (weights made by `trial/qwen/flatten.py`, tokenizer by `scripts/pack-tokenizer`):

    CHALLENGE=$(head -c 32 /dev/urandom | xxd -p -c 64)
    UNIML_FMC=cc-fmc.bin UNIML_LOADER=cc-boot.bin \
      UNIML_WEIGHTS=qwen3-0.6b.bf16 UNIML_TOKENS=tokens.bin \
      UNIML_SEAL=1 UNIML_CHALLENGE="$CHALLENGE" UNIML_NEW=120 \
      UNIML_PROVE="Explain in three sentences why the sky is blue." \
      UNIML_IMAGE=.lake/build/efi/tdx/gpu-boot/BOOTX64.EFI \
      UNIML_VERIFIER=.lake/packages/silo-os/evm/demo/check-quote.mjs \
      UNIML_ANSWER_OUT=answer.txt UNIML_REPLY_KEY_OUT=reply.key \
      scripts/send-firmware /lib/firmware/nvidia

`scripts/send-firmware` first fetches the guest's attested X25519 sealing key (`'k'`, `UNIMLKEY1`)
and verifies the TDX quote, `RTMR1`, `mode = 1`, weights/tokenizer/`.fwimage` hashes, NVIDIA
`L1 -> L2 -> L3 -> IK -> AK` P-384 certificate chain, and 64-block SPDM P-384 measurement signature
via `scripts/check-answer --key` before sealing and sending the prompt (`'e'`). To re-verify a saved
sealed answer offline:

    scripts/check-answer "$CHALLENGE" 120 "Explain in three sentences why the sky is blue." answer.txt \
      --require-cc --reply-key "$(cat reply.key)" \
      --weights qwen3-0.6b.bf16 --tokens tokens.bin \
      --firmware-gsp /lib/firmware/nvidia/ga102/gsp/gsp-570.144.bin.zst \
      --image .lake/build/efi/tdx/gpu-boot/BOOTX64.EFI \
      --quote-out answer.quote --verifier .lake/packages/silo-os/evm/demo/check-quote.mjs

### Interactive Confidential OS (`'k'` / `'o'`)

Once `gpu-boot` has firmware, weights (Qwen3-4B via 64-bit `'W'` or Qwen3-0.6B via `'w'`), and tokenizer
loaded, it supports multi-turn HPKE-sealed OS sessions over `'o'` (`4,096`-position KV cache with exact
stop-token rewind):

- **Browser terminal ([`docs/os.html`](docs/os.html)) + untrusted relay (`scripts/os-server.py`)**:
  `scripts/os-server.py --listen 127.0.0.1:8080 --landing os` serves `docs/` and forwards only raw
  `'k'`, `'e'`, and `'o'` frames to `127.0.0.1:5035` under a serialization lock (`503` when busy).
  The browser runs 7-step Intel TDX quote verification, NVIDIA P-384 SPDM chain (`L1 -> L2 -> L3 -> IK -> AK`)
  and 64-block measurement verification, and RFC 9180 HPKE seal/open locally via WebCrypto (`docs/verify.js`,
  `docs/seal.js`, `docs/os.js`).
- **Interactive CLI shell (`scripts/os-shell.py`)**: runs an interactive `'k'` + multi-turn `'o'` terminal
  using `scripts/send-firmware` HPKE and `scripts/check-answer --require-cc` verification on every turn.
- **One-shot CC launcher (`scripts/launch-public-os.sh`)**: acquires `/data/gpu-trial/card.lock`, enables
  H100 CC mode, boots `gpu-boot` with QGS quoting, loads Qwen3-4B (or `--model 0.6b`), starts
  `scripts/os-server.py` (and optional `cloudflared` tunnel), and restores `CC mode is off` on exit.

### Ordinary mode and stand-alone checks

In ordinary mode, `scripts/send-firmware /lib/firmware/nvidia` starts the card, runs the channel,
copy-engine, and three compiled-shader trials, and (with `UNIML_WEIGHTS`, `UNIML_TOKENS`, and
`UNIML_PROVE` + `UNIML_CHALLENGE`) answers with a cleartext `UNIMLANS2` (`mode = 0`) statement and
TDX quote.

`gpu-probe` reads only (PCI devices, BAR windows, identity registers, shared memory test).
`lake exe firmware-check fmc.bin bootloader.bin gsp.bin` checks firmware file parsing without a card.

## Layout

| Path | What |
| --- | --- |
| `Uniml/HwSecond.lean` | A second claimed PCI device, added to silo-os's hardware interface |
| `Uniml/Gpu/` | The Lean H100 driver: firmware parsing (`Files.lean`), FSP (`Fsp.lean`), SPDM 1.1 & attestation (`Spdm.lean`, `Exchange.lean`, `SpdmConstants.lean`), encrypted GSP queues (`Queue.lean`), start-up (`Start.lean`), RM controls & `0x20800afa` (`Rm.lean`), 6-level page tables (`Space.lean`), channels (`Channel.lean`), enciphering copy engine (`Copy.lean`), compute QMDs (`Compute.lean`), job runner (`Runner.lean`), and test programs (`Programs.lean`) |
| `GpuBoot.lean` | Main TDX unikernel service: firmware boot, channel/copy/shader trials, weight streaming (`'w'`/`'W'`), Qwen3-4B & Qwen3-0.6B inference, attested sealing key (`'k'`), multi-turn sealed OS sessions (`'o'`), and proved Q&A (`'a'`, `'e'`) |
| `Uniml/Model/` | Configurable Qwen3-4B & Qwen3-0.6B baked compute job scheduler (`Qwen.lean`) and Mesa-compiled Hopper shaders (`QwenPrograms.lean`) |
| `Uniml/Text/` | Qwen's BPE tokenizer in Lean (`Tokens.lean`, `Classes.lean`) |
| `Uniml/Sha256*.lean` | SHA-256 (silo-os's own) and streaming SHA-256 |
| `Uniml/Proof.lean` | `UNIMLKEY1`, `UNIMLANS2` (and legacy `UNIMLANS1`) statements, `REPORTDATA`, and RFC 9180 HPKE prompt/answer sealing over silo-os `Tls.Hpke` |
| `Uniml/Crypto/` | SPDM & GSP cryptography in Lean: AES-256-GCM (`Aes.lean`, `Gcm.lean`, `Quick.lean`), HKDF-SHA-384 (`Hkdf384.lean`), P-384 (`P384.lean`), and RSA-PSS 3072 (`Pss.lean`) |
| `GpuProbe.lean`, `FirmwareCheck.lean`, `ModelCheck.lean`, `CryptoCheck.lean` | Probe and offline differential checks |
| `boot/hw.c`, `boot/cipher.c` | Hardware glue for a second PCI device and AES-NI / PCLMUL inner loops |
| `rt/hosted.c` | Hosted stand-ins so binaries link on ordinary Linux |
| `scripts/` | EFI image builder, QEMU launcher, firmware/model/sealed client (`send-firmware`), dual quote + NVIDIA cert/measurement verifier (`check-answer`), untrusted HTTP relay (`os-server.py`), CLI OS shell (`os-shell.py`), public CC launcher (`launch-public-os.sh`), tokenizer packer, and CC image/constant extractors |
| `docs/` | Overview & benchmarks (`docs/index.html`), interactive Confidential OS terminal (`docs/os.html`), and browser TDX/NVIDIA/HPKE verifier (`docs/os.js`, `docs/verify.js`, `docs/seal.js`) |
| `trial/` | Reference Linux benchmarks, Mesa two-line Hopper patch (`trial/mesa-hopper.patch`), shader sources (`trial/qwen-fast/`), and confidential-mode protocol map (`trial/cc/README.md`) |

## Licence

AGPL-3.0, as silo-os is. See `LICENSE`.
