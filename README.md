# uniml

A language model on a graphics card, driven from a Lean unikernel inside an Intel TDX trust domain.

The aim is private inference with proof. A prompt is sealed to a key that only the guest holds. The
guest runs the model on the card and seals the answer back. A quote from the processor says which
program ran and which weights it loaded. There is no Linux in the guest, no NVIDIA driver and no CUDA:
the guest is one small program that drives the card itself.

**It does not do that yet.** Today the unikernel, inside a trust domain, claims an NVIDIA H100 beside
its network card, starts the card's firmware and is told by it what the card is. It runs no program on
the card and no model. Separately, in an ordinary Linux guest, Qwen runs on the same card with no
NVIDIA software but the card's firmware, which is where the card's programs will come from. `TODO.md`
says what was measured, what failed and what comes next. Read it before believing anything here.

## What is in the guest

- [silo-os](https://github.com/posix4e/cluck), a unikernel written in Lean 4, taken at one commit
  (`lakefile.lean` names it). It brings the runtime, the EFI start-up, TCP, sealing and quotes.
- What a graphics card adds to it, which is this repository: a second claimed PCI device with shared
  memory of its own, and in time the card's driver, the model's programs and the tokenizer.

## What will be trusted, and what will not

If the end state is reached, a user trusts the processor's trust domain, the small guest program, and
NVIDIA's card with its closed firmware, on the card's own attestation. The host, its operating system
and its operator are not trusted.

Until the card runs in its confidential mode, nothing sent to it is private from the host. A card in
its ordinary mode shares memory with the guest that the host can read. Any result before then is
"proven what ran", not "private". `THREAT_MODEL.md` says this at more length.

## Build and run

On x86-64 Linux with [elan](https://github.com/leanprover/elan):

    lake build                        # type-checks and builds everything as ordinary programs
    scripts/build-efi tdx gpu-boot    # the image for a trust domain

To run it you need a host with Intel TDX, QEMU with TDX support, the trust domain firmware built as
silo-os's `TDX.md` describes, and an NVIDIA H100 bound to `vfio-pci`:

    SILO_GPU=0000:0d:00.0 SILO_TDVF=/path/to/OVMF.fd scripts/run-gpu gpu-boot
    scripts/send-firmware /lib/firmware/nvidia          # beside it, once it says it is serving

The first starts the guest, which claims the card and its network card and waits. The second sends it
the card's three firmware files, as Linux distributions ship them for the open driver, and tells it to
start the card, to set up a channel on it and to run three small compiled programs. The guest answers with what the firmware reported
and what it did:

    the firmware is up; it calls the card: NVIDIA H100 NVL
    the card says it has 95830 MiB
    usable memory from 000000000000 to 0017554bffff: 95572 MiB
    started in 1944 ms
    card memory through the registers: a megabyte zeroed in 47 ms
    the engine's starting state worked out in 247 ms
    a channel made in 117 ms
    the card took a list of commands that does nothing
    the compute engine wrote the sixteen bytes it was sent into shared memory, in 1 ms
    a compiled program that copies each number: all 4096 right, 12 instructions, 31 microseconds from launch to done
    a compiled program that doubles each number and adds one: all 4096 right, 14 instructions, 30 microseconds from launch to done
    a compiled program that adds each number and the seven after it, going round at the end: all 4096 right, 139 instructions, 30 microseconds from launch to done

With weights and a tokenizer sent too, a question can be asked for proof. Start the guest with
`SILO_TDX_QGS` naming the host's quoting service, and:

    UNIML_WEIGHTS=qwen3-0.6b.bf16 UNIML_TOKENS=tokens.bin UNIML_CHALLENGE=$(head -c 32 /dev/urandom | xxd -p -c 64) \
      UNIML_PROVE="Why is the sky blue?" scripts/send-firmware /lib/firmware/nvidia > answer.txt
    scripts/check-answer CHALLENGE 200 "Why is the sky blue?" answer.txt --image BOOTX64.EFI \
      --quote-out answer.quote --verifier .lake/packages/silo-os/evm/demo/check-quote.mjs

The answer carries a quote over the question and a statement of what was done; the second command
checks it (`Uniml/Proof.lean` says what it does and does not prove). `trial/qwen/flatten.py` makes the
weights file and `scripts/pack-tokenizer` the tokenizer file.

`gpu-probe`, built and run the same way, only reads the card: every PCI device the guest sees, the
card's three address ranges and two identity registers, and whether memory shared with the card holds
what is written to it. `lake exe firmware-check fmc.bin bootloader.bin gsp.bin` reads the firmware
files as the guest does, with no card.

## Layout

| Path | What |
| --- | --- |
| `Uniml/HwSecond.lean` | A second claimed device, added to the unikernel's way to hardware |
| `Uniml/Gpu/` | The card's driver, as far as it goes: reading the firmware files, the card's security processor, the firmware's message queues, the start, requests to the running firmware, card memory, page tables, a channel, a compute job, jobs queued and sent together, and the compiled programs (`Programs.lean`, written by a script) |
| `GpuBoot.lean` | Starts the card's firmware from files sent over TCP, then sets up a channel, has the compute engine write to shared memory, runs three compiled programs and checks every answer, takes a file of weights into card memory, hashing it, and answers prompts with Qwen3-0.6B |
| `Uniml/Model/` | Qwen3-0.6B as a queue of compute jobs: where each array lives and what each job is given. `QwenPrograms.lean` is written by a script |
| `Uniml/Text/` | Qwen's tokenizer: text cut into pieces, byte pairs joined, ids back to text. `Classes.lean` is written by a script |
| `Uniml/Sha256*.lean` | SHA-256, the unikernel's own under this project's name, and a form of it for bytes that arrive in pieces |
| `Uniml/Proof.lean` | What an answer asked for with proof carries, and what a report of it is over |
| `Uniml/Crypto/` | What the card's confidential mode needs: AES-256 in Galois/Counter Mode, HKDF over SHA-384, the exchange on P-384, an RSA signature made with a published key |
| `Uniml/Gpu/Spdm.lean`, `Exchange.lean`, `SpdmConstants.lean` | The key exchange with a card in confidential mode: how a message gets to the card, the exchange itself, and the constants NVIDIA's driver carries for it |
| `scripts/cc-images`, `scripts/cc-constants` | Take the confidential mode's two images and the exchange's constants out of NVIDIA's published driver source |
| `GpuProbe.lean`, `FirmwareCheck.lean`, `ModelCheck.lean`, `CryptoCheck.lean` | The probe, the check of the file reading, and checks that need no card |
| `boot/hw.c` | The unikernel's hardware glue with a second device added |
| `boot/cipher.c` | The two inner loops of AES in Galois/Counter Mode on the processor's instructions, for `Uniml/Crypto/Quick.lean` |
| `rt/hosted.c` | Stand-ins so the programs link as ordinary processes |
| `scripts/` | Building the image, running it with a card passed through, sending it the firmware and weights, checking an answer that came with proof, packing a tokenizer, writing the Unicode tables |
| `trial/` | From the measurements in `TODO.md`, run in ordinary Linux guests: scripts, a small Vulkan test, and a two-line patch that makes Mesa's open driver work on this card |

## Licence

AGPL-3.0, as silo-os is. See `LICENSE`.
