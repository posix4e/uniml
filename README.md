# uniml

A language model on a graphics card, driven from a Lean unikernel inside an Intel TDX trust domain.

The aim is private inference with proof. A prompt is sealed to a key that only the guest holds. The
guest runs the model on the card and seals the answer back. A quote from the processor says which
program ran and which weights it loaded. There is no Linux in the guest, no NVIDIA driver and no CUDA:
the guest is one small program that drives the card itself.

**It does not do that yet.** Today the unikernel finds and claims an NVIDIA H100 inside a trust domain
and reads it. It starts nothing on the card and runs no model. Separately, in an ordinary Linux guest,
Qwen runs on the same card with no NVIDIA software but the card's firmware, which is where the card's
programs will come from. `TODO.md` says what was measured, what failed and what comes next. Read it
before believing anything here.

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
    scripts/build-efi tdx gpu-probe   # the image for a trust domain

To run the probe you need a host with Intel TDX, QEMU with TDX support, the trust domain firmware
built as silo-os's `TDX.md` describes, and an NVIDIA card bound to `vfio-pci`:

    SILO_GPU=0000:0d:00.0 SILO_TDVF=/path/to/OVMF.fd scripts/run-gpu gpu-probe

It prints every PCI device the guest sees, claims the card, prints its three address ranges and two
identity registers, and checks that memory shared with the card holds what is written to it. It only
reads the card.

## Layout

| Path | What |
| --- | --- |
| `Uniml/` | Lean added to the unikernel: the second device today |
| `GpuProbe.lean` | The probe |
| `boot/hw.c` | The unikernel's hardware glue with a second device added |
| `rt/hosted.c` | Stand-ins so the programs link as ordinary processes |
| `scripts/` | Building the image, running it with a card passed through |
| `trial/` | From the measurements in `TODO.md`, run in ordinary Linux guests: scripts, a small Vulkan test, and a two-line patch that makes Mesa's open driver work on this card |

## Licence

AGPL-3.0, as silo-os is. See `LICENSE`.
