# Status

Where the work stands, newest findings first under each heading. Every number has a date, a machine
and a command. What was not run is said.

## The aim

Private inference with proof: Qwen on a graphics card, driven from the unikernel in a trust domain,
prompts sealed to the guest's key, the quote covering the guest program and a hash of the weights. On
the graphics card and not the processor, and fast.

The hard part is "private". With the card in its ordinary mode everything the guest sends it crosses
memory the host reads. Privacy needs the card's confidential mode, in which the guest checks the card's
own attestation and encrypts everything to it. The handshake is in NVIDIA's open kernel source. How
programs are launched in that mode is not published, the open Linux driver leaves it out, and we know
of nobody outside NVIDIA who has done it. So the private end state may not be reachable with a driver
of our own. The work is ordered to find that out cheaply.

## The machine

One host with Intel TDX (two Xeon Gold 6526Y, Linux 7.0, QEMU 10.2.1) and one NVIDIA H100 with 94 GB
(PCI 10de:2321), bound to `vfio-pci` and passed through whole to one guest at a time.

## Done

All on 2026-12-02.

- **The unikernel finds the card in a trust domain.** `gpu-probe` under `scripts/run-gpu`, with the
  firmware told to leave 256 GiB above 4 GiB for address ranges. It sees 8 PCI devices and claims the
  card as a second device beside the place a network card has. 256 MiB of memory is shared with the
  card, which takes about 2.3e9 processor ticks to set up. The windows are 16 MiB, 128 GiB and 32 MiB.
  Boot register 0 reads `180000a1` and boot register 42 reads `180a1000`, the values Linux reads from
  the same card in an ordinary VM. One register read through the firmware costs about 28,000 ticks.
  The first and last pages of the shared memory hold what is written to them. It reads only: nothing
  is started on the card.
- **The speed to beat.** An ordinary Linux VM, not a trust domain, the card in its ordinary mode,
  NVIDIA's driver 580.196.07, CUDA 13.0 and llama.cpp, weights as 16-bit floats,
  `llama-bench -ngl 99 -p 512 -n 128 -r 3`:

  | Model | Prompt tokens a second | Generated tokens a second |
  | --- | --- | --- |
  | Qwen3-0.6B | 55,600 (varied by half between runs) | 633 |
  | Qwen3-4B | 23,600 | 213 |

- **A reference answer to match.** PyTorch on the same VM, Qwen3-0.6B, greedy: the prompt's 23 token
  ids and the ids generated from it are in `trial/ref-0.6B.json` (`trial/ref_torch.py` made it). A
  model run from the unikernel has to produce the same ids.
- **The open Linux driver starts this card.** Linux 7.0 with nouveau and the firmware files
  `nvidia/gh100/gsp/{gsp,fmc,bootloader}-570.144.bin` in an ordinary VM: "NVIDIA GH100 (180000a1)",
  "gsp: RM version: 570.144", 95,830 MiB, about two seconds from probe to ready. This is the sequence
  a driver in Lean follows (nouveau's `fsp/gh100.c`, `gsp/gh100.c`, `gsp/rm/r535`, `r570`).
- **The open Vulkan driver takes the card when forced.** Mesa 25.2.8 with
  `NVK_I_WANT_A_BROKEN_VULKAN_DRIVER=1`: "NVIDIA H100 NVL (NVK GH100)", with 16-bit floats and its
  matrix units offered. Mesa calls it non-conformant on this chip family.

## Found wrong

- **The open stack computes wrong answers on this card.** llama.cpp's Vulkan backend on nouveau and
  Mesa 25.2.8 runs both models at speeds like CUDA's (Qwen3-0.6B 296 generated tokens a second,
  Qwen3-4B 265) and the text is nonsense: Qwen3-4B answered a question with a line of the digit 3.
  The same file with no graphics card answers rightly. Switching off 16-bit floats and the matrix
  units changes nothing (`trial/vkcheck.sh`). llama.cpp's own comparison of each operation against
  the processor (`test-backend-ops test -b Vulkan0`) failed nearly everything before it was stopped,
  plain add and copy included: 9,070 failures against 574 passes. The kernel driver logged no fault.
  Which part is wrong is not known: Mesa's compiler for this chip, the Vulkan driver's launch of work
  on it, or something under both. Until a program compiled by Mesa gives right answers on this card,
  the only source of card programs is NVIDIA's closed compiler.
- **tinygrad's own NVIDIA driver does not run this card.** It does not list the chip family. With its
  lists widened it starts, and its first copy hangs, with Mesa's compiler and with NVIDIA's alike. So
  that fault is in how it drives the card and not in a compiler. Not pursued further.

## Not run

- The newest Mesa on this card.
- Anything with the card in its confidential mode: the mode has not been switched on.
- The probe with a network card claimed and working beside the graphics card.
- This repository's image in a trust domain. The measurements above were made with the same code
  inside the silo-os tree before it moved here. The image here builds.

## Next, in order

1. Find out whether a newer Mesa computes rightly on this card, and if not, which layer is wrong.
2. The card's confidential mode with NVIDIA's own driver in a Linux trust domain: whether this card and
   host can do it at all, and how fast.
3. Network card and graphics card claimed together in the unikernel.
4. Start the card's firmware from Lean. Test: the firmware reports it is up and says 94 GB.
5. A program on the card from Lean, then Qwen, in ordinary mode and stated as not private. Test: the
   reference token ids.
6. Confidential mode from Lean: the handshake, the card's attestation checked, one encrypted request,
   then a program launched. If the last cannot be made to work we say so and stop there.
7. Speed, against the table above.
