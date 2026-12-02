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
  card, which took 1.7e9 and 2.3e9 processor ticks to set up in two runs. The windows are 16 MiB,
  128 GiB and 32 MiB. Boot register 0 reads `180000a1` and boot register 42 reads `180a1000`, the
  values Linux reads from the same card in an ordinary VM. One register read through the firmware
  cost 21,000 and 28,000 ticks in those runs. The first and last pages of the shared memory hold what
  is written to them. It reads only: nothing is started on the card. The second of the two runs was
  the image built from this repository.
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

- **Work sent through the open Vulkan driver does not run on this card.** The smallest job there is,
  a program that writes 42 to every element of a buffer (`trial/vkmini`), leaves the buffer as it
  was: 4,096 of 4,096 values never written. The same is so for four other small programs, and for
  Mesa 25.2.8 and Mesa's development head alike (commit `c9fd312`, 2026-12-02). The software Vulkan
  driver runs all five rightly. The driver's own dump of what it sends shows the job being handed to
  the card in the usual way, with a job description in the format Mesa has for this chip family. The
  call returns without error and the kernel driver logs nothing. So the fault is in how work is
  launched on this chip family, or under that. Whether Mesa's compiler produces right code for the
  chip is still untested, since none of its code has run.
- **So nothing measured over the open stack means anything.** llama.cpp's Vulkan backend "ran" both
  models at 296 and 265 generated tokens a second on Mesa 25.2.8 and answered with nonsense (Qwen3-4B
  with a line of the digit 3). Its comparison of each operation against the processor failed every
  case of the nine operations tried on Mesa's head. These are the speed and the output of jobs that
  did nothing.
- **What this leaves open.** A driver of our own launches work itself, so Mesa's launch not working
  is not the end of the road. But it means there is no open launch sequence known to work on this
  chip family to copy from. The one that works is in NVIDIA's closed library.
- **tinygrad's own NVIDIA driver does not run this card.** It does not list the chip family. With its
  lists widened it starts, and its first copy hangs, with Mesa's compiler and with NVIDIA's alike. So
  that fault is in how it drives the card and not in a compiler. Not pursued further.

## Not run

- Anything with the card in its confidential mode: the mode has not been switched on.
- The probe with a network card claimed and working beside the graphics card.
- Any program compiled by Mesa actually executing on this card.

## Next, in order

1. Learn how work is launched on this chip family: record what NVIDIA's own library sends the card for
   a small job, and compare it with what Mesa sends. Then run Mesa-compiled code with that launch.
2. The card's confidential mode with NVIDIA's own driver in a Linux trust domain: whether this card and
   host can do it at all, and how fast.
3. Network card and graphics card claimed together in the unikernel.
4. Start the card's firmware from Lean. Test: the firmware reports it is up and says 94 GB.
5. A program on the card from Lean, then Qwen, in ordinary mode and stated as not private. Test: the
   reference token ids.
6. Confidential mode from Lean: the handshake, the card's attestation checked, one encrypted request,
   then a program launched. If the last cannot be made to work we say so and stop there.
7. Speed, against the table above.
