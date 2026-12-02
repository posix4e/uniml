/-
Qwen3-0.6B on the card: one token in, the next token out, as a fixed sequence of compute jobs.

The arithmetic is eleven small programs (`QwenPrograms.lean`; their sources, what each does and how
they were checked are in `trial/qwen/`). What is here is the part that decides nothing about numbers:
where each array lives, which arrays each job is given, and in what order the jobs run. For a token
the guest writes the position (and, for a prompt token, the token) into shared memory, sends the
same queue of jobs again, and reads one whole number back: the token the card picked. The guest does
no floating point.

The weights are one flat file in card memory, in the order `trial/qwen/flatten.py` writes them.
-/
import Uniml.Gpu.Runner
import Uniml.Model.QwenPrograms

namespace Uniml.Model

open Kernel
open Uniml.Gpu

namespace Qwen

def layers : Nat := 28
def vocabulary : Nat := 151936

/-- The flat weights file: its length, and its SHA-256 as `trial/qwen/flatten.py` printed it. -/
def weightsBytes : Nat := 1192431616
def weightsHash : String := "dd0a68846f5c83726e351ebd4407e8206a5c296ac75a5d73ac1f2d1a7cd6a60e"

/-- The SHA-256 of the model's tokenizer as `scripts/pack-tokenizer` packs it. -/
def tokensHash : String := "0172b9664abd7f48ac1c2ecd18277cc66825a6c85676ce64ac1c49d43d227a0a"

/-- Where a layer's tensors start in the weights, counted in 32-bit words, and the final norm's gains. -/
def layerAt (l : Nat) : Nat := 77791232 + 7868416 * l
def finalNormAt : Nat := 298106880

/-- The model's two end tokens, and the control words of its chat template. -/
def endOfTurn : UInt32 := 151645
def endOfText : UInt32 := 151643
def startOfTurn : UInt32 := 151644

/-- For each of a head's 64 pairs, the angle it turns by for one position, as a fraction of a full
turn scaled by 2^32. Printed by `trial/qwen/ref-dump.py`, which works them out in 32-bit floats as the
reference does. -/
def turns : Array UInt32 := #[
  0x28be60dc, 0x20d53d40, 0x1a754bd2, 0x1552354d, 0x112e7446, 0x0dd875b9, 0x0b284683, 0x08fdb500,
  0x073ed00c, 0x05d6afb8, 0x04b47b39, 0x03ca9f2f, 0x030e2b01, 0x02764dd6, 0x01fbecf1, 0x01994ecf,
  0x0149d669, 0x0109cc08, 0x00d630c1, 0x00ac9a8c, 0x008b1762, 0x007015ee, 0x005a52c7, 0x0048c950,
  0x003aa782, 0x002f4421, 0x002616cc, 0x001eb19a, 0x0018bbfd, 0x0013ee95, 0x00100fe0, 0x000cf186,
  0x000a6e2d, 0x000867be, 0x0006c5f7, 0x0005754d, 0x00046601, 0x00038b62, 0x0002db35, 0x00024d3d,
  0x0001dad5, 0x00017ea4, 0x00013459, 0x0000f87b, 0x0000c83c, 0x0000a15c, 0x00008207, 0x000068c8,
  0x00005470, 0x0000440b, 0x000036d5, 0x00002c30, 0x0000239b, 0x00001cb2, 0x0000171f, 0x000012a2,
  0x00000f04, 0x00000c1a, 0x000009c0, 0x000007dc, 0x00000655, 0x0000051a, 0x0000041d, 0x00000350]

/-- Rows of the table of parameters: four numbers for each job that takes any. -/
def rows : Nat := 454

/-- The table of parameters, for caches with room for `most` positions. A job is given one row. What
the numbers of a row mean is the job's program's business (`trial/qwen/README.md`). -/
def parameters (most : Nat) (never : UInt32 × UInt32) : ByteArray := Id.run do
  let mut p := zeros (16 * rows)
  let row (p : ByteArray) (r : Nat) (a b c : Nat) : ByteArray :=
    set32 (set32 (set32 p (16 * r) a.toUInt32) (16 * r + 4) b.toUInt32) (16 * r + 8) c.toUInt32
  for l in [0:layers] do
    let w := layerAt l
    let c := l * most * 1024
    p := row p (16 * l + 1) w 0 0
    p := row p (16 * l + 2) (w + 1024) 512 4096
    p := row p (16 * l + 3) 4096 0 0
    p := row p (16 * l + 4) (w + 3146752) (w + 3147776) c
    p := row p (16 * l + 5) c 0 0
    p := row p (16 * l + 6) c 0 0
    p := row p (16 * l + 7) (w + 2098176) 1024 1024
    p := row p (16 * l + 8) 1024 1 0
    p := row p (16 * l + 10) (w + 3148800) 0 0
    p := row p (16 * l + 11) (w + 3149824) 512 6144
    p := row p (16 * l + 13) (w + 6295552) 1536 1024
    p := row p (16 * l + 14) 1024 1 0
  p := row p 449 finalNormAt 0 0
  p := row p 450 0 512 vocabulary
  p := row p 451 vocabulary 0 0
  p := row p 452 vocabulary never.1.toNat never.2.toNat
  p := row p 453 594 0 0
  return p

end Qwen

/-- The model set up on a channel. -/
structure Qwen where
  /-- How many positions the caches have room for. -/
  most : Nat
  /-- Shared memory the guest writes the position and token into and reads the next token from. -/
  shared : UInt64
  /-- The jobs whose size goes with the position. -/
  scores : Array Nat
  /-- How many jobs take a token in, and how many more pick the next. -/
  body : Nat
  all : Nat
  /-- The position of the next token to go in. -/
  position : Nat := 0

namespace Qwen

def parametersAt : UInt64 := 0
def turnsAt : UInt64 := 0x2000
def tokenAt : UInt64 := 0x3000
def sharedBytes : Nat := 0x4000

/-- Sets the model up: arrays in card memory, the tables in shared memory, the programs, and the
queue of jobs for one token. `weights` is where the channel sees the weights; `at_` is a stretch of
the channel's address space for the arrays, with nothing else in it. `never` names up to two tokens
never to pick (0xffffffff for none). The runner's queue must be empty, and stays the model's. -/
def fresh (runner : Runner) (weights : UInt64) (at_ : UInt64) (most : Nat := 1024)
    (never : UInt32 × UInt32 := (0xffffffff, 0xffffffff)) : Job (Runner × Qwen) := do
  if runner.jobs != 0 then refuse "the runner has jobs queued"
  let space := runner.channel.session.space
  -- The three small arrays the guest itself reads or writes.
  let shared ← share sharedBytes
  Hw.store shared (zeros sharedBytes)
  Hw.store (shared + parametersAt) (parameters most never)
  Hw.store (shared + turnsAt + 64) (turns.foldl push32 ByteArray.empty)
  space.map at_ shared sharedBytes (system := true)
  -- The rest are the card's alone, each at a place of its own in the address space.
  let mut next := at_ + 0x200000
  let mut made : Array (UInt64 × Nat) := #[]
  for bytes in [4096, 256, 4096, 32 * vocabulary * 4, 16384, 8192, 28 * most * 1024 * 4, 28 * most * 1024 * 4,
      most * 16 * 4, 8192, 12288, vocabulary * 4, 2560, 2560] do
    let card ← grab bytes 4096 false
    space.map next card bytes
    made := made.push (next, bytes)
    next := next + (roundUp bytes 0x200000).toUInt64
  discard <| space.flush
  let w := (weights, weightsBytes)
  let g := (at_ + turnsAt, 320)
  let t := (at_ + tokenAt, 16)
  let p (r : Nat) : UInt64 × Nat := (at_ + parametersAt + (16 * r).toUInt64, 16)
  let x := made[0]!
  let ss := made[1]!
  let xn := made[2]!
  let part := made[3]!
  let qkv := made[4]!
  let q := made[5]!
  let kc := made[6]!
  let vc := made[7]!
  let s := made[8]!
  let att := made[9]!
  let h := made[10]!
  let logits := made[11]!
  let bv := made[12]!
  let bi := made[13]!
  -- The programs, each at a place of its own for good.
  let mut r := runner
  let mut codes : Array UInt64 := #[]
  for program in [QwenPrograms.embed, QwenPrograms.sumsq, QwenPrograms.rmsnorm, QwenPrograms.matvec,
      QwenPrograms.sumParts, QwenPrograms.siluMul, QwenPrograms.qkRope, QwenPrograms.attScores,
      QwenPrograms.attMix, QwenPrograms.argmax1, QwenPrograms.argmax2] do
    let (r', code) ← r.load program
    r := r'
    codes := codes.push code
  let embed := (QwenPrograms.embed, codes[0]!)
  let sumsq := (QwenPrograms.sumsq, codes[1]!)
  let rmsnorm := (QwenPrograms.rmsnorm, codes[2]!)
  let matvec := (QwenPrograms.matvec, codes[3]!)
  let sumParts := (QwenPrograms.sumParts, codes[4]!)
  let siluMul := (QwenPrograms.siluMul, codes[5]!)
  let qkRope := (QwenPrograms.qkRope, codes[6]!)
  let attScores := (QwenPrograms.attScores, codes[7]!)
  let attMix := (QwenPrograms.attMix, codes[8]!)
  let argmax1 := (QwenPrograms.argmax1, codes[9]!)
  let argmax2 := (QwenPrograms.argmax2, codes[10]!)
  -- One token's jobs, in the order they must run: each reads what the one before it wrote.
  let mut jobs : Array ((Program × UInt64) × Nat × Array (UInt64 × Nat)) := #[(embed, 16, #[w, t, x])]
  let mut scores : Array Nat := #[]
  for l in [0:layers] do
    jobs := jobs.push (sumsq, 1, #[x, ss])
    jobs := jobs.push (rmsnorm, 16, #[w, p (16 * l + 1), ss, x, xn])
    jobs := jobs.push (matvec, 512, #[w, p (16 * l + 2), xn, part])
    jobs := jobs.push (sumParts, 64, #[p (16 * l + 3), part, qkv])
    jobs := jobs.push (qkRope, 64, #[w, p (16 * l + 4), g, qkv, q, kc, vc])
    scores := scores.push jobs.size
    jobs := jobs.push (attScores, 1, #[p (16 * l + 5), g, q, kc, s])
    jobs := jobs.push (attMix, 32, #[p (16 * l + 6), g, s, vc, att])
    jobs := jobs.push (matvec, 128, #[w, p (16 * l + 7), att, part])
    jobs := jobs.push (sumParts, 16, #[p (16 * l + 8), part, x])
    jobs := jobs.push (sumsq, 1, #[x, ss])
    jobs := jobs.push (rmsnorm, 16, #[w, p (16 * l + 10), ss, x, xn])
    jobs := jobs.push (matvec, 768, #[w, p (16 * l + 11), xn, part])
    jobs := jobs.push (siluMul, 48, #[part, h])
    jobs := jobs.push (matvec, 128, #[w, p (16 * l + 13), h, part])
    jobs := jobs.push (sumParts, 16, #[p (16 * l + 14), part, x])
  let body := jobs.size
  jobs := jobs.push (sumsq, 1, #[x, ss])
  jobs := jobs.push (rmsnorm, 16, #[w, p 449, ss, x, xn])
  jobs := jobs.push (matvec, vocabulary / 8, #[w, p 450, xn, part])
  jobs := jobs.push (sumParts, vocabulary / 64, #[p 451, part, logits])
  jobs := jobs.push (argmax1, 10, #[p 452, logits, bv, bi])
  jobs := jobs.push (argmax2, 1, #[p 453, bv, bi, t])
  for ((program, code), groups, arrays) in jobs do
    r ← r.add program code groups arrays
  return (r, { most, shared, scores, body, all := jobs.size })

/-- Takes one token in at the next position. With `pick`, also has the card pick the token that
follows and returns it; without, returns 0. `token` is none when the token going in is the one the
card picked last, which is already where the card reads it. -/
def step (m : Qwen) (runner : Runner) (token : Option UInt32) (pick : Bool) : Job (Runner × Qwen × UInt32) := do
  if m.position ≥ m.most then refuse "no room left in the model's caches"
  Hw.store32 (m.shared + turnsAt) m.position.toUInt32
  if let some id := token then
    if id.toNat ≥ vocabulary then refuse "a token the model does not have"
    Hw.store32 (m.shared + tokenAt) id
  for job in m.scores do runner.resize job (m.position / 4 + 1)
  let runner ← runner.again (if pick then m.all else m.body)
  let picked ← if pick then Hw.load32 (m.shared + tokenAt) else pure 0
  return (runner, { m with position := m.position + 1 }, picked)

/-- Takes `prompt` in and returns the tokens the card picks after it: `count` of them, or fewer when
`stop` says a picked token ends the answer (that token is not returned). -/
def answer (m : Qwen) (runner : Runner) (prompt : Array UInt32) (count : Nat) (stop : UInt32 → Bool) :
    Job (Runner × Qwen × Array UInt32) := do
  if prompt.isEmpty then refuse "an empty prompt"
  let mut m := m
  let mut runner := runner
  let mut picked : UInt32 := 0
  for i in [0:prompt.size] do
    (runner, m, picked) ← m.step runner (some prompt[i]!) (i + 1 == prompt.size)
  let mut out : Array UInt32 := #[]
  for _ in [0:count] do
    if stop picked then break
    out := out.push picked
    if out.size == count then break
    (runner, m, picked) ← m.step runner none true
  return (runner, m, out)

end Qwen

end Uniml.Model
