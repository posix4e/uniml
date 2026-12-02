/-
Qwen3-0.6B on the card: one token in, the next token out, as a fixed sequence of compute jobs.

The arithmetic is thirteen small programs (`QwenPrograms.lean`; their sources, what each does and how
they were checked are in `trial/qwen-fast/`). What is here is the part that decides nothing about numbers:
where each array lives, which arrays each job is given, and in what order the jobs run. For a token
the guest writes the position (and, for a prompt token, the token) into card memory, sends the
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

/-- One token's jobs: one to take the token in, twelve for each layer, five to pick the next. -/
def layerJobs : Nat := 12
def bodyJobs : Nat := 1 + layerJobs * layers
def allJobs : Nat := bodyJobs + 5

/-- A row of the table of parameters is eight numbers, and every job has a row: job `j`'s is row `j`. -/
def rowBytes : Nat := 32

/-- The job that picks the best of each 64 logits. Its row names the tokens never to pick. -/
def pickJob : Nat := bodyJobs + 2

/-- 1 / 1024 as the bits of a 32-bit float: the one number in the table that is not whole. The
programs that end a norm multiply by it, so that they need not be told the hidden size apart. -/
def overHidden : Nat := 0x3a800000

/-- The table of parameters, for caches with room for `most` positions. What the numbers of a row
mean is the job's program's business (`trial/qwen-fast/README.md`, "One token"). -/
def parameters (most : Nat) (never : UInt32 × UInt32) : ByteArray := Id.run do
  let mut p := zeros (rowBytes * allJobs)
  let row (p : ByteArray) (r : Nat) (numbers : List Nat) : ByteArray := Id.run do
    let mut p := p
    let mut at_ := rowBytes * r
    for n in numbers do
      p := set32 p at_ n.toUInt32
      at_ := at_ + 4
    return p
  p := row p 0 [layerAt 0, 1024]
  for l in [0:layers] do
    let w := layerAt l
    let c := l * most * 1024
    let j := 1 + layerJobs * l
    p := row p j [w + 1024, 4096, 8]
    p := row p (j + 1) [3072, c, most, overHidden]
    p := row p (j + 2) [w + 3146752, w + 3147776, c, 2048, 1024]
    p := row p (j + 3) [c, most, 1024, 4, 1]
    p := row p (j + 4) [c, most, 1]
    p := row p (j + 6) [w + 2098176, 1024]
    p := row p (j + 7) [w + 3148800]
    p := row p (j + 8) [w + 3149824, 6144, 8]
    p := row p (j + 9) [3072, 0, 0, overHidden]
    p := row p (j + 10) [w + 6295552, 1024]
    -- The norm that comes next: the next layer's first, or after the last layer the final one.
    p := row p (j + 11) [if l + 1 < layers then layerAt (l + 1) else finalNormAt]
  p := row p bodyJobs [0, vocabulary, 8]
  p := row p (bodyJobs + 1) [vocabulary, 0, 0, overHidden]
  p := row p pickJob [vocabulary, never.1.toNat, never.2.toNat]
  p := row p (bodyJobs + 3) [2432, 64]
  p := row p (bodyJobs + 4) [64, 1]
  return p

end Qwen

/-- The model set up on a channel. -/
structure Qwen where
  /-- How many positions the caches have room for. -/
  most : Nat
  /-- Card memory that holds the small arrays, the three the guest itself writes among them: the
  table of parameters, the position with the table of turns, and the token. -/
  small : UInt64
  /-- The jobs whose size goes with the position. -/
  scores : Array Nat
  /-- How many jobs take a token in, and how many more pick the next. -/
  body : Nat
  all : Nat
  /-- The position of the next token to go in. -/
  position : Nat := 0
  /-- One token's jobs as they were queued: a name, the program and where it is, the groups, the arrays. -/
  plan : Array (String × Program × UInt64 × Nat × Array (UInt64 × Nat)) := #[]

namespace Qwen

/-- Where in the small arrays' card memory the three are that the guest writes. -/
def parametersAt : UInt64 := 0xa0000
def turnsAt : UInt64 := 0xb0000
def tokenAt : UInt64 := 0xb8000

/-- Sets the model up: arrays in card memory, the tables in shared memory, the programs, and the
queue of jobs for one token. `weights` is where the channel sees the weights; `at_` is a stretch of
the channel's address space for the arrays, with nothing else in it. `never` names up to two tokens
never to pick (0xffffffff for none). The runner's queue must be empty, and stays the model's. -/
def fresh (runner : Runner) (weights : UInt64) (at_ : UInt64) (most : Nat := 1024)
    (never : UInt32 × UInt32 := (0xffffffff, 0xffffffff)) : Job (Runner × Qwen) := do
  if runner.jobs != 0 then refuse "the runner has jobs queued"
  let space := runner.channel.session.space
  -- All arrays are the card's alone, in card memory, in pages of 2 MiB. The small ones share one
  -- such page. None is in memory shared with the host, though three are written from here: a job that
  -- read even one number from shared memory took up to 20 microseconds longer, more the more of the
  -- card's processors took part, and most of a token's jobs read the table of parameters.
  if most > 1024 then refuse "more positions than the arrays are laid out for"
  let large (bytes : Nat) (va : UInt64) : Job (UInt64 × UInt64 × Nat) := do
    let card ← grab (roundUp bytes 0x200000) 0x200000 false
    space.mapLarge va card bytes
    return (card, va, bytes)
  let (small, smallAt, _) ← large 0x200000 at_
  let within (offset bytes : Nat) : UInt64 × Nat := (smallAt + offset.toUInt64, bytes)
  -- Every array starts on a boundary of 16 bytes and is a multiple of 16 bytes long: the programs
  -- load four numbers at a time.
  let x := within 0x00000 4096
  let ss := within 0x10000 128
  let xg := within 0x20000 4096
  let qkv := within 0x30000 12288
  let q := within 0x40000 8192
  let att := within 0x50000 8192
  let h := within 0x60000 12288
  let bv := within 0x70000 9728
  let bi := within 0x80000 9728
  let s := within 0x90000 (most * 16 * 4)
  let bv2 := within 0xc0000 256
  let bi2 := within 0xc8000 256
  let logits := within 0x100000 (vocabulary * 4)
  let mx := within 0x1a0000 (2048 * 8 * 16)
  let (_, partAt, partBytes) ← large (16 * vocabulary * 4) (at_ + 0x10000000)
  let (_, kcAt, cacheBytes) ← large (28 * most * 1024 * 4) (at_ + 0x20000000)
  let (_, vcAt, _) ← large (28 * most * 1024 * 4) (at_ + 0x30000000)
  let part := (partAt, partBytes)
  let kc := (kcAt, cacheBytes)
  let vc := (vcAt, cacheBytes)
  discard <| space.flush
  -- The table of parameters and the table of turns, written through the card's memory opening.
  let table := parameters most never
  for i in [0:table.size / 4] do poke (small + parametersAt + (4 * i).toUInt64) (get32 table (4 * i))
  for i in [0:16] do poke (small + turnsAt + (4 * i).toUInt64) 0
  for i in [0:turns.size] do poke (small + turnsAt + 64 + (4 * i).toUInt64) turns[i]!
  poke (small + tokenAt) 0
  let w := (weights, weightsBytes)
  let g := (smallAt + turnsAt, 320)
  let t := (smallAt + tokenAt, 16)
  let names := #["embed", "matvec_n", "matvec_o", "matvec_d", "sum_norm", "qk_rope", "att_scores", "att_mix",
    "att_join", "x_add", "silu", "amax1", "amax2"]
  -- The programs, each at a place of its own for good.
  let mut r := runner
  let mut codes : Array UInt64 := #[]
  for program in [QwenPrograms.embed, QwenPrograms.matvecN, QwenPrograms.matvecO, QwenPrograms.matvecD,
      QwenPrograms.sumNorm, QwenPrograms.qkRope, QwenPrograms.attScores, QwenPrograms.attMix,
      QwenPrograms.attJoin, QwenPrograms.xAdd, QwenPrograms.silu, QwenPrograms.amax1, QwenPrograms.amax2] do
    let (r', code) ← r.load program
    r := r'
    codes := codes.push code
  let embed := (QwenPrograms.embed, codes[0]!)
  let matvecN := (QwenPrograms.matvecN, codes[1]!)
  let matvecO := (QwenPrograms.matvecO, codes[2]!)
  let matvecD := (QwenPrograms.matvecD, codes[3]!)
  let sumNorm := (QwenPrograms.sumNorm, codes[4]!)
  let qkRope := (QwenPrograms.qkRope, codes[5]!)
  let attScores := (QwenPrograms.attScores, codes[6]!)
  let attMix := (QwenPrograms.attMix, codes[7]!)
  let attJoin := (QwenPrograms.attJoin, codes[8]!)
  let xAdd := (QwenPrograms.xAdd, codes[9]!)
  let silu := (QwenPrograms.silu, codes[10]!)
  let amax1 := (QwenPrograms.amax1, codes[11]!)
  let amax2 := (QwenPrograms.amax2, codes[12]!)
  -- One token's jobs, in the order they must run: each reads what the one before it wrote. A job
  -- that takes parameters is given its own row of the table, the row with the job's number. A
  -- matvec_n job has one group more than its rows need: that group adds up the squares of `x`.
  let mut jobs : Array ((Program × UInt64) × Nat × Array (UInt64 × Nat)) := #[]
  let mut scores : Array Nat := #[]
  let p (jobs : Array ((Program × UInt64) × Nat × Array (UInt64 × Nat))) : UInt64 × Nat :=
    (smallAt + parametersAt + (rowBytes * jobs.size).toUInt64, rowBytes)
  jobs := jobs.push (embed, 16, #[w, p jobs, t, x, xg])
  for _ in [0:layers] do
    jobs := jobs.push (matvecN, 257, #[w, p jobs, xg, part, x, ss])
    jobs := jobs.push (sumNorm, 64, #[p jobs, g, ss, part, qkv, vc])
    jobs := jobs.push (qkRope, 48, #[w, p jobs, g, qkv, q, kc])
    scores := scores.push jobs.size
    jobs := jobs.push (attScores, 1, #[p jobs, g, q, kc, s])
    jobs := jobs.push (attMix, 256, #[p jobs, g, s, vc, mx])
    jobs := jobs.push (attJoin, 32, #[mx, att])
    jobs := jobs.push (matvecO, 128, #[w, p jobs, att, part])
    jobs := jobs.push (xAdd, 16, #[w, p jobs, part, x, xg])
    jobs := jobs.push (matvecN, 385, #[w, p jobs, xg, part, x, ss])
    jobs := jobs.push (silu, 48, #[p jobs, ss, part, h])
    jobs := jobs.push (matvecD, 128, #[w, p jobs, h, part])
    jobs := jobs.push (xAdd, 16, #[w, p jobs, part, x, xg])
  let body := jobs.size
  jobs := jobs.push (matvecN, vocabulary / 16 + 1, #[w, p jobs, xg, part, x, ss])
  jobs := jobs.push (sumNorm, vocabulary / 64, #[p jobs, g, ss, part, logits, vc])
  jobs := jobs.push (amax1, 38, #[p jobs, logits, bv, bi])
  jobs := jobs.push (amax2, 1, #[p jobs, bv, bi, bv2, bi2])
  jobs := jobs.push (amax2, 1, #[p jobs, bv2, bi2, bv, t])
  if body != bodyJobs || jobs.size != allJobs then refuse "the list of jobs is not the length the table of parameters is laid out for"
  let mut plan : Array (String × Program × UInt64 × Nat × Array (UInt64 × Nat)) := #[]
  for ((program, code), groups, arrays) in jobs do
    r ← r.add program code groups arrays
    let name := match codes.toList.idxOf? code with
      | some i => names[i]!
      | none => "?"
    plan := plan.push (name, program, code, groups, arrays)
  return (r, { most, small, scores, body, all := jobs.size, plan })

/-- Names up to two tokens the card is never to pick; 0xffffffff for none. -/
def never (m : Qwen) (first second : UInt32) : Job Unit := do
  poke (m.small + parametersAt + (rowBytes * pickJob).toUInt64 + 4) first
  poke (m.small + parametersAt + (rowBytes * pickJob).toUInt64 + 8) second

/-- Takes one token in at the next position. With `pick`, also has the card pick the token that
follows and returns it; without, returns 0. `token` is none when the token going in is the one the
card picked last, which is already where the card reads it. -/
def step (m : Qwen) (runner : Runner) (token : Option UInt32) (pick : Bool) : Job (Runner × Qwen × UInt32) := do
  if m.position ≥ m.most then refuse "no room left in the model's caches"
  poke (m.small + turnsAt) m.position.toUInt32
  if let some id := token then
    if id.toNat ≥ vocabulary then refuse "a token the model does not have"
    poke (m.small + tokenAt) id
  for job in m.scores do runner.resize job (m.position / 4 + 1)
  let runner ← runner.again (if pick then m.all else m.body)
  let picked ← if pick then peek (m.small + tokenAt) else pure 0
  return (runner, { m with position := m.position + 1 }, picked)

/-- How long each kind of job takes: the first thirteen of a token and the last five, each sent `times`
times over in one sending, as position `position` would have it. Returns a line for each, in
hundredths of a microsecond a job by the processor's count (`ticksAMilli` of them to a millisecond).
The model's own queue is put back after. What is in the arrays afterwards is not an answer to
anything. -/
def profile (m : Qwen) (runner : Runner) (position times : Nat) (ticksAMilli : UInt64) : Job (Runner × String) := do
  poke (m.small + turnsAt) position.toUInt32
  let mut r := { runner with queued := #[], jobs := 0, lead := 0 }
  let mut told := ""
  for k in (List.range (1 + layerJobs)) ++ (List.range (m.all - m.body)).map (· + m.body) do
    let (name, program, code, groups, arrays) := m.plan[k]!
    let groups := if m.scores.contains k then position / 4 + 1 else groups
    for _ in [0:times] do r ← r.add program code groups arrays
    let before ← Hw.ticks
    r ← r.go
    let took := (← Hw.ticks) - before
    let hundredths := took * 100000 / (max ticksAMilli 1) / times.toUInt64
    told := told ++ s!"{k} {name} x{groups}: {hundredths / 100}.{hundredths % 100 / 10}{hundredths % 10} microseconds\n"
  for (_, program, code, groups, arrays) in m.plan do r ← r.add program code groups arrays
  return (r, told)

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
