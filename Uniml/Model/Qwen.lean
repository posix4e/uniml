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
import Uniml.Gpu.Copy
import Uniml.Gpu.Programs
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
  /-- Card memory that holds the small arrays, and where the channel sees it. -/
  small : UInt64
  smallAt : UInt64
  /-- The jobs whose size goes with the position, and the group count currently written in them. -/
  scores : Array Nat
  scoreGroups : Nat := 0
  /-- How many jobs take a token in, and how many more pick the next. -/
  body : Nat
  all : Nat
  /-- Baked static command lists in card memory: one token without picking, one with picking,
  the per-slot token-save copy jobs, and the per-position host-semaphore writes. -/
  bodyCmd : UInt64 × Nat
  allCmd : UInt64 × Nat
  saveCmdsAt : UInt64
  posCmdsAt : UInt64
  /-- The position of the next token to go in. -/
  position : Nat := 0
  /-- One token's jobs as they were laid out: a name, the program and where it is, the groups, the arrays. -/
  plan : Array (String × Program × UInt64 × Nat × Array (UInt64 × Nat)) := #[]

namespace Qwen

/-- Where in the small arrays' card memory the guest-written arrays and batched output slots live. -/
def parametersAt : UInt64 := 0xa0000
def turnsAt : UInt64 := 0xb0000
def tokenAt : UInt64 := 0xb8000
def pickedAt : UInt64 := 0xd0000

/-- How many tokens may be batched into one submission, and the position granularity for resizing
the attention-score jobs. -/
def maxBatch : Nat := 64
def scoreBucket : Nat := 256

/-- Sets the model up: arrays in card memory, programs, job descriptions, and baked command lists.
`weights` is where the channel sees the weights; `at_` is a stretch of the channel's address space
for the arrays, with nothing else in it. `never` names up to two tokens never to pick (0xffffffff
for none). The runner's queue must be empty, and its slot table stays the model's. -/
def fresh (runner : Runner) (weights : UInt64) (at_ : UInt64) (most : Nat := 4096)
    (never : UInt32 × UInt32 := (0xffffffff, 0xffffffff)) : Job (Runner × Qwen) := do
  if runner.jobs != 0 then refuse "the runner has jobs queued"
  let space := runner.channel.session.space
  -- All arrays are the card's alone, in card memory, in pages of 2 MiB. The small ones share one
  -- such page, zeroed so confidential-mode writes to it are tracked cleanly.
  if most == 0 || most > 4096 || most % 4 != 0 then refuse "more positions than the arrays are laid out for"
  let large (bytes : Nat) (va : UInt64) (zeroed : Bool := false) : Job (UInt64 × UInt64 × Nat) := do
    let card ← grab (roundUp bytes 0x200000) 0x200000 zeroed
    space.mapLarge va card bytes
    return (card, va, bytes)
  let (small, smallAt, _) ← large 0x200000 at_ true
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
  let bv2 := within 0xc0000 256
  let bi2 := within 0xc8000 256
  let logits := within 0x100000 (vocabulary * 4)
  let mx := within 0x1a0000 (2048 * 8 * 16)
  let (_, sAt, sBytes) ← large (most * 16 * 4) (at_ + 0x08000000)
  let (_, partAt, partBytes) ← large (16 * vocabulary * 4) (at_ + 0x10000000)
  let (_, kcAt, cacheBytes) ← large (28 * most * 1024 * 4) (at_ + 0x20000000)
  let (_, vcAt, _) ← large (28 * most * 1024 * 4) (at_ + 0x60000000)
  let s := (sAt, sBytes)
  let part := (partAt, partBytes)
  let kc := (kcAt, cacheBytes)
  let vc := (vcAt, cacheBytes)
  discard <| space.flush
  -- The table of parameters and the table of turns, written into card memory.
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
  let (r', copyCode) ← r.load Programs.copy
  r := r'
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
  let initGroups := min (most / 4) (scoreBucket / 4)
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
    jobs := jobs.push (attScores, initGroups, #[p jobs, g, q, kc, s])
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
  if !r.bound then
    let (r', readyAt, readyWords) ← r.bake computeReady
    r ← r'.sendMany #[(readyAt, readyWords)] (watch := !(← get).carrier.isSome)
    r := { r with bound := true }
  let mut plan : Array (String × Program × UInt64 × Nat × Array (UInt64 × Nat)) := #[]
  let mut bodyWords : Array UInt32 := Array.emptyWithCapacity (body * computeLaunchWords)
  let mut allWords : Array UInt32 := Array.emptyWithCapacity (jobs.size * computeLaunchWords)
  for i in [0:jobs.size] do
    let ((program, code), groups, arrays) := jobs[i]!
    let desc ← r.placeJob i program code groups arrays
    -- Flush constant + global caches on the first job of a token, global only between inner jobs.
    let launch := if i == 0 then computeLaunch desc else computeLaunchFast desc
    allWords := allWords ++ launch
    if i < body then bodyWords := bodyWords ++ launch
    let name := match codes.toList.idxOf? code with
      | some idx => names[idx]!
      | none => "?"
    plan := plan.push (name, program, code, groups, arrays)
  -- Per-slot copy jobs that snapshot the picked token into `pickedAt + k * 256` inside a batch.
  let mut saveWords : Array UInt32 := Array.emptyWithCapacity (maxBatch * computeLaunchWords)
  for k in [0:maxBatch] do
    let desc ← r.placeJob (jobs.size + k) Programs.copy copyCode 1
      #[(smallAt + tokenAt, 256), (smallAt + pickedAt + (k * 256).toUInt64, 256)]
    saveWords := saveWords ++ computeLaunchFast desc
  -- Pre-baked host-semaphore writes for every position 0..most-1.
  let turnsVa := smallAt + turnsAt
  let mut posWords : Array UInt32 := Array.emptyWithCapacity (most * 6)
  for pos in [0:most] do
    posWords := posWords ++ #[commands 0 0x005c 5, turnsVa.toUInt32 &&& 0xfffffffc, (turnsVa >>> 32).toUInt32, pos.toUInt32, 0, 0x00100001]
  let (r1, bodyAt, bodyCount) ← r.bake bodyWords
  let (r2, allAt, allCount) ← r1.bake allWords
  let (r3, saveCmdsAt, _) ← r2.bake saveWords
  let (r4, posCmdsAt, _) ← r3.bake posWords
  let model : Qwen := {
    most, small, smallAt, scores, scoreGroups := initGroups, body, all := jobs.size,
    bodyCmd := (bodyAt, bodyCount), allCmd := (allAt, allCount), saveCmdsAt, posCmdsAt, plan
  }
  return (r4, model)

/-- Names up to two tokens the card is never to pick; 0xffffffff for none. -/
def never (m : Qwen) (first second : UInt32) : Job Unit := do
  poke (m.small + parametersAt + (rowBytes * pickJob).toUInt64 + 4) first
  poke (m.small + parametersAt + (rowBytes * pickJob).toUInt64 + 8) second

/-- Ensures the attention-score jobs cover `maxPos`, resizing only when the bucket changes. -/
def ensureScores (m : Qwen) (runner : Runner) (maxPos : Nat) : Job Qwen := do
  let need := min (m.most / 4) (roundUp (maxPos + 1) scoreBucket / 4)
  if need == m.scoreGroups then return m
  for job in m.scores do runner.resize job need
  return { m with scoreGroups := need }

/-- Ingests `prompt` in bounded ring slices and returns the first picked token. -/
def promptFirst (m : Qwen) (runner : Runner) (copier : Option Copier) (prompt : Array UInt32) :
    Job (Runner × Option Copier × Qwen × UInt32) := do
  if prompt.isEmpty then refuse "an empty prompt"
  if m.position + prompt.size > m.most then refuse "no room left in the model's caches"
  for id in prompt do
    if id.toNat ≥ vocabulary then refuse "a token the model does not have"
  let mut m ← m.ensureScores runner (m.position + prompt.size - 1)
  let tokenVa := m.smallAt + tokenAt
  let hidden := (← get).carrier.isSome
  -- Keep each submission's command-list count <= 4000 (ring has 4096 entries).
  let chunkMax : Nat := 1300
  let mut runner := runner
  let mut copier := copier
  let mut offset := 0
  let mut firstPicked : UInt32 := 0
  for _ in [0:prompt.size / chunkMax + 1] do
    if offset ≥ prompt.size then break
    let take := min chunkMax (prompt.size - offset)
    let isLast := offset + take == prompt.size
    let mut scratch : Array UInt32 := Array.emptyWithCapacity (take * 6)
    let mut lists : Array (UInt64 × Nat) := Array.emptyWithCapacity (take * 3 + (if isLast then 1 else 0))
    for i in [0:take] do
      scratch := scratch ++ #[commands 0 0x005c 5, tokenVa.toUInt32 &&& 0xfffffffc, (tokenVa >>> 32).toUInt32, prompt[offset + i]!, 0, 0x00100001]
      lists := lists.push (m.posCmdsAt + ((m.position + i) * 24).toUInt64, 6)
      lists := lists.push (runner.base + Runner.listAt + (i * 24).toUInt64, 6)
      lists := lists.push (if isLast && i + 1 == take then m.allCmd else m.bodyCmd)
    if isLast then
      lists := lists.push (m.saveCmdsAt, 6)
    runner ← runner.sendMany lists scratch (watch := !hidden)
    m := { m with position := m.position + take }
    offset := offset + take
    if hidden then
      let some c := copier | refuse "confidential mode requires a copy engine"
      let t0 ← Hw.ticks
      let (c, brought) ← c.bring (m.smallAt + pickedAt) 32 (after := some (runner.base + Runner.markAt, runner.mark)) (ms := 20000)
      let dt := (← Hw.ticks) - t0
      runner := { runner with spent := #[runner.spent[0]!, runner.spent[1]!, runner.spent[2]! + dt] }
      copier := some c
      if isLast then firstPicked := get32 brought 0
    else if isLast then
      firstPicked ← peek (m.small + pickedAt)
  return (runner, copier, m, firstPicked)

/-- Generates up to `count` more tokens in batches of at most `batch`, stopping early when `stop`
holds on a picked token (that token is not returned). Returns `(runner, copier, model, out, stopped, lastTok)`
where `m.position` is rewound past any speculative tokens after `stop`, and `lastTok` (when `!stopped`)
is the last predicted token that has not yet been fed into the KV cache. -/
def generateMore (m : Qwen) (runner : Runner) (copier : Option Copier) (count : Nat)
    (stop : UInt32 → Bool) (batch : Nat := maxBatch) :
    Job (Runner × Option Copier × Qwen × Array UInt32 × Bool × Option UInt32) := do
  let hidden := (← get).carrier.isSome
  let stepBatch := max 1 (min batch maxBatch)
  let mut m := m
  let mut runner := runner
  let mut copier := copier
  let mut out : Array UInt32 := Array.emptyWithCapacity count
  let mut stopped := false
  let mut lastTok : Option UInt32 := none
  for _ in [0:count / stepBatch + 1] do
    if out.size ≥ count then break
    let left := count - out.size
    if m.position ≥ m.most then refuse "no room left in the model's caches"
    let b := min left (min stepBatch (m.most - m.position))
    m ← m.ensureScores runner (m.position + b - 1)
    let mut lists : Array (UInt64 × Nat) := Array.emptyWithCapacity (b * 3)
    for k in [0:b] do
      lists := lists.push (m.posCmdsAt + ((m.position + k) * 24).toUInt64, 6)
      lists := lists.push m.allCmd
      lists := lists.push (m.saveCmdsAt + (k * 24).toUInt64, 6)
    runner ← runner.sendMany lists #[] (watch := !hidden)
    let mut picked : Array UInt32 := Array.emptyWithCapacity b
    if hidden then
      let some c := copier | refuse "confidential mode requires a copy engine"
      let t0 ← Hw.ticks
      let (c, brought) ← c.bring (m.smallAt + pickedAt) (b * 256) (after := some (runner.base + Runner.markAt, runner.mark)) (ms := 20000)
      let dt := (← Hw.ticks) - t0
      runner := { runner with spent := #[runner.spent[0]!, runner.spent[1]!, runner.spent[2]! + dt] }
      copier := some c
      for k in [0:b] do picked := picked.push (get32 brought (k * 256))
    else
      for k in [0:b] do picked := picked.push (← peek (m.small + pickedAt + (k * 256).toUInt64))
    let batchStart := m.position
    let mut stopAt : Option Nat := none
    for j in [0:b] do
      let tok := picked[j]!
      if stop tok then
        stopAt := some j
        break
      out := out.push tok
    match stopAt with
    | some j =>
      -- Step `j` fed the previous token at `batchStart + j` and predicted `picked[j]`;
      -- steps `j+1..b-1` wrote speculative KV entries past the stop token.
      m := { m with position := batchStart + j + 1 }
      stopped := true
      lastTok := none
      break
    | none =>
      m := { m with position := batchStart + b }
      lastTok := picked[b - 1]?
  return (runner, copier, m, out, stopped, lastTok)

/-- How long each kind of job takes: the first thirteen of a token and the last five, each sent `times`
times over in one sending, as position `position` would have it. Returns a line for each, in
hundredths of a microsecond a job by the processor's count (`ticksAMilli` of them to a millisecond).
The model's own slots are put back after. What is in the arrays afterwards is not an answer to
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
  for i in [0:m.plan.size] do
    let (_, program, code, groups, arrays) := m.plan[i]!
    let groups := if m.scores.contains i then m.scoreGroups else groups
    discard <| r.placeJob i program code groups arrays
  return (r, told)

/-- Takes `prompt` in and returns the tokens the card picks after it: `count` of them, or fewer when
`stop` says a picked token ends the answer (that token is not returned). -/
def answer (m : Qwen) (runner : Runner) (copier : Option Copier) (prompt : Array UInt32)
    (count : Nat) (stop : UInt32 → Bool) (batch : Nat := maxBatch) :
    Job (Runner × Option Copier × Qwen × Array UInt32) := do
  let (runner, copier, m, first) ← m.promptFirst runner copier prompt
  if count == 0 || stop first then return (runner, copier, m, #[])
  if count == 1 then return (runner, copier, m, #[first])
  let (runner, copier, m, rest, _, _) ← m.generateMore runner copier (count - 1) stop batch
  return (runner, copier, m, #[first] ++ rest)

end Qwen

end Uniml.Model
