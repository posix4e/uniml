/-
Jobs for the compute engine, queued and sent together.

A runner owns two megabytes of card memory, mapped into its channel's address space as one large
page: room for programs and for the description and table of arrays of each queued job. They are in
card memory and not in memory shared with the host because the card reads them for every job, and
reading from the host's memory cost about 3 microseconds a job. It also owns a little shared memory,
for the list of commands that launches the jobs and for the mark the card writes when the engine is
idle again: those two the guest and the card both use. Jobs
are queued with `add` and sent with `go`, which returns when the mark has been written. Jobs sent
together run in the order they were added. A queue can also be kept and sent again and again
(`again`), which is how a model's fixed sequence of jobs is run for each token.
-/
import Uniml.Gpu.Compute

namespace Uniml.Gpu

open Kernel

structure Runner where
  channel : Channel
  engine : Engine
  /-- The card memory, and where the channel sees it. -/
  card : UInt64
  base : UInt64
  /-- The shared memory, which the channel sees 2 MiB above `base`. -/
  room : Lent
  /-- Bytes of the room's first megabyte, which holds programs, in use. -/
  programs : Nat := 0
  /-- Bytes of the static command-list area in card memory in use. -/
  baked : Nat := 0
  /-- Commands queued and not yet sent, and how many jobs they launch. -/
  queued : Array UInt32 := #[]
  jobs : Nat := 0
  mark : UInt32 := 0
  /-- The compute engine has been bound on the channel. -/
  bound : Bool := false
  /-- How many of the queued commands come before the first launch. -/
  lead : Nat := 0
  /-- The processor's count of time spent, over all sendings: writing the list, having the card take
  it, and waiting for the mark. -/
  spent : Array UInt64 := #[0, 0, 0]

namespace Runner

/-- In the card memory: programs from 0, then a place for each queued job, then the table of
launch-wide numbers every job is given (all zero). -/
def cardBytes : Nat := 0x200000
def slotsAt : UInt64 := 0x100000
def slotBytes : UInt64 := 0x300
def slots : Nat := 1024
def bakedAt : UInt64 := 0x1c0000
def bakedBytes : Nat := 0x20000
def numbersAt : UInt64 := 0x1e0000

/-- In the shared memory, as the channel sees it from `base`: the list of commands and the mark. -/
def roomBytes : Nat := 0x40000
def listAt : UInt64 := 0x200000
def markAt : UInt64 := 0x220000

/-- The most arrays one job may name. -/
def mostArrays : Nat := 16

/-- Writes bytes, a multiple of four of them, into card memory. -/
def put (address : UInt64) (bytes : ByteArray) : Job Unit := do
  for i in [0:bytes.size / 4] do poke (address + (4 * i).toUInt64) (get32 bytes (4 * i))

/-- A runner on a channel, its memory mapped from `base`: 4 MiB of the channel's address space that
nothing else uses, on a boundary of 2 MiB, clear of the two stretches the engine keeps for threads'
own memory (see `computeReady`). -/
def fresh (channel : Channel) (engine : Engine) (base : UInt64 := 0x1000000000) : Job Runner := do
  let card ← grab cardBytes 0x200000
  channel.session.space.mapLarge base card cardBytes
  let room ← lend roomBytes
  channel.session.space.map (base + listAt) room.at_ roomBytes (system := room.system)
  discard <| channel.session.space.flush
  discard <| make channel.session.client channel.handle 0xbeef00c0 0xcbc0
  return { channel, engine, card, base, room }

/-- Puts a program in card memory and gives its address. Every program has a place of its own for
good: the card remembers a program by where it is. -/
def load (r : Runner) (p : Program) : Job (Runner × UInt64) := do
  let bytes := p.words.foldl push32 ByteArray.empty
  let at_ := roundUp r.programs 0x1000
  if at_ + bytes.size > 0x100000 then refuse "no room left for programs"
  put (r.card + at_.toUInt64) bytes
  return ({ r with programs := at_ + bytes.size }, r.base + at_.toUInt64)

/-- Writes a static list of commands into card memory once, returning its address in the channel's
space and its word count. -/
def bake (r : Runner) (words : Array UInt32) : Job (Runner × UInt64 × Nat) := do
  let bytes := words.size * 4
  let at_ := roundUp r.baked 16
  if at_ + bytes > bakedBytes then refuse "no room left for baked commands"
  put (r.card + bakedAt + at_.toUInt64) (words.foldl push32 ByteArray.empty)
  return ({ r with baked := at_ + bytes }, r.base + bakedAt + at_.toUInt64, words.size)

/-- Writes the description and array table of one job into slot `slotIndex` in card memory, returning
its description address in the channel's space. -/
def placeJob (r : Runner) (slotIndex : Nat) (p : Program) (code : UInt64) (groups : Nat)
    (arrays : Array (UInt64 × Nat)) : Job UInt64 := do
  if arrays.size > mostArrays then refuse "a job with more arrays than there is room to name"
  if slotIndex ≥ slots then refuse "more jobs than slots"
  let slot := slotsAt + slotIndex.toUInt64 * slotBytes
  let mut names := zeros (16 * mostArrays)
  for i in [0:arrays.size] do
    names := set64 names (16 * i) arrays[i]!.1
    names := set32 names (16 * i + 8) arrays[i]!.2.toUInt32
  put (r.card + slot + 0x200) (names.extract 0 (16 * arrays.size))
  put (r.card + slot) (describe p code groups #[(r.base + numbersAt, 0x800), (r.base + slot + 0x200, 16 * mostArrays)])
  return r.base + slot

/-- Sends a sequence of command lists (already in the channel's address space), followed by a mark
written via `r.room` at `scratchWords`, and waits unless `watch` is off. -/
def sendMany (r : Runner) (lists : Array (UInt64 × Nat)) (scratch : Array UInt32 := #[])
    (ms : Nat := 20000) (watch : Bool := true) : Job Runner := do
  let mark := r.mark + 1
  let done := r.base + markAt
  let markCmd : Array UInt32 :=
    #[commands 0 0x005c 5, done.toUInt32 &&& 0xfffffffc, (done >>> 32).toUInt32, mark, 0, 0x00100001]
  let buf := scratch ++ markCmd
  if buf.size * 4 > 0x20000 then refuse "too many scratch commands"
  let t0 ← Hw.ticks
  r.room.store 0 (buf.foldl push32 ByteArray.empty)
  let t1 ← Hw.ticks
  let markAddr := r.base + listAt + (scratch.size * 4).toUInt64
  let allLists := lists.push (markAddr, markCmd.size)
  let channel ← r.channel.runMany r.engine allLists ms
  let t2 ← Hw.ticks
  if !watch then
    let spent := #[r.spent[0]! + (t1 - t0), r.spent[1]! + (t2 - t1), r.spent[2]!]
    return { r with channel, mark, spent }
  let finished ← r.room.await (markAt - listAt).toNat mark ms
  let t3 ← Hw.ticks
  let spent := #[r.spent[0]! + (t1 - t0), r.spent[1]! + (t2 - t1), r.spent[2]! + (t3 - t2)]
  discard <| heard
  if !finished then
    let card := (← get).card
    let mut noted := ""
    for register in [0x00b83080, 0x00b83084, 0x00b83088, 0x00b8308c, 0x00b83090, 0x00b83094] do
      noted := noted ++ " " ++ hex (← card.read register).toNat 8
    refuse s!"the card did not finish batched work in {ms} ms; its note of a fault reads{noted}"
  return { r with channel, mark, spent }

/-- Sends a list of commands and waits until the engine is idle again. With `watch` off it does not
wait: whoever sent it has something else wait for the mark, at `r.base + markAt`, to be `r.mark`. -/
def send (r : Runner) (commands_ : Array UInt32) (jobs : Nat) (ms : Nat) (watch : Bool := true) : Job Runner := do
  let mark := r.mark + 1
  let done := r.base + markAt
  -- Last in the list: when the engine has nothing left to do, write the mark.
  let list := commands_ ++ #[commands 0 0x005c 5, done.toUInt32 &&& 0xfffffffc, (done >>> 32).toUInt32, mark, 0, 0x00100001]
  if list.size * 4 > 0x20000 then refuse "too many commands queued"
  let t0 ← Hw.ticks
  r.room.store 0 (list.foldl push32 ByteArray.empty)
  let t1 ← Hw.ticks
  let channel ← r.channel.run r.engine (r.base + listAt) list.size
  let t2 ← Hw.ticks
  if !watch then return { r with channel, mark }
  let finished ← r.room.await (markAt - listAt).toNat mark ms
  let t3 ← Hw.ticks
  let spent := #[r.spent[0]! + (t1 - t0), r.spent[1]! + (t2 - t1), r.spent[2]! + (t3 - t2)]
  discard <| heard
  if !finished then
    -- What the card's memory unit noted of a fault, if there was one: the address, whose it was,
    -- and what kind.
    let card := (← get).card
    let mut noted := ""
    for register in [0x00b83080, 0x00b83084, 0x00b83088, 0x00b8308c, 0x00b83090, 0x00b83094] do
      noted := noted ++ " " ++ hex (← card.read register).toNat 8
    refuse s!"the card did not finish {jobs} jobs in {ms} ms; its note of a fault reads{noted}"
  return { r with channel, mark, spent }

/-- Sends what is queued, waits until the engine is idle again, and empties the queue. -/
def go (r : Runner) (ms : Nat := 20000) (watch : Bool := true) : Job Runner := do
  if r.queued.isEmpty then return r
  let r ← r.send r.queued r.jobs ms watch
  return { r with queued := #[], jobs := 0, lead := 0 }

/-- Sends the first `jobs` of what is queued and keeps all of it queued, to be sent again: for a
sequence of jobs that is run over and over, with only what is in the arrays changing. -/
def again (r : Runner) (jobs : Nat) (ms : Nat := 20000) : Job Runner := do
  if jobs == 0 || jobs > r.jobs then refuse "asked to send jobs that are not queued"
  r.send (if jobs == r.jobs then r.queued else r.queued.extract 0 (r.lead + computeLaunchWords * jobs)) jobs ms

/-- Changes how many groups of threads a job runs in. -/
def resize (r : Runner) (job groups : Nat) : Job Unit := do
  if job ≥ slots then refuse "asked to change a job outside the slot table"
  poke (r.card + slotsAt + job.toUInt64 * slotBytes + 128) groups.toUInt32

/-- Queues one job: the program at `code`, in `groups` groups of threads, over the arrays given (each
an address in the channel's space and a length in bytes), in the order the program names them. -/
def add (r : Runner) (p : Program) (code : UInt64) (groups : Nat) (arrays : Array (UInt64 × Nat)) : Job Runner := do
  if arrays.size > mostArrays then refuse "a job with more arrays than there is room to name"
  let r ← if r.jobs == slots then r.go else pure r
  let slot := slotsAt + r.jobs.toUInt64 * slotBytes
  let mut names := zeros (16 * mostArrays)
  for i in [0:arrays.size] do
    names := set64 names (16 * i) arrays[i]!.1
    names := set32 names (16 * i + 8) arrays[i]!.2.toUInt32
  -- Only as much of the table as has names in it: what is left over from an earlier job is not read.
  put (r.card + slot + 0x200) (names.extract 0 (16 * arrays.size))
  put (r.card + slot) (describe p code groups #[(r.base + numbersAt, 0x800), (r.base + slot + 0x200, 16 * mostArrays)])
  let ready := if r.bound then #[] else computeReady
  let lead := if r.jobs == 0 then ready.size else r.lead
  return { r with queued := r.queued ++ ready ++ computeLaunch (r.base + slot), jobs := r.jobs + 1, bound := true, lead }

end Runner

end Uniml.Gpu
