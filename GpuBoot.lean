import Uniml.Gpu.Start
import Uniml.Gpu.Runner
import Uniml.Gpu.Copy
import Uniml.Gpu.Programs
import Uniml.Sha256Stream
import Uniml.Model.Qwen
import Uniml.Text.Tokens
import Uniml.Proof
import Kernel.Net.Serve
import Kernel.Quote
import Platform

/-! Starts the firmware of an NVIDIA H100 passed through to the guest, from a trust domain, and says
what the firmware reports: the first thing a driver for the card has to do, and the proof that the
card is being driven from here and not by Linux.

The three firmware files (NVIDIA's, as Linux distributions ship them for the open driver) are not in
the image. They are sent to it over TCP, port 5005, by `scripts/send-firmware`, and the largest goes
straight into memory shared with the card. Then one more message says start. The card checks the files'
signatures; this program does not, and does not need to trust who sent them.

    scripts/build-efi tdx gpu-boot && scripts/run-gpu gpu-boot      and, beside it,
    scripts/send-firmware /lib/firmware/nvidia

What goes over the connection: a letter, four bytes of length (most significant first), then that many
bytes. `f` is the first-stage image, `b` the boot loader, `g` the firmware proper, `s` (of no length)
says start. Each is answered with lines of text.

The card is in its ordinary mode: nothing here is private from the host. Never in an image that
serves anything. -/

open Kernel
open Uniml.Gpu
open Uniml.Model (Qwen)

def say (line : String) : IO Unit := Platform.write (line ++ "\n").toUTF8

/-- The signatures in the firmware file that go with this card: in its ordinary mode, and in its
confidential mode. -/
def signatureNames : String × String := (".fwsignature_gh100", ".fwsignature_cc_gh100")

/-- Weights on their way into card memory. -/
structure Loading where
  /-- How many bytes are to come in all. -/
  bytes : Nat
  /-- Confidential mode: bytes accumulate in private guest memory and move by copy-engine decrypt. -/
  hidden : Bool := false
  /-- Shared memory they arrive in (ordinary mode), and how much of it is filled. -/
  staging : UInt64
  staged : Nat := 0
  /-- Private chunk buffer (confidential mode), and its size. -/
  buf : ByteArray := ByteArray.empty
  chunkBytes : Nat := 16 <<< 20
  /-- How many are in card memory. -/
  moved : Nat := 0
  /-- Where the program that moves them is (ordinary mode). -/
  copy : UInt64
  hash : Uniml.Sha256.Stream := {}
  began : UInt64

/-- What the machine has, for as long as it runs. -/
structure Machine where
  card : Card
  seat : Seat
  fmc : Option Fmc := none
  loader : Option Loader := none
  /-- Where the firmware proper was put as it arrived, and how much room was set aside there. -/
  arrived : UInt64 := 0
  /-- The firmware proper, found in what arrived: where, how long, and its two signatures. -/
  image : Option (UInt64 × Nat × ByteArray × ByteArray) := none
  /-- SHA-256 of the GSP `.fwimage` section as settled. -/
  firmwareHash : ByteArray := Uniml.Proof.zeroHash
  /-- The guest's ephemeral X25519 sealing key pair, drawn at boot. -/
  sealKey : Uniml.Proof.SealKey
  running : Option Running := none
  tried : Bool := false
  channelTried : Bool := false
  /-- What work on the card is done against, once a channel is up. -/
  world : Option World := none
  runner : Option Runner := none
  copier : Option Copier := none
  loading : Option Loading := none
  /-- The weights in card memory: how many bytes, and their hash. -/
  weights : Option (Nat × ByteArray) := none
  /-- The tokenizer's vocabulary, as it was sent, and its hash. -/
  tokens : Option (Uniml.Text.Tokens × ByteArray) := none
  model : Option Qwen := none
  /-- Multi-turn OS session state: whether a session is active in the KV cache, and an un-fed
  last token if the prior turn hit `maxNew` without stopping on an end token. -/
  osStarted : Bool := false
  osNeedsToken : Option UInt32 := none
  osMode : UInt8 := 0
  /-- Where requests for quotes are put for the host to see (`Kernel/Quote.lean`): nowhere until the
  first is made. Once the host has taken a request and not finished it, that memory is the host's to
  write whenever it likes, and no more are asked. -/
  quoteAt : UInt64 := 0
  quoteLost : Bool := false

/-- What one connection is in the middle of. -/
structure Upload where
  head : ByteArray := .empty
  kind : UInt8 := 0
  want : Nat := 0
  got : Nat := 0
  held : ByteArray := .empty

def fail {α : Type} (why : String) : IO α := throw (IO.userError why)

/-- What an error says. Everything here fails with words of its own; the image has no room for the
runtime's way of putting every other kind of error into words. -/
def words (e : IO.Error) : String :=
  match e with
  | .userError said => said
  | _ => "an error with no words"

/-- The firmware proper has all arrived at `m.arrived`, `length` bytes: its image found, moved down to
start on a page if it does not, and its signature taken. -/
def settle (m : Machine) (length : Nat) : IO Machine := do
  let (tableAt, count, namesIndex) ← IO.ofExcept (elfTable (← Hw.load m.arrived 64) length)
  let table ← Hw.load (m.arrived + tableAt.toUInt64) (count * 64).toUSize
  let (namesAt, namesSize) := elfSection table namesIndex
  if namesSize > 65536 || namesAt + namesSize > length then fail "firmware: its names are not inside the file"
  let names ← Hw.load (m.arrived + namesAt.toUInt64) namesSize.toUSize
  let (imageAt, imageBytes) ← IO.ofExcept (elfFind table names length ".fwimage")
  if imageBytes == 0 || imageBytes % page != 0 then fail s!"firmware: an image of {imageBytes} bytes"
  let signed (name : String) : IO ByteArray := do
    let (at_, bytes) ← IO.ofExcept (elfFind table names length name)
    if bytes == 0 || bytes > 65536 then fail s!"firmware: a signature of {bytes} bytes"
    Hw.load (m.arrived + at_.toUInt64) bytes.toUSize
  let signature ← signed signatureNames.1
  let confidential ← signed signatureNames.2
  -- Down to the page boundary below it, a megabyte at a time from the front, hashing `.fwimage`
  -- on the way so nothing is written over before it has been read.
  let down := imageAt % page
  let to := m.arrived + (imageAt - down).toUInt64
  let step := 1 <<< 20
  let mut fwStream : Uniml.Sha256.Stream := {}
  for i in [0:(imageBytes + step - 1) / step] do
    let n := min step (imageBytes - i * step)
    let chunk ← Hw.load (to + (down + i * step).toUInt64) n.toUSize
    if down != 0 then Hw.store (to + (i * step).toUInt64) chunk
    fwStream := fwStream.take chunk
  return { m with image := some (to, imageBytes, signature, confidential), firmwareHash := fwStream.done }

/-- Starts the card, saying each step on the console, and what came of it for whoever asked. -/
def begin (m : Machine) : IO (Machine × String) := do
  if m.tried then return (m, "the card has been started once already; it needs a reset before another try\n")
  let (some fmc, some loader, some (image, imageBytes, signature, signatureConfidential)) := (m.fmc, m.loader, m.image)
    | return (m, "not all three firmware files have arrived\n")
  let tell (line : String) : IO Unit := say s!"gpu-boot: {line}"
  let m := { m with tried := true }
  let before ← Efi.millis
  try
    let running ← start m.card { fmc, loader, image, imageBytes, signature, signatureConfidential } m.seat tell
    let mut told := s!"the firmware is up; it calls the card: {running.name}\nthe card says it has {running.memory >>> 20} MiB\n"
    for (first, last) in running.regions do
      told := told ++ s!"usable memory from {hex first.toNat 12} to {hex last.toNat 12}: {(last - first + 1) >>> 20} MiB\n"
    told := told ++ s!"started in {(← Efi.millis) - before} ms\n"
    say s!"gpu-boot: {told}"
    return ({ m with running := some running }, told)
  catch e =>
    tell s!"FAILED: {words e}"
    return (m, s!"FAILED: {words e}\nthe steps before it are on the guest's console\n")

/-- The bits of the single-precision number that is half of `m`, for `m` below 2^24. The guest has
no floating point; what a program on the card should answer is worked out in whole numbers. -/
def halves (m : Nat) : UInt32 :=
  if m == 0 then 0 else
    let top := Nat.log2 m
    ((top + 126) <<< 23 ||| ((m <<< (23 - top)) &&& 0x7fffff)).toUInt32

def wordsToBytes (words : Array UInt32) : ByteArray := words.foldl push32 ByteArray.empty

def hexOf (bytes : ByteArray) : String := bytes.foldl (fun s b => s ++ hex b.toNat 2) ""

/-- Where things are in the channel's address space. The engine keeps 16 MiB below 4 GiB and what is
from 4 GiB up for threads' own memory, so ours is either well below or well above. -/
def ringAt : UInt64 := 0x00100000
def trialAt : UInt64 := 0x00200000
def stateAt : UInt64 := 0x40000000
def roomAt : UInt64 := 0x1000000000
def stagingAt : UInt64 := 0x1100000000
def arraysAt : UInt64 := 0x1200000000
def copyAt : UInt64 := 0x1300000000
def weightsAt : UInt64 := 0x2000000000

/-- Whether the weights are mapped in pages of 2 MiB. -/
def largePages : Bool := true

/-- How much arrives before it is moved to card memory. -/
def stagingBytes : Nat := 16 <<< 20

/-- Three compiled programs run on the card, each over 4,096 numbers in memory shared with it, and
every number each writes checked against what it should be. -/
def programTrial (runner : Runner) (copier : Copier) (ticksAMilli : UInt64) : Job (Runner × Copier × String) := do
  let count := 4096
  let bytes := 4 * count
  -- The numbers, then a stretch for each program to write to: in confidential mode a stretch
  -- that was read is not written to again (see `Uniml.Gpu.Rm`).
  let arrays ← lend (4 * bytes)
  runner.channel.session.space.map arraysAt arrays.at_ (4 * bytes) (system := arrays.system)
  discard <| runner.channel.session.space.flush
  arrays.store 0 (wordsToBytes ((Array.range count).map halves))
  let mut runner := runner
  let mut copier := copier
  let mut told := ""
  let mut out := 0
  let hidden := (← get).carrier.isSome
  for (name, program, expected) in
      ([("copies each number", Programs.copy, fun i => halves i),
        ("doubles each number and adds one", Programs.twicePlusOne, fun i => halves (2 * i + 2)),
        ("adds each number and the seven after it, going round at the end", Programs.sumOfEight,
          fun i => halves ((List.range 8).foldl (fun sum k => sum + (i + k) % count) 0))]
        : List (String × Program × (Nat → UInt32))) do
    let (r, code) ← runner.load program
    out := out + bytes
    arrays.store out (wordsToBytes (Array.replicate count 0xffffffff))
    let before ← Hw.ticks
    let r ← r.add program code (count / program.group) #[(arraysAt, bytes), (arraysAt + out.toUInt64, bytes)]
    -- In confidential mode nothing here waits for the program or reads card memory: the copy
    -- engine waits for the program's mark on the card, and brings the numbers out enciphered.
    runner ← r.go (watch := !hidden)
    let done := (runner.base + Runner.markAt, runner.mark)
    let mut got := ByteArray.empty
    if hidden then
      let (c, brought) ← copier.bring (arraysAt + out.toUInt64) bytes (after := some done)
      copier := c
      got := brought
    let took := (← Hw.ticks) - before
    if !hidden then
      got ← arrays.load out bytes
      -- The same by the copy engine, to hold the two ways to each other.
      let (c, brought) ← copier.bring (arraysAt + out.toUInt64) bytes (after := some done)
      copier := c
      if brought != got then refuse s!"the copy engine brought out other numbers than the program that {name} left"
    let mut wrong := 0
    for i in [0:count] do
      if get32 got (4 * i) != expected i then wrong := wrong + 1
    if wrong != 0 then
      refuse s!"the program that {name}: {wrong} of {count} numbers wrong; the first four are {(List.range 4).map (fun i => hex (get32 got (4 * i)).toNat)}"
    told := told ++ s!"a compiled program that {name}: all {count} right, {program.words.size / 4} instructions"
    told := told ++ (if ticksAMilli != 0 then s!", {took * 1000 / ticksAMilli} microseconds from launch to {if hidden then "the numbers opened here" else "done"}\n" else "\n")
  return (runner, copier, told)

/-- The copy engine on a channel of its own beside the runner's: bytes put in card memory are
brought out by it and are the same. In confidential mode they go in by copy-engine decrypt too. -/
def copyTrial (runner : Runner) (ticksAMilli : UInt64) : Job (Copier × String) := do
  let hidden := (← get).carrier.isSome
  let before ← Efi.millis
  let mut copier ← Copier.fresh runner.channel runner.engine 3 copyAt
  let made := (← Efi.millis) - before
  let bytes := 16384
  let kept ← grab bytes
  let keptAt := copyAt + 0x800000
  runner.channel.session.space.map keptAt kept bytes
  discard <| runner.channel.session.space.flush
  let pattern := ByteArray.mk ((Array.range bytes).map fun i => (i * 7 + 3).toUInt8)
  if hidden then
    copier ← copier.send keptAt pattern
  else
    Runner.put kept pattern
  let mut times := ""
  -- Twice: the second time the card's count of what it has enciphered has moved on.
  for _ in [0:2] do
    let before ← Hw.ticks
    let (c, got) ← copier.bring keptAt bytes
    copier := c
    if got != pattern then refuse s!"the copy engine brought out other bytes than were put in: {shown (got.extract 0 16)}"
    if ticksAMilli != 0 then times := times ++ s!" {((← Hw.ticks) - before) * 1000 / ticksAMilli}"
  return (copier, s!"a copy channel made in {made} ms; the copy engine brought {bytes} bytes out of card memory{if hidden then ", enciphered in and out," else ""} twice, in{times} microseconds\n")

/-- A channel on the started card, and things sent down it: a list of commands that does nothing,
one that has the card's compute engine write sixteen bytes we chose into memory we share with it,
and three compiled programs. What is left is a runner and a copier ready for more. -/
def channelTrial (running : Running) : Job (Runner × Copier × String) := do
  let mut told := ""
  -- How fast card memory is through the opening in the registers.
  let before ← Efi.millis
  let scratch ← grab (1 <<< 20)
  let took := (← Efi.millis) - before
  poke scratch 0x600dcafe
  if (← peekFresh scratch) != 0x600dcafe then refuse "card memory does not read back what was written"
  let hidden := (← get).carrier.isSome
  told := told ++ s!"card memory {if hidden then "by way of the firmware" else "through the registers"}: a megabyte zeroed in {took} ms\n"
  let before ← Efi.millis
  let beforeTicks ← Hw.ticks
  let engine ← prepare running.client running.subdevice
  -- The processor's count of time against the clock, over a stretch long enough to tell.
  let spent := (← Efi.millis) - before
  let spentTicks := (← Hw.ticks) - beforeTicks
  let ticksAMilli := if spent ≥ 20 then spentTicks / spent else 0
  told := told ++ s!"the engine's starting state worked out in {spent} ms\n"
  let before ← Efi.millis
  let channel ← Channel.fresh engine 2 2 ringAt stateAt 4096
  told := told ++ s!"a channel made in {(← Efi.millis) - before} ms\n"
  let list ← lend 0x10000
  channel.session.space.map trialAt list.at_ 0x10000 (system := list.system)
  let target ← lend 4096
  channel.session.space.map (trialAt + 0x10000) target.at_ 4096 (system := target.system)
  discard <| channel.session.space.flush
  -- Nothing, to the channel itself.
  list.store32 0 (commands 0 0x8 1)
  list.store32 4 0
  let channel ← channel.run engine trialAt 2
  discard <| heard
  told := told ++ "the card took a list of commands that does nothing\n"
  -- The compute engine, bound at slot 1, told to write four words where we can see them.
  let runner ← Runner.fresh channel engine roomAt
  let sent : Array UInt32 := #[0x756e696d, 0x6c206f6e, 0x20746865, 0x20483130]
  let words : Array UInt32 :=
    #[commands 1 0 1, 0xcbc0,
      commands 1 0x180 5, 16, 1, 0, (trialAt + 0x10000).toUInt32, 16,
      commands 1 0x1b0 1, 0x11,
      (0x60000000 : UInt32) ||| ((4 : UInt32) <<< 16) ||| ((1 : UInt32) <<< 13) ||| ((0x1b4 : UInt32) >>> 2)] ++ sent
  list.store 0x100 (wordsToBytes words)
  let before ← Efi.millis
  let channel ← runner.channel.run engine (trialAt + 0x100) words.size
  let runner := { runner with channel }
  let arrived ← target.await 12 sent[3]! 2000
  let took := (← Efi.millis) - before
  discard <| heard
  let mut got : Array UInt32 := #[]
  -- The last word was looked at while waiting, which in confidential mode spoils it.
  for i in [0:3] do got := got.push (← target.load32 (4 * i))
  got := got.push (if arrived then sent[3]! else 0)
  if !arrived || got != sent then
    refuse s!"the compute engine did not write what it was sent: {got.toList.map (fun w => hex w.toNat)}"
  told := told ++ s!"the compute engine wrote the sixteen bytes it was sent into {if hidden then "card memory" else "shared memory"}, in {took} ms\n"
  let (copier, copied) ← copyTrial runner ticksAMilli
  let (runner, copier, more) ← programTrial runner copier ticksAMilli
  return (runner, copier, told ++ copied ++ more)

/-- In confidential mode: what of card memory can be reached, and how. -/
def hiddenTrial : Job String := do
  let mut told := ""
  let scratch ← grab 0x20000
  let step (what : String) (action : Job String) : Job String := do
    let before ← Efi.millis
    let said ← action
    let line := s!"{what}: {said} ({(← Efi.millis) - before} ms)"
    tell line
    return line ++ "\n"
  let pattern (n : Nat) : ByteArray := ByteArray.mk ((Array.range n).map fun i => (i * 3 + 1).toUInt8)
  told := told ++ (← step "card memory set by the firmware to 5a, 32 bytes of it read, and read again" do
    cardSet scratch 4096 0x5a
    let (plain, crossed) ← cardReadBoth scratch 32
    let again ← cardRead scratch 32
    return s!"first {shown (plain.extract 0 8)}, which crossed as {shown (crossed.extract 0 8)}; second {shown (again.extract 0 8)}: {if again == crossed then "what crossed the first time, so the read left them enciphered" else "something else"}")
  told := told ++ (← step "65,536 bytes written to pages nothing had crossed, then read back" do
    cardWrite (scratch + 0x10000) (pattern 65536)
    return if (← cardRead (scratch + 0x10000) 65536) == pattern 65536 then "the same" else "NOT the same")
  told := told ++ (← step "what the opening in the registers shows of card memory" do
    let r ← opening scratch
    return hex (← (← get).card.read r).toNat 8)
  return told

def tryChannel (m : Machine) : IO (Machine × String) := do
  let some running := m.running | return (m, "the card is not started\n")
  if m.channelTried then return (m, "a channel has been tried once already on this start\n")
  let m := { m with channelTried := true }
  let tell (line : String) : IO Unit := say s!"gpu-boot: {line}"
  let some (_, last) := running.regions[0]? | return (m, "the firmware named no usable memory\n")
  let top := (last + 1) &&& ~~~(0xfffff : UInt64)
  let direct ← Hw.openDirect (m.card.registers + 0x00700000) (0x100000 : USize)
  tell (if direct then "the processor reaches the card's memory opening itself" else "the card's memory opening is reached by asking the host each time")
  let world : World := { card := m.card, queues := running.queues, free := top, floor := top - min top ((32 : UInt64) <<< 30), direct, say := tell }
  if let some keys := running.keys then
    -- Confidential mode: first, what of card memory can be reached at all.
    let staging ← Hw.allocSecond 0x100000
    if staging == 0 then return (m, "no shared memory left for the card\n")
    let carrier : Carrier := { out := keys.named "cpu_gsp_dma", back := keys.named "gsp_cpu_dma",
                               client := running.client, subdevice := running.subdevice, staging, room := 0x100000,
                               named := keys.named }
    let world := { world with carrier := some carrier }
    let first ← try
        let (told, world) ← hiddenTrial.run world
        pure (some (told, world))
      catch e =>
        tell s!"FAILED: {words e}"
        pure none
    let some (before, world) := first
      | return (m, "FAILED: card memory by way of the firmware\nthe steps before it are on the guest's console\n")
    try
      let ((runner, copier, told), world) ← (channelTrial running).run world
      say s!"gpu-boot: {told}"
      return ({ m with world := some world, runner := some runner, copier := some copier }, before ++ told)
    catch e =>
      tell s!"FAILED: {words e}"
      return ({ m with world := some world }, before ++ s!"FAILED: {words e}\nthe steps before it are on the guest's console\n")
  try
    let ((runner, copier, told), world) ← (channelTrial running).run world
    say s!"gpu-boot: {told}"
    return ({ m with world := some world, runner := some runner, copier := some copier }, told)
  catch e =>
    tell s!"FAILED: {words e}"
    return (m, s!"FAILED: {words e}\nthe steps before it are on the guest's console\n")

/-- Runs work on the card against what the machine holds, and keeps what it changed. -/
def Machine.work {α : Type} (m : Machine) (action : Runner → Job (Runner × α)) : IO (Machine × α) := do
  let (some world, some runner) := (m.world, m.runner) | fail "no channel has been set up"
  let ((runner, answer), world) ← (action runner).run world
  return ({ m with world := some world, runner := some runner }, answer)

/-- Runs work on the card with both the compute runner and copy engine, keeping what both changed. -/
def Machine.workCopy {α : Type} (m : Machine) (action : Runner → Option Copier → Job (Runner × Option Copier × α)) :
    IO (Machine × α) := do
  let (some world, some runner) := (m.world, m.runner) | fail "no channel has been set up"
  let ((runner, copier, answer), world) ← (action runner m.copier).run world
  return ({ m with world := some world, runner := some runner, copier }, answer)

/-- Makes ready to take `bytes` of a model's weights: card memory for them, mapped, and either
shared staging memory (ordinary mode) or a private chunk buffer for copy-engine decrypt. -/
def weightsBegin (m : Machine) (bytes : Nat) : IO Machine := do
  if m.weights.isSome || m.loading.isSome then fail "weights have been sent once already on this start"
  let (m, (hidden, staging, copy, chunkBytes)) ← m.workCopy fun runner copier => do
    let hidden := (← get).carrier.isSome
    let card ← grab (roundUp bytes 0x200000) 0x200000 false
    if largePages then runner.channel.session.space.mapLarge weightsAt card bytes
    else runner.channel.session.space.map weightsAt card bytes
    if hidden then
      let some c := copier | refuse "no copy engine has been set up"
      discard <| runner.channel.session.space.flush
      return (runner, some c, (true, 0, 0, c.room))
    let staging ← share stagingBytes
    runner.channel.session.space.map stagingAt staging stagingBytes (system := true)
    discard <| runner.channel.session.space.flush
    let (runner, copy) ← runner.load Programs.copy
    return (runner, copier, (false, staging, copy, stagingBytes))
  let buf := if hidden then ByteArray.emptyWithCapacity chunkBytes else ByteArray.empty
  return { m with loading := some { bytes, hidden, staging, buf, chunkBytes, copy, began := ← Efi.millis } }

/-- Moves what has been staged into card memory behind what is already there. -/
def weightsMove (m : Machine) (l : Loading) : IO (Machine × Loading) := do
  if l.hidden then
    if l.buf.isEmpty then return (m, l)
    let len := l.buf.size
    let (m, _) ← m.workCopy fun runner copier => do
      let some c := copier | refuse "no copy engine has been set up"
      let c ← c.send (weightsAt + l.moved.toUInt64) l.buf
      return (runner, some c, ())
    return (m, { l with moved := l.moved + len, buf := ByteArray.emptyWithCapacity l.chunkBytes })
  if l.staged == 0 then return (m, l)
  let (m, _) ← m.work fun runner => do
    let runner ← runner.add Programs.copy l.copy (roundUp l.staged 256 / 256)
      #[(stagingAt, l.staged), (weightsAt + l.moved.toUInt64, l.staged)]
    return (← runner.go, ())
  return (m, { l with moved := l.moved + l.staged, staged := 0 })

/-- More of the weights, from `bytes` at `at_`. -/
def weightsTake (m : Machine) (l : Loading) (bytes : ByteArray) (at_ size : Nat) : IO (Machine × Loading) := do
  let mut m := m
  let mut l := l
  let mut at_ := at_
  let mut left := size
  if l.hidden then
    for _ in [0:size / l.chunkBytes + 2] do
      if left == 0 then break
      let take := min left (l.chunkBytes - l.buf.size)
      let part := if at_ == 0 && take == bytes.size then bytes else bytes.extract at_ (at_ + take)
      l := { l with buf := l.buf ++ part }
      at_ := at_ + take
      left := left - take
      if l.buf.size == l.chunkBytes then (m, l) ← weightsMove m l
    let piece := if size == bytes.size then bytes else bytes.extract (at_ - size) at_
    return (m, { l with hash := l.hash.take piece })
  for _ in [0:size / stagingBytes + 2] do
    if left == 0 then break
    let take := min left (stagingBytes - l.staged)
    Hw.storeFrom (l.staging + l.staged.toUInt64) bytes at_.toUSize take.toUSize
    l := { l with staged := l.staged + take }
    at_ := at_ + take
    left := left - take
    if l.staged == stagingBytes then (m, l) ← weightsMove m l
  let piece := if size == bytes.size then bytes else bytes.extract (at_ - size) at_
  return (m, { l with hash := l.hash.take piece })

/-- All of the weights have arrived: the last of them moved, then all of it read back from card memory
and hashed again, as a check of the way there. -/
def weightsEnd (m : Machine) (l : Loading) : IO (Machine × String) := do
  let (m, l) ← weightsMove m l
  let arrived := (← Efi.millis) - l.began
  let hash := l.hash.done
  let before ← Efi.millis
  let mut m := m
  let mut back : Uniml.Sha256.Stream := {}
  let mut done := 0
  if l.hidden then
    for _ in [0:l.bytes / l.chunkBytes + 1] do
      if done ≥ l.bytes then break
      let take := min l.chunkBytes (l.bytes - done)
      let (m', brought) ← m.workCopy fun runner copier => do
        let some c := copier | refuse "no copy engine has been set up"
        let (c, got) ← c.bring (weightsAt + done.toUInt64) take (ms := 5000)
        return (runner, some c, got)
      m := m'
      back := back.take brought
      done := done + take
  else
    for _ in [0:l.bytes / stagingBytes + 1] do
      if done ≥ l.bytes then break
      let take := min stagingBytes (l.bytes - done)
      let (m', _) ← m.work fun runner => do
        let runner ← runner.add Programs.copy l.copy (roundUp take 256 / 256)
          #[(weightsAt + done.toUInt64, take), (stagingAt, take)]
        return (← runner.go, ())
      m := m'
      back := back.take (← Hw.load l.staging take.toUSize)
      done := done + take
  let read := (← Efi.millis) - before
  let same := back.done == hash
  let megabytes := l.bytes >>> 20
  let mut told := s!"weights: {l.bytes} bytes in card memory, SHA-256 {hexOf hash}\n"
  told := told ++ s!"they arrived and were moved there in {arrived} ms"
  if arrived > 0 then told := told ++ s!" ({megabytes * 1000 / arrived.toNat} MiB a second)"
  told := told ++ s!"\nread back from card memory and hashed again in {read} ms: {if same then "the same" else "NOT THE SAME"}\n"
  say s!"gpu-boot: {told}"
  return ({ m with loading := none, weights := if same then some (l.bytes, hash) else none }, told)

/-- Where the model's arrays are in the channel's address space. -/
def modelAt : UInt64 := 0x3000000000

/-- The model, set up on first use from the weights in card memory. -/
def modelReady (m : Machine) : IO (Machine × Qwen) := do
  if let some model := m.model then return (m, model)
  let some (bytes, hash) := m.weights | fail "no weights have been sent"
  let hashHex := hexOf hash
  let some cfg := Qwen.known.find? (fun c => c.weightsBytes == bytes && c.weightsHash == hashHex)
    | fail "the weights in card memory are not a model file this image knows"
  let before ← Efi.millis
  let (m, model) ← m.work fun runner => do
    let runner ← runner.go
    Qwen.fresh runner weightsAt modelAt (cfg := cfg)
  say s!"gpu-boot: {cfg.name} set up in {(← Efi.millis) - before} ms: {model.all} jobs for a token"
  return ({ m with model := some model }, model)

/-- Runs the model: `prompt` in, up to `count` tokens out. With `through`, the end tokens are never
picked and exactly `count` come out, which is how the reference ids were made. When `reset` is true,
resets KV cache position to 0 and clears any active OS session; when false, appends at `position`.
Returns the tokens, two times in milliseconds (prompt + first token, and the rest), and `needsToken`
if generation ended at `count` without a stop token. -/
def generate (m : Machine) (prompt : Array UInt32) (count : Nat) (through : Bool) (reset : Bool := true) :
    IO (Machine × Array UInt32 × UInt64 × UInt64 × Option UInt32) := do
  let (m, model) ← modelReady m
  let model := if reset then { model with position := 0 } else model
  if model.position + prompt.size + count > model.most then
    fail s!"more than the {model.most} positions there is room for (at {model.position}, need {prompt.size + count})"
  let never : UInt32 := if through then Qwen.endOfTurn else 0xffffffff
  let never2 : UInt32 := if through then Qwen.endOfText else 0xffffffff
  let (m, _) ← m.work fun runner => do
    model.never never never2
    return (runner, ())
  let stop (id : UInt32) : Bool := !through && (id == Qwen.endOfTurn || id == Qwen.endOfText)
  let before ← Efi.millis
  let startTicks ← Hw.ticks
  let startSpent := match m.runner with | some runner => runner.spent | none => #[0, 0, 0]
  let (m, (model, first)) ← m.workCopy fun runner copier => do
    let (runner, copier, model, tok) ← model.promptFirst runner copier prompt
    return (runner, copier, (model, tok))
  let middle ← Efi.millis
  let mut out : Array UInt32 := if count == 0 || stop first then #[] else #[first]
  let mut needsToken : Option UInt32 := if count > 0 && !stop first then some first else none
  let mut m := m
  let mut model := model
  if out.size == 1 && count > 1 then
    let batch := if through then Qwen.maxBatch else 16
    let (m', (model', more, stopped, lastTok)) ← m.workCopy fun runner copier => do
      let (runner, copier, model, more, stopped, lastTok) ← model.generateMore runner copier (count - 1) stop batch
      return (runner, copier, (model, more, stopped, lastTok))
    m := m'
    model := model'
    out := out ++ more
    needsToken := if stopped then none else lastTok
  let after ← Efi.millis
  -- Where the time went, by the processor's count, as shares of all of it.
  if let some runner := m.runner then
    let ticks := (← Hw.ticks) - startTicks
    let share (i : Nat) : UInt64 := (runner.spent[i]! - startSpent[i]!) * 1000 / (max ticks 1)
    say s!"gpu-boot: of the time, in thousandths: writing the list {share 0}, the card taking it {share 1}, waiting for the mark {share 2}"
  m := if reset then { m with osStarted := false, osNeedsToken := none, osMode := 0 } else m
  return ({ m with model := some model }, out, middle - before, after - middle, needsToken)

/-- How fast, in words. -/
def pace (prompt made : Nat) (first rest : UInt64) : String :=
  let perSecond (n : Nat) (ms : UInt64) : String := if ms == 0 then "too fast to time" else s!"{n * 1000 / ms.toNat} tokens a second"
  s!"{prompt} tokens in and the first out in {first} ms ({perSecond prompt first}); {made - min made 1} more in {rest} ms ({perSecond (made - min made 1) rest})"

/-- Times each kind of the model's jobs, as the Linux trial did, at position 149. -/
def askProfile (m : Machine) : IO (Machine × String) := do
  let (m, model) ← modelReady m
  let before ← Efi.millis
  let beforeTicks ← Hw.ticks
  Efi.idle
  for _ in [0:40] do Efi.idle
  let ticksAMilli := ((← Hw.ticks) - beforeTicks) / (max ((← Efi.millis) - before) 1)
  let (m, told) ← m.work fun runner => model.profile runner 149 200 ticksAMilli
  return (m, told)

/-- A request with token ids in it: how many new tokens, whether to go through the end tokens, then
the prompt's ids, all 32-bit numbers, least significant byte first. Answered with the new ids. -/
def askIds (m : Machine) (body : ByteArray) : IO (Machine × String) := do
  if body.size < 12 || body.size % 4 != 0 then fail "a request for ids that is not whole numbers"
  let count := (get32 body 0).toNat
  let through := get32 body 4 != 0
  let prompt := (Array.range (body.size / 4 - 2)).map fun i => get32 body (8 + 4 * i)
  let (m, out, first, rest, _) ← generate m prompt count through
  let ids := " ".intercalate (out.toList.map fun id => toString id.toNat)
  return (m, s!"ids: {ids}\n{pace prompt.size out.size first rest}\n")

/-- A question answered: how many new tokens at most (a 32-bit number), then text. The text goes in
as a user's turn in the model's chat form, with thinking off, and can not itself hold the form's
control words. Gives the tokens that went in, those that came out, the text they spell, and a line
about the pace. -/
def answerText (m : Machine) (body : ByteArray) : IO (Machine × Array UInt32 × Array UInt32 × ByteArray × String) := do
  if body.size < 5 then fail "a question with nothing in it"
  let (m, model) ← modelReady m
  let some (tokens, hash) := m.tokens | fail "no tokenizer has been sent"
  if hexOf hash != model.config.tokensHash then fail "the tokenizer that was sent is not the one this model knows"
  let count := (get32 body 0).toNat
  let plain (text : String) (out : Array UInt32) : IO (Array UInt32) :=
    IO.ofExcept (tokens.plainIds text.toUTF8 out)
  let mut prompt ← IO.ofExcept (tokens.plainIds ("user\n".toUTF8 ++ body.extract 4 body.size) #[Qwen.startOfTurn])
  prompt ← plain "\n" (prompt.push Qwen.endOfTurn)
  prompt ← plain "assistant\n" (prompt.push Qwen.startOfTurn)
  prompt ← plain "\n\n" (prompt.push 151667)
  prompt ← plain "\n\n" (prompt.push 151668)
  let (m, out, first, rest, _) ← generate m prompt count false
  return (m, prompt, out, tokens.text out, pace prompt.size out.size first rest)

/-- Bytes shown as text, each byte a character: what a terminal that reads UTF-8 turns back into the
text they spell. -/
def spelled (bytes : ByteArray) : String :=
  (List.range bytes.size).foldl (fun t i => t.push (Char.ofNat (bytes[i]!).toNat)) ""

/-- A request with a question in it (`answerText`), answered with the model's text. -/
def askText (m : Machine) (body : ByteArray) : IO (Machine × String) := do
  let (m, _, _, answer, pace) ← answerText m body
  return (m, s!"{spelled answer}\n--\n{pace}\n")

/-- GPU attestation fields for statements and responses: mode byte (0 ordinary, 1 confidential),
SHA-256 of the card's SPDM certificate chain, SHA-256 of (signed transcript || 96-byte signature),
and the hex lines to attach to the response. -/
def cardEvidence (m : Machine) : UInt8 × ByteArray × ByteArray × String :=
  match m.running with
  | some running =>
    match running.cardProof with
    | some cp =>
      (1, Uniml.Sha256.hash cp.chain, Uniml.Sha256.hash (cp.signed ++ cp.signature),
        s!"gpu-chain: {hexOf cp.chain}\ngpu-signed: {hexOf cp.signed}\ngpu-signature: {hexOf cp.signature}\n")
    | none => (0, Uniml.Proof.zeroHash, Uniml.Proof.zeroHash, "")
  | none => (0, Uniml.Proof.zeroHash, Uniml.Proof.zeroHash, "")

/-- Formats a TDREPORT and asks the host quoting service to turn it into a quote. -/
def quoteReport (m : Machine) (report : ByteArray) : IO (Machine × String) := do
  if report.size != 1024 then
    return (m, "no report: this is not a trust domain, and nothing ties this answer to a machine\n")
  let told := s!"report: {hexOf report}\n"
  -- A report can be checked only on this machine. The host is asked to have it made into a quote,
  -- which can be checked anywhere; a host with no service for that says so, and the report stands
  -- for whoever can have it quoted themselves.
  if m.quoteLost then return (m, told ++ "no quote: an earlier request was never finished by the host\n")
  let at_ ← if m.quoteAt != 0 then pure m.quoteAt else Hw.alloc Kernel.Quote.room
  let m := { m with quoteAt := at_ }
  let clock : BaseIO UInt64 := do
    match ← Efi.millis.toBaseIO with
    | .ok t => pure t
    | .error _ => pure 0
  match ← Kernel.Quote.ask at_ report clock with
  | .quote bytes => return (m, told ++ s!"quote: {hexOf bytes}\n")
  | .refused why => return (m, told ++ s!"no quote: {why}\n")
  | .lost => return ({ m with quoteLost := true }, told ++ "no quote: the host took the request and did not finish it\n")

/-- Attested sealing key request (`'k'`): 32-byte challenge in, `key-statement` (`UNIMLKEY1`),
GPU attestation evidence (in confidential mode), and TDX report/quote out. -/
def askKey (m : Machine) (body : ByteArray) : IO (Machine × String) := do
  if body.size != Uniml.Proof.challengeSize then fail "a key request needs a 32-byte challenge"
  let weights := match m.weights with | some (_, h) => h | none => Uniml.Proof.zeroHash
  let tokens := match m.tokens with | some (_, h) => h | none => Uniml.Proof.zeroHash
  let (mode, chainHash, measHash, gpuLines) := cardEvidence m
  let ks := Uniml.Proof.keyStatement m.sealKey.publicKey mode weights tokens m.firmwareHash chainHash measHash
  let report ← Efi.report (Uniml.Proof.keyReportData body ks)
  let (m, qLines) ← quoteReport m report
  return (m, s!"key-statement: {hexOf ks}\n{gpuLines}{qLines}")

/-- A question asked for proof (`'a'`): 32 bytes the asker chose, then a question as `answerText`
reads it. Answered with the text, the `UNIMLANS2` statement (including GPU attestation hashes in
confidential mode), GPU evidence lines, and in a trust domain the processor's report and quote. -/
def askProved (m : Machine) (body : ByteArray) : IO (Machine × String) := do
  if body.size < Uniml.Proof.challengeSize + 5 then fail "a question for proof with no challenge or no question"
  let challenge := body.extract 0 Uniml.Proof.challengeSize
  let (m, went, came, answer, pace) ← answerText m (body.extract Uniml.Proof.challengeSize body.size)
  let some (_, weights) := m.weights | fail "no weights"
  let some (_, tokens) := m.tokens | fail "no tokenizer"
  let (mode, chainHash, measHash, gpuLines) := cardEvidence m
  let statement := Uniml.Proof.statementV2 mode challenge weights tokens m.firmwareHash chainHash measHash went came answer
  let report ← Efi.report (Uniml.Proof.reportData body statement)
  let (m, qLines) ← quoteReport m report
  return (m, s!"{spelled answer}\n--\n{pace}\nstatement: {hexOf statement}\n{gpuLines}{qLines}")

/-- A sealed question asked for proof (`'e'`): HPKE-sealed to `m.sealKey`, answered with an
HPKE-sealed `UNIMLANS2` statement + pace (zero plaintext prompt/tokens/answer on the wire),
GPU attestation evidence, and TDX report/quote. -/
def askSealed (m : Machine) (body : ByteArray) : IO (Machine × String) := do
  let some (challenge, replyPub, questionBody) := Uniml.Proof.openQuestion? m.sealKey body
    | fail "sealed question did not open"
  let (m, went, came, answer, pace) ← answerText m questionBody
  let some (_, weights) := m.weights | fail "no weights"
  let some (_, tokens) := m.tokens | fail "no tokenizer"
  let (mode, chainHash, measHash, gpuLines) := cardEvidence m
  let statement := Uniml.Proof.statementV2 mode challenge weights tokens m.firmwareHash chainHash measHash went came answer
  let asked := challenge ++ questionBody
  let report ← Efi.report (Uniml.Proof.reportData asked statement)
  let ephem ← Platform.random 32
  let some enclosed := Uniml.Proof.sealAnswer? ephem replyPub challenge pace.toUTF8 statement
    | fail "could not seal the answer"
  let (m, qLines) ← quoteReport m report
  return (m, s!"sealed-answer: {hexOf enclosed}\n{gpuLines}{qLines}")

/-- System prompts for the sealed confidential OS modes (`'o'`, `flags` bits 2:1). -/
def osSystemPrompt : String :=
  "You are an Ubuntu Linux bash terminal running as user@uniml in /home/user (initially empty). " ++
  "Execute each command on your virtual filesystem (/home/user, /etc, /tmp), remembering created files, cwd, and env across turns. " ++
  "Print ONLY the raw stdout/stderr that bash prints. " ++
  "Never echo the command, never add explanations, prompts, or markdown fences."

def osAppPrompt : String :=
  "You are the GUI app synthesizer of unimlOS. " ++
  "Output ONLY a compact, complete, self-contained HTML5 document (<!doctype html><html>...</html>) with inline <style> and <script>. " ++
  "Write concise CSS and short bug-free JS with ZERO code comments so the entire file finishes cleanly under 1800 tokens. " ++
  "Use a sleek dark OS palette (#121514 background, #1a1e1c cards, #e9ebe7 text, #43c59e accent) and a normal-flow flex column layout (height:100vh;display:flex;flex-direction:column;overflow:hidden) with a non-overlapping HUD header, centered stage, and footer controls — NEVER place position:fixed or overlapping text on top of <canvas> or <svg>. " ++
  "Never overwrite HUD score/level/best container innerHTML; update dedicated spans via textContent. " ++
  "For games: start with non-zero velocity or wait in a visible 'Ready' state before checking collisions (NEVER run self-collision checks when velocity is (0,0)), block 180-degree reversals, spawn targets on free cells, update tick speed dynamically as levels increase, and support both keyboard (Arrow/WASD) and clickable controls. " ++
  "NEVER call alert(), confirm(), or prompt(); use DOM overlays or status bars instead. " ++
  "Unlock WebAudio via audioCtx.resume() on user click. Persist scores or state via localStorage or await window.unimlOS.kvGet/kvSet. " ++
  "Work offline with zero external URLs, CDNs, images, or fetch() calls, and emit zero markdown fences or commentary. " ++
  "Apps needing AI, new windows, or workspace files may call await window.unimlOS.ask(prompt, { maxNew: 256 }), window.unimlOS.openApp(prompt, title), or await window.unimlOS.fs.{list,read,write}."

def osKernelPrompt : String :=
  "You are the unimlOS Neural Assistant. " ++
  "Maintain virtual notes, files, tasks, and variables across turns. " ++
  "Answer concisely and accurately in plain text or clean inline HTML widget fragments (without markdown fences or external URLs) when visual or interactive output helps."

/-- A sealed multi-turn OS command (`'o'`): HPKE-sealed like `'e'` with payload
`u32 maxNew || u8 flags (bit 0 = reset, bits 2:1 = osMode 0..3) || utf8 cmd`, advancing the KV cache across turns. -/
def askOs (m : Machine) (body : ByteArray) : IO (Machine × String) := do
  let some (challenge, replyPub, questionBody) := Uniml.Proof.openQuestion? m.sealKey body
    | fail "sealed question did not open"
  if questionBody.size < 6 then fail "os command with nothing in it"
  let maxNew := (get32 questionBody 0).toNat
  if maxNew == 0 then fail "os command with zero maxNew"
  let flags := questionBody.get! 4
  let startNew := (flags &&& 1) != 0 || !m.osStarted
  let osMode := (flags >>> 1) &&& 3
  let rawCmd := questionBody.extract 5 questionBody.size
  let (sysBytes, cmdBytes) : ByteArray × ByteArray :=
    if osMode == 3 then
      match (List.range rawCmd.size).find? (fun i => rawCmd.get! i == 0) with
      | some sep => (rawCmd.extract 0 sep, rawCmd.extract (sep + 1) rawCmd.size)
      | none => (osKernelPrompt.toUTF8, rawCmd)
    else if osMode == 1 then
      (osAppPrompt.toUTF8, rawCmd)
    else if osMode == 2 then
      (osKernelPrompt.toUTF8, rawCmd)
    else
      (osSystemPrompt.toUTF8, rawCmd)
  if cmdBytes.isEmpty then fail "os command with empty user input"
  let (m, model) ← modelReady m
  let some (tokens, tokensHash) := m.tokens | fail "no tokenizer has been sent"
  if hexOf tokensHash != model.config.tokensHash then fail "the tokenizer that was sent is not the one this model knows"
  let plain (text : String) (out : Array UInt32) : IO (Array UInt32) :=
    IO.ofExcept (tokens.plainIds text.toUTF8 out)
  let mut prompt : Array UInt32 := #[]
  if startNew then
    prompt := #[Qwen.startOfTurn]
    prompt ← IO.ofExcept (tokens.plainIds ("system\n".toUTF8 ++ sysBytes) prompt)
    prompt ← plain "\n" (prompt.push Qwen.endOfTurn)
  else
    if let some tok := m.osNeedsToken then
      prompt := prompt.push tok
    prompt ← plain "\n" (prompt.push Qwen.endOfTurn)
  prompt := prompt.push Qwen.startOfTurn
  prompt ← IO.ofExcept (tokens.plainIds ("user\n".toUTF8 ++ cmdBytes) prompt)
  prompt ← plain "\n" (prompt.push Qwen.endOfTurn)
  prompt ← plain "assistant\n" (prompt.push Qwen.startOfTurn)
  prompt ← plain "\n\n" (prompt.push 151667)
  prompt ← plain "\n\n" (prompt.push 151668)
  let (m, out, first, rest, needsToken) ← generate m prompt maxNew false (reset := startNew)
  let m := { m with osStarted := true, osNeedsToken := needsToken, osMode }
  let some (_, weights) := m.weights | fail "no weights"
  let (mode, chainHash, measHash, gpuLines) := cardEvidence m
  let answer := tokens.text out
  let posPrefix := match m.model with
    | some model => s!"pos={model.position}/{model.most}; "
    | none => ""
  let fullPace := posPrefix ++ pace prompt.size out.size first rest
  let statement := Uniml.Proof.statementV2 mode challenge weights tokensHash m.firmwareHash chainHash measHash prompt out answer
  let asked := challenge ++ questionBody
  let report ← Efi.report (Uniml.Proof.reportData asked statement)
  let ephem ← Platform.random 32
  let some enclosed := Uniml.Proof.sealAnswer? ephem replyPub challenge fullPace.toUTF8 statement
    | fail "could not seal the answer"
  let (m, qLines) ← quoteReport m report
  return (m, s!"sealed-answer: {hexOf enclosed}\n{gpuLines}{qLines}")

/-- Takes what has arrived on a connection as far as it goes. -/
partial def feed (m : Machine) (u : Upload) (bytes : ByteArray) (said : String) : IO (Machine × Option Upload × String) := do
  if u.head.isEmpty && bytes.isEmpty then return (m, some u, said)
  let firstByte := if u.head.isEmpty then bytes[0]! else u.head[0]!
  let headSize := if firstByte == 'W'.toUInt8 then 9 else 5
  if u.head.size < headSize then
    if bytes.isEmpty then return (m, some u, said)
    let take := min (headSize - u.head.size) bytes.size
    let head := u.head ++ bytes.extract 0 take
    let rest := bytes.extract take bytes.size
    if head.size < headSize then return (m, some { u with head }, said)
    let kind := head[0]!
    let want : Nat :=
      if kind == 'W'.toUInt8 then
        ((head[1]!.toUInt64 <<< 56) ||| (head[2]!.toUInt64 <<< 48) ||| (head[3]!.toUInt64 <<< 40) |||
         (head[4]!.toUInt64 <<< 32) ||| (head[5]!.toUInt64 <<< 24) ||| (head[6]!.toUInt64 <<< 16) |||
         (head[7]!.toUInt64 <<< 8) ||| head[8]!.toUInt64).toNat
      else
        head[1]!.toNat <<< 24 ||| head[2]!.toNat <<< 16 ||| head[3]!.toNat <<< 8 ||| head[4]!.toNat
    let u : Upload := { head, kind, want }
    -- What may be sent, and how much of it.
    if kind == 's'.toUInt8 && want == 0 then
      let (m, told) ← begin m
      return ← feed m {} rest (said ++ told)
    if kind == 'c'.toUInt8 && want == 0 then
      let (m, told) ← tryChannel m
      return ← feed m {} rest (said ++ told)
    if kind == 'q'.toUInt8 && want == 0 then
      try
        let (m, told) ← askProfile m
        return ← feed m {} rest (said ++ told)
      catch e => return (m, none, said ++ s!"FAILED: {words e}\n")
    if (kind == 'f'.toUInt8 || kind == 'b'.toUInt8) && want > 0 && want ≤ 1 <<< 20 then return ← feed m u rest said
    if kind == 't'.toUInt8 && want > 0 && want ≤ 16 <<< 20 then return ← feed m u rest said
    if kind == 'k'.toUInt8 && want == Uniml.Proof.challengeSize then return ← feed m u rest said
    if (kind == 'i'.toUInt8 || kind == 'p'.toUInt8 || kind == 'a'.toUInt8 || kind == 'e'.toUInt8 || kind == 'o'.toUInt8) && want > 0 && want ≤ 1 <<< 16 then
      return ← feed m u rest said
    if (kind == 'w'.toUInt8 || kind == 'W'.toUInt8) && want ≥ 4096 && want % 4096 == 0 then
      try
        let m ← weightsBegin m want
        return ← feed m u rest said
      catch e => return (m, none, said ++ s!"refused: {words e}\n")
    if kind == 'g'.toUInt8 && want ≥ 64 && want ≤ 128 <<< 20 && m.arrived == 0 then
      let arrived ← Hw.allocSecond (want + page).toUSize
      if arrived == 0 then return (m, none, said ++ "no shared memory for the firmware\n")
      return ← feed { m with arrived } u rest said
    return (m, none, said ++ "not something this takes\n")
  else
    let take := min (u.want - u.got) bytes.size
    let rest := bytes.extract take bytes.size
    let mut u := u
    let mut m := m
    if u.kind == 'w'.toUInt8 || u.kind == 'W'.toUInt8 then
      let some l := m.loading | return (m, none, said ++ "no weights are expected\n")
      try
        let (m', l) ← weightsTake { m with loading := none } l bytes 0 take
        m := { m' with loading := some l }
        if u.got + take == u.want then
          let (m', told) ← weightsEnd m l
          return ← feed m' {} rest (said ++ told)
        return (m, some { u with got := u.got + take }, said)
      catch e => return ({ m with loading := none }, none, said ++ s!"FAILED: {words e}\n")
    if u.kind == 'g'.toUInt8 then Hw.storeFrom (m.arrived + u.got.toUInt64) bytes 0 take.toUSize
    else u := { u with held := u.held ++ bytes.extract 0 take }
    u := { u with got := u.got + take }
    if u.got < u.want then return (m, some u, said)
    -- A whole file.
    try
      if u.kind == 'f'.toUInt8 then
        let fmc ← IO.ofExcept (Fmc.parse u.held)
        feed { m with fmc := some fmc } {} rest (said ++ s!"first-stage image: {fmc.image.size} bytes, checksums right\n")
      else if u.kind == 'b'.toUInt8 then
        let loader ← IO.ofExcept (Loader.parse u.held)
        feed { m with loader := some loader } {} rest (said ++ s!"boot loader: {loader.image.size} bytes\n")
      else if u.kind == 't'.toUInt8 then
        let tokens ← IO.ofExcept (Uniml.Text.Tokens.read u.held)
        let hash := Uniml.Sha256.hash u.held
        feed { m with tokens := some (tokens, hash) } {} rest
          (said ++ s!"tokenizer: {tokens.count} ids, {tokens.joins} joins, SHA-256 {hexOf hash}\n")
      else if u.kind == 'i'.toUInt8 then
        let (after, told) ← askIds m u.held
        feed after {} rest (said ++ told)
      else if u.kind == 'p'.toUInt8 then
        let (after, told) ← askText m u.held
        feed after {} rest (said ++ told)
      else if u.kind == 'k'.toUInt8 then
        let (after, told) ← askKey m u.held
        feed after {} rest (said ++ told)
      else if u.kind == 'a'.toUInt8 then
        let (after, told) ← askProved m u.held
        feed after {} rest (said ++ told)
      else if u.kind == 'e'.toUInt8 then
        let (after, told) ← askSealed m u.held
        feed after {} rest (said ++ told)
      else if u.kind == 'o'.toUInt8 then
        let (after, told) ← askOs m u.held
        feed after {} rest (said ++ told)
      else
        let settled ← settle m u.want
        let bytes := match settled.image with | some (_, n, _, _) => n | none => 0
        feed settled {} rest (said ++ s!"firmware: {u.want} bytes, of which the image is {bytes}, SHA-256 {hexOf settled.firmwareHash}\n")
    catch e => return (m, none, said ++ s!"refused: {words e}\n")

def service : Service Machine Upload where
  fresh := {}
  receive m u bytes := do
    let (m, u, said) ← feed m u bytes ""
    if said != "" then say s!"gpu-boot: answered {said.length} letters"
    return (m, u, said.toUTF8)

def main : IO UInt32 := do
  let count ← Hw.devices
  let mut found : Option USize := none
  for i in [0:count.toNat] do
    let id ← Hw.config i.toUSize 0 4
    let kind ← Hw.config i.toUSize 8 4
    -- NVIDIA's, and a display or 3D controller.
    if id &&& 0xffff == 0x10de && kind >>> 24 == 0x03 then found := some i.toUSize
  let some index := found | do say "gpu-boot: no NVIDIA card (vendor 10de, class 03)"; return 1
  if !(← Hw.claimSecond index (256 * 1024 * 1024)) then say "gpu-boot: the card could not be claimed"; return 1
  let windows ← Hw.windowsSecond
  let some registers := windows[0]? | do say "gpu-boot: no windows"; return 1
  if registers.size < 0x1000000 then say "gpu-boot: the first window is too small to be the card's registers"; return 1
  let card : Card := { registers := registers.base }
  let chip ← card.read 0
  say s!"gpu-boot: card claimed, chip {hex ((chip >>> 20) &&& 0x1ff).toNat 3}"
  if (chip >>> 20) &&& 0x1ff != 0x180 then say "gpu-boot: not the chip this knows how to start"; return 1
  let at_ ← Hw.whereSecond
  let seat : Seat := {
    registers := at_[0]!, memory := at_[1]!, instance_ := at_[2]!,
    place := (at_[7]! <<< 8 ||| at_[8]! <<< 3 ||| at_[9]!).toUInt32,
    identity := ← Hw.config index 0 4, board := ← Hw.config index 0x2c 4,
    revision := (← Hw.config index 8 4) &&& 0xff }
  let secret ← Platform.random 32
  if secret.size != 32 then say "gpu-boot: no randomness for the sealing key"; return 1
  let sealKey := Uniml.Proof.SealKey.of secret
  say s!"gpu-boot: registers at {hex seat.registers.toNat 12}, memory at {hex seat.memory.toNat 12}, place {hex seat.place.toNat 4}, sealing key {hexOf sealKey.publicKey}"
  Net.serve 5005 service { card, seat, sealKey }
