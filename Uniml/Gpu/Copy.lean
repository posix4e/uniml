/-
The card's copy engine, on a channel of its own in the address space of the channel that runs work.

It is here to bring results out. In the card's ordinary mode it copies from card memory into memory
shared with the host. In confidential mode the card enciphers on the way, under a key made from the
key exchange, and what lands in shared memory is hidden bytes and a tag: nothing is asked of the
firmware, and what is read is what the card's engines see, not what lies beneath its cache (see
`Uniml.Gpu.Rm`). This is how NVIDIA's own second kernel module moves data out in that mode
(`trial/cc/README.md`, 6.4 to 6.7).

The requests that make the channel are the open Linux driver's, from a trace of it on this card.
-/
import Uniml.Gpu.Channel
import Uniml.Crypto.Quick

namespace Uniml.Gpu

open Kernel

namespace Copy

/-- The firmware's number for the engine used: the card's third copy engine. The open Linux driver
uses the same one, and it is the first of those that can encipher. -/
def engine : UInt32 := 0xb

/-- The number the firmware is asked by when it makes that engine's keys: NVIDIA's driver counts the
enciphering engines from the number of the card's first copy engine. -/
def keyed : UInt32 := 0x9

/-- The class of the engine's commands, and the slot of a channel they go to. -/
def kind : UInt32 := 0xc8b5
def slot : UInt32 := 4

end Copy

structure Copier where
  channel : Channel
  engine : Engine
  /-- Its list of commands, and where its channel sees it. -/
  list : Lent
  listAt : UInt64
  /-- Shared memory for what it brings out, where its channel sees it, and how much it holds. After
  it: sixteen bytes for a tag, a place for the nonce the card says it used, and a mark. -/
  out : UInt64
  outAt : UInt64
  room : Nat
  mark : UInt32 := 0
  /-- Confidential mode: the key and mask for opening what the card enciphers, the block the card's
  nonces count from, and how many the card has made. -/
  key : ByteArray := ByteArray.empty
  mask : ByteArray := ByteArray.empty
  block : ByteArray := ByteArray.empty
  made : UInt32 := 0

namespace Copier

/-- A copy channel beside `work`, in its address space, which sees it in the 4 MiB from `at_`. -/
def fresh (work : Channel) (e : Engine) (id : UInt32) (at_ : UInt64) (room : Nat := 0x100000) : Job Copier := do
  let s := work.session
  let table ← control e.client e.subdevice 0x20801112 (zeros 3212)
  let mut found : Option UInt32 := none
  for i in [0:min (get32 table 4).toNat 32] do
    if get32 table (12 + 100 * i + 8) == Copy.engine then found := some (get32 table (12 + 100 * i + 12))
  let some runList := found | refuse "the firmware's table has no third copy engine"
  -- Confidential mode: set the physical-to-logical copy engine mapping so the firmware prepares
  -- the engines' key slots, then have it derive the engine's keys and return what it lays over nonces.
  let mut key := ByteArray.empty
  let mut mask := ByteArray.empty
  let mut counters : Option (ByteArray × ByteArray) := none
  let block := set32 (zeros 12) 4 1
  if let some k := (← get).carrier then
    let mut map := zeros 156
    for i in [0:8] do map := set32 map (4 * i) (i + 2).toUInt32
    map := set32 map (4 * 8) 0
    map := set32 map (4 * 9) 1
    for i in [10:32] do map := set32 map (4 * i) 0xf
    for i in [0:4] do map := set32 map (128 + 4 * i) 0xf
    map := set32 map 144 0x3ff
    map := set8 map 148 1
    discard <| control k.client k.subdevice 0x20802a0d map
    let masks ← control k.client k.subdevice 0x20800ae2 (set32 (zeros 76) 0 Copy.keyed)
    key := k.named "Lce00_d2h_user"
    mask := masks.extract 16 28
    counters := some (block, block)
  let entries : UInt32 := 1024
  let ring ← lend (entries.toNat * 8)
  s.space.map at_ ring.at_ (entries.toNat * 8) (system := ring.system)
  let list ← lend 0x1000
  let listAt := at_ + 0x10000
  s.space.map listAt list.at_ 0x1000 (system := list.system)
  let out ← share (room + 4096)
  Hw.store out (zeros (room + 4096))
  let outAt := at_ + 0x200000
  s.space.map outAt out (room + 4096) (system := true)
  discard <| s.space.flush
  let methods ← share e.methods
  let own ← grab 4096
  let user ← grab 4096
  -- A channel that enciphers has a page of shared memory the firmware writes its notes to.
  let notes ← if counters.isSome then share 4096 else pure 0
  if notes != 0 then Hw.store notes (zeros 4096)
  let handle ← s.channel e id true at_ entries own user methods (engine := Copy.engine)
    (counters := counters) (notes := notes)
  discard <| control s.client handle 0xa06f0104 (set32 (zeros 4) 0 Copy.engine)
  discard <| control s.client handle 0xa06f0103 (set8 (zeros 2) 0 1)
  discard <| make s.client handle (0x00040000 ||| Copy.kind) Copy.kind (set32 (set32 (zeros 8) 0 1) 4 Copy.engine)
  let channel : Channel := { session := s, handle, id, user, ring, entries, bell := runList <<< 16 ||| id }
  return { channel, engine := e, list, listAt, out, outAt, room, key, mask, block }

/-- The nonce of the card's `count`th enciphering, before anything is laid over it. -/
def nonce (c : Copier) (count : UInt32) : ByteArray := set32 c.block 0 count

/-- Brings out `bytes` bytes that the channel sees at `from_`. `after`: a place in the address space
and a number; the card waits until the place holds the number before it copies, which is how this is
put behind work on another channel that ends by writing its mark. In confidential mode the bytes
come enciphered and are opened here; a tag that does not hold is waited on, since the card may be
part way through writing, and refused when `ms` milliseconds are up. -/
def bring (c : Copier) (from_ : UInt64) (bytes : Nat) (after : Option (UInt64 × UInt32) := none)
    (ms : Nat := 2000) : Job (Copier × ByteArray) := do
  if bytes == 0 || bytes > c.room || bytes % 32 != 0 || from_ % 32 != 0 then
    refuse s!"the copy engine is asked for {bytes} bytes at {hex from_.toNat}"
  let hidden := (← get).carrier.isSome
  let tagAt := c.outAt + c.room.toUInt64
  let nonceAt := tagAt + 32
  let markAt := tagAt + 64
  let mark := c.mark + 1
  let two (a : UInt64) : Array UInt32 := #[(a >>> 32).toUInt32, a.toUInt32]
  let host (place : UInt64) (value how : UInt32) : Array UInt32 :=
    #[commands 0 0x005c 5, place.toUInt32 &&& 0xfffffffc, (place >>> 32).toUInt32, value, 0, how]
  let mut words : Array UInt32 := #[commands Copy.slot 0x0000 1, Copy.kind]
  -- Wait for the number, letting other channels run meanwhile.
  if let some (place, value) := after then words := words ++ host place value 0x00001000
  -- Encipher, with where the tag and the nonce used are to be written.
  if hidden then
    words := words ++ #[commands Copy.slot 0x0500 1, 0, commands Copy.slot 0x0530 4] ++ two tagAt ++ two nonceAt
  -- From, to, how many bytes, and go: one line, both sides plain bytes in a row, by address in the
  -- channel's space, written out when done.
  words := words ++ #[commands Copy.slot 0x0400 4] ++ two from_ ++ two c.outAt
    ++ #[commands Copy.slot 0x0418 1, bytes.toUInt32, commands Copy.slot 0x0300 1, if hidden then 0x04100186 else 0x04000186]
  -- Ordinary mode: a mark when the engine is idle. In confidential mode the tag is the mark.
  if !hidden then words := words ++ host markAt mark 0x00100001
  let trailer := c.out + c.room.toUInt64
  Hw.store trailer (zeros 96)
  c.list.store 0 (words.foldl push32 ByteArray.empty)
  let channel ← c.channel.run c.engine c.listAt words.size
  let c := { c with channel, mark }
  if !hidden then
    if !(← waitFor ms do return (← Hw.load32 (trailer + 64)) == mark) then
      discard <| heard
      refuse s!"the copy engine did not finish in {ms} ms"
    return (c, ← Hw.load c.out bytes.toUSize)
  let count := c.made + 1
  let nonce := ByteArray.mk ((Array.range 12).map fun i => (c.nonce count).get! i ^^^ c.mask.get! i)
  let until_ := (← Efi.millis).toNat + ms
  let mut seen := false
  for _ in [0:ms * 1000] do
    let tag ← Hw.load trailer 16
    if tag != zeros 16 then
      seen := true
      let bytes_ ← Hw.load c.out bytes.toUSize
      if let some plain := Crypto.Quick.decrypt? c.key nonce ByteArray.empty bytes_ tag then
        return ({ c with made := count }, plain)
    if (← Efi.millis).toNat ≥ until_ then break
    Hw.pause
  discard <| heard
  if !seen then refuse s!"the copy engine wrote no tag in {ms} ms"
  refuse s!"what the copy engine enciphered does not open: tag {shown (← Hw.load trailer 16)}, the nonce it says it used {shown (← Hw.load (trailer + 32) 12)}, ours {shown (c.nonce count)}, laid over with {shown c.mask}"

end Copier

end Uniml.Gpu
