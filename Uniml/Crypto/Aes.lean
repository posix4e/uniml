/-! AES with a 256-bit key (FIPS 197), one block enciphered at a time. Only enciphering: the mode it
is used in (`Gcm.lean`) never deciphers a block.

Written so that no secret decides a branch or an address. There is no table of the S-box: a look-up
in one is a memory address made from a secret byte, which the processor's cache gives away. The
S-box is worked out instead, as the standard defines it: the inverse in the field of 256 elements
(the 254th power, by a fixed chain of multiplications), then the fixed mix of bits. Eight bytes are
done at once, side by side in a 64-bit word.

That makes it slow, some tens of microseconds a block. It is meant for messages to the card's
firmware, which are small. Anything large wants the processor's own AES instructions, which is a
decision for when something large has to be enciphered. -/

namespace Uniml.Crypto.Aes

/-- Sixteen bytes as two words, the first byte lowest in the first word. -/
structure Block where
  lo : UInt64
  hi : UInt64
  deriving Inhabited

@[inline] def Block.xor (a b : Block) : Block := ⟨a.lo ^^^ b.lo, a.hi ^^^ b.hi⟩

def Block.ofBytes (b : ByteArray) (at_ : Nat := 0) : Block :=
  let word (from_ : Nat) : UInt64 :=
    (List.range 8).foldl (fun w i => w ||| (b.get! (from_ + i)).toUInt64 <<< (8 * i).toUInt64) 0
  ⟨word at_, word (at_ + 8)⟩

def Block.push (out : ByteArray) (b : Block) : ByteArray :=
  let word (out : ByteArray) (w : UInt64) : ByteArray :=
    (List.range 8).foldl (fun out i => out.push (w >>> (8 * i).toUInt64).toUInt8) out
  word (word out b.lo) b.hi

def Block.bytes (b : Block) : ByteArray := Block.push (ByteArray.emptyWithCapacity 16) b

/-- Each of the eight bytes doubled in the field. -/
@[inline] def double (x : UInt64) : UInt64 :=
  let ones : UInt64 := 0x0101010101010101
  ((x &&& 0x7f7f7f7f7f7f7f7f) <<< 1) ^^^ (((x >>> 7) &&& ones) * 0x1b)

/-- Each byte of `a` times the byte of `b` beside it, in the field. -/
def times (a b : UInt64) : UInt64 := Id.run do
  let mut a := a
  let mut out : UInt64 := 0
  for i in [0:8] do
    let ones : UInt64 := 0x0101010101010101
    out := out ^^^ (a &&& (((b >>> i.toUInt64) &&& ones) * 0xff))
    a := double a
  return out

/-- Each byte turned left by `n` bits. -/
@[inline] def turn (x : UInt64) (n : UInt64) : UInt64 :=
  let keep : UInt64 := ((0xff : UInt64) <<< n &&& 0xff) * 0x0101010101010101
  ((x <<< n) &&& keep) ||| ((x >>> (8 - n)) &&& ~~~keep)

/-- The S-box on each of eight bytes. -/
def sub (x : UInt64) : UInt64 :=
  let x2 := times x x
  let x3 := times x2 x
  let x6 := times x3 x3
  let x7 := times x6 x
  let x12 := times x6 x6
  let x15 := times x12 x3
  let x30 := times x15 x15
  let x60 := times x30 x30
  let x120 := times x60 x60
  let x127 := times x120 x7
  let inverse := times x127 x127
  inverse ^^^ turn inverse 1 ^^^ turn inverse 2 ^^^ turn inverse 3 ^^^ turn inverse 4 ^^^ 0x6363636363636363

/-- Byte `i` of a block. -/
@[inline] def byte (b : Block) (i : Nat) : UInt64 :=
  let low : UInt64 := 0xff
  if i < 8 then (b.lo >>> (8 * i).toUInt64) &&& low else (b.hi >>> (8 * (i - 8)).toUInt64) &&& low

/-- The rows shifted: the byte in row `r` of column `c` comes from column `c + r`. Which byte goes
where is fixed; no secret is looked at. -/
def shiftRows (b : Block) : Block :=
  let word (from_ : Nat) : UInt64 :=
    (List.range 8).foldl (fun w k =>
      let i := from_ + k
      let r := i % 4
      let c := i / 4
      w ||| byte b (4 * ((c + r) % 4) + r) <<< (8 * k).toUInt64) 0
  ⟨word 0, word 8⟩

/-- The columns mixed, two columns to a word. -/
@[inline] def mix (x : UInt64) : UInt64 :=
  let low3 : UInt64 := 0x00ffffff00ffffff
  let low2 : UInt64 := 0x0000ffff0000ffff
  let low1 : UInt64 := 0x000000ff000000ff
  let r1 := ((x >>> 8) &&& low3) ||| ((x <<< 24) &&& ~~~low3)
  let r2 := ((x >>> 16) &&& low2) ||| ((x <<< 16) &&& ~~~low2)
  let r3 := ((x >>> 24) &&& low1) ||| ((x <<< 8) &&& ~~~low1)
  double x ^^^ double r1 ^^^ r1 ^^^ r2 ^^^ r3

/-- The fifteen round keys of a 32-byte key. -/
def schedule (key : ByteArray) : Array Block := Id.run do
  let mut w : Array UInt32 := Array.mkEmpty 60
  for i in [0:8] do
    w := w.push ((List.range 4).foldl (fun v k => v ||| (key.get! (4 * i + k)).toUInt32 <<< (8 * k).toUInt32) 0)
  let mut round : UInt32 := 1
  for i in [8:60] do
    let mut t := w[i - 1]!
    if i % 8 == 0 then
      t := (sub ((t >>> 8) ||| (t <<< 24)).toUInt64).toUInt32 ^^^ round
      round := round <<< 1
    else if i % 8 == 4 then
      t := (sub t.toUInt64).toUInt32
    w := w.push (w[i - 8]! ^^^ t)
  let mut keys : Array Block := Array.mkEmpty 15
  for r in [0:15] do
    keys := keys.push ⟨w[4 * r]!.toUInt64 ||| w[4 * r + 1]!.toUInt64 <<< 32,
      w[4 * r + 2]!.toUInt64 ||| w[4 * r + 3]!.toUInt64 <<< 32⟩
  return keys

/-- One block enciphered under round keys from `schedule`. -/
def encipher (keys : Array Block) (b : Block) : Block := Id.run do
  let mut s := b.xor keys[0]!
  for r in [1:14] do
    let t := shiftRows ⟨sub s.lo, sub s.hi⟩
    s := Block.xor ⟨mix t.lo, mix t.hi⟩ keys[r]!
  return (shiftRows ⟨sub s.lo, sub s.hi⟩).xor keys[14]!

end Uniml.Crypto.Aes
