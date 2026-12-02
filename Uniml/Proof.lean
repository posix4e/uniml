import Uniml.Sha256
import Uniml.Gpu.Bytes

/-! # An answer tied to the machine that gave it

A question asked plainly is answered with text and nothing that says who made it. A question asked
for proof carries 32 bytes the asker chose (a challenge) in front, and is answered with the text, a
statement of what was done, and in a trust domain a report (the processor's, 1,024 bytes) whose 64
bytes of data are

    SHA-256(what was asked, challenge first) ++ SHA-256(the statement)

The statement, numbers least significant byte first:

    9    the words "UNIMLANS1"
    32   SHA-256 of the weights that were written into the card's memory
    32   SHA-256 of the tokenizer's file
    4    how many tokens went in, then each, four bytes
    4    how many came out, then each, four bytes
    4    how many bytes of text they spell, then the bytes

Whoever has that report turned into a quote and checks the quote learns that a trust domain with the
quoted measurements made this statement in answer to this question, after the challenge was chosen.
The measurements say which firmware and which image; the image holds the programs the card runs and
the two hashes it will accept, so they are covered too. `scripts/check-answer` does the checking.

What it does not say: that the card computed what its programs describe. With the card in its
ordinary mode the host can read and change the card's memory, and the card vouches for nothing. The
statement is the guest's word for what it sent the card and what the card gave back
(`THREAT_MODEL.md`).

Outside a trust domain there is no report, and the answer says so in words: it never carries bytes
that look like a report and are not one. -/

namespace Uniml.Proof

open Uniml.Gpu (push32)

def tag : ByteArray := "UNIMLANS1".toUTF8

def challengeSize : Nat := 32

/-- The statement for an answer. -/
def statement (weights tokens : ByteArray) (went came : Array UInt32) (text : ByteArray) : ByteArray :=
  let ids (b : ByteArray) (a : Array UInt32) : ByteArray := a.foldl push32 (push32 b a.size.toUInt32)
  (ids (ids (tag ++ weights ++ tokens) went) came |> (push32 · text.size.toUInt32)) ++ text

/-- The 64 bytes a report of an answer carries. -/
def reportData (asked statement : ByteArray) : ByteArray :=
  Sha256.hash asked ++ Sha256.hash statement

end Uniml.Proof
