/-
A program for the card's compute engine, as it is kept in the image.

These are not written in Lean and not compiled by anything in this repository. They are compiled on
a build machine by Mesa's compiler for NVIDIA cards, and what it encodes is kept here as numbers, so
the image's measurement covers them. `Uniml/Gpu/Programs.lean` is the list.
-/

namespace Uniml.Gpu

structure Program where
  /-- The encoded instructions, four words each. -/
  words : Array UInt32
  /-- How many registers a thread of it uses. -/
  registers : Nat
  /-- Threads to a group. -/
  group : Nat
  /-- How many of the card's branch registers it uses, for where threads that took different ways
  meet again. A job that says too few goes wrong without a fault. -/
  barriers : Nat := 0
  deriving Inhabited

end Uniml.Gpu
