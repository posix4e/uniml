/*
The second device (Uniml/HwSecond.lean, boot/hw.c) as an ordinary process finds it: there is none. Here
so that a program which names these functions links when built by `lake build`; nothing that runs as a
process may call them.
*/
#include <lean/lean.h>
#include <stdio.h>
#include <stdlib.h>

uint8_t silo_hw_claim_second(size_t index, size_t arena_bytes) { (void)index; (void)arena_bytes; return 0; }
lean_obj_res silo_hw_windows_second(void) { return lean_alloc_array(0, 0); }
lean_obj_res silo_hw_where_second(void) { return lean_alloc_array(0, 0); }
uint64_t silo_hw_alloc_second(size_t size) {
    (void)size;
    fputs("uniml: an ordinary process has no hardware\n", stderr);
    exit(1);
}
