// Copyright ©2026 The Gonum Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

// REQUIRE_SSE3 starts the kernels that use SSE3 instructions. GOAMD64=v1
// guarantees only SSE2, so there it jumps to fallback, a Go function with the
// same signature, when the CPU lacks SSE3. SSE2 replacements for these
// instructions would slow the kernels down on every other CPU. The kernel must
// have a zero-size frame.
#ifdef GOAMD64_v1
#define REQUIRE_SSE3(fallback) \
	CMPB ·hasSSE3(SB), $0 \
	JNE  2(PC)            \
	JMP  fallback(SB)
#else
#define REQUIRE_SSE3(fallback)
#endif

// DUP_LOW(src, dst): dst = { src[0], src[0] }
#ifdef GOAMD64_v1
#define DUP_LOW(src, dst) \
	MOVSD    src, dst \
	UNPCKLPD dst, dst
#else
#define DUP_LOW(src, dst) MOVDDUP src, dst
#endif
