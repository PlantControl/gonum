// Copyright ©2026 The Gonum Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

//go:build !noasm && !gccgo && !safe

#include "textflag.h"

// func cpuHasSSE3() bool
TEXT ·cpuHasSSE3(SB), NOSPLIT, $0-1
	MOVL $1, AX
	XORL CX, CX
	CPUID
	ANDL $1, CX // CPUID.1:ECX.SSE3[bit 0]
	MOVB CX, ret+0(FP)
	RET
