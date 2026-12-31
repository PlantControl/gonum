// Copyright ©2026 The Gonum Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

//go:build !noasm && !gccgo && !safe

#include "textflag.h"

// func rotAVX(n uintptr, x, y *float32, c, s float32)
TEXT ·rotAVX(SB), NOSPLIT, $0-32
	MOVQ n+0(FP), CX
	MOVQ x+8(FP), SI
	MOVQ y+16(FP), DI
	VBROADCASTSS c+24(FP), Y14
	VBROADCASTSS s+28(FP), Y15
	XORQ AX, AX
	MOVQ CX, DX
	ANDQ $~15, DX
	JZ   tail

loop:
	VMOVUPS (SI)(AX*4), Y0
	VMOVUPS (DI)(AX*4), Y1
	VMULPS Y0, Y14, Y2
	VMULPS Y1, Y15, Y3
	VMULPS Y1, Y14, Y1
	VMULPS Y0, Y15, Y0
	VADDPS Y3, Y2, Y2
	VSUBPS Y0, Y1, Y1
	VMOVUPS Y2, (SI)(AX*4)
	VMOVUPS Y1, (DI)(AX*4)
	VMOVUPS 32(SI)(AX*4), Y4
	VMOVUPS 32(DI)(AX*4), Y5
	VMULPS Y4, Y14, Y6
	VMULPS Y5, Y15, Y7
	VMULPS Y5, Y14, Y5
	VMULPS Y4, Y15, Y4
	VADDPS Y7, Y6, Y6
	VSUBPS Y4, Y5, Y5
	VMOVUPS Y6, 32(SI)(AX*4)
	VMOVUPS Y5, 32(DI)(AX*4)
	ADDQ $16, AX
	CMPQ AX, DX
	JLT  loop

tail:
	LEAQ 8(AX), DX
	CMPQ DX, CX
	JGT  scalar
	VMOVUPS (SI)(AX*4), Y0
	VMOVUPS (DI)(AX*4), Y1
	VMULPS Y0, Y14, Y2
	VMULPS Y1, Y15, Y3
	VMULPS Y1, Y14, Y1
	VMULPS Y0, Y15, Y0
	VADDPS Y3, Y2, Y2
	VSUBPS Y0, Y1, Y1
	VMOVUPS Y2, (SI)(AX*4)
	VMOVUPS Y1, (DI)(AX*4)
	MOVQ DX, AX

scalar:
	CMPQ AX, CX
	JGE  done

scalarLoop:
	VMOVSS (SI)(AX*4), X0
	VMOVSS (DI)(AX*4), X1
	VMULSS X0, X14, X2
	VMULSS X1, X15, X3
	VMULSS X1, X14, X1
	VMULSS X0, X15, X0
	VADDSS X3, X2, X2
	VSUBSS X0, X1, X1
	VMOVSS X2, (SI)(AX*4)
	VMOVSS X1, (DI)(AX*4)
	INCQ AX
	CMPQ AX, CX
	JLT  scalarLoop

done:
	VZEROUPPER
	RET

// func swapAVX(n uintptr, x, y *float32)
TEXT ·swapAVX(SB), NOSPLIT, $0-24
	MOVQ n+0(FP), CX
	MOVQ x+8(FP), SI
	MOVQ y+16(FP), DI
	XORQ AX, AX
	MOVQ CX, DX
	ANDQ $~15, DX
	JZ   tail

loop:
	VMOVUPS (SI)(AX*4), Y0
	VMOVUPS (DI)(AX*4), Y1
	VMOVUPS Y1, (SI)(AX*4)
	VMOVUPS Y0, (DI)(AX*4)
	VMOVUPS 32(SI)(AX*4), Y2
	VMOVUPS 32(DI)(AX*4), Y3
	VMOVUPS Y3, 32(SI)(AX*4)
	VMOVUPS Y2, 32(DI)(AX*4)
	ADDQ $16, AX
	CMPQ AX, DX
	JLT  loop

tail:
	LEAQ 8(AX), DX
	CMPQ DX, CX
	JGT  scalar
	VMOVUPS (SI)(AX*4), Y0
	VMOVUPS (DI)(AX*4), Y1
	VMOVUPS Y1, (SI)(AX*4)
	VMOVUPS Y0, (DI)(AX*4)
	MOVQ DX, AX

scalar:
	CMPQ AX, CX
	JGE  done

scalarLoop:
	VMOVSS (SI)(AX*4), X0
	VMOVSS (DI)(AX*4), X1
	VMOVSS X1, (SI)(AX*4)
	VMOVSS X0, (DI)(AX*4)
	INCQ AX
	CMPQ AX, CX
	JLT  scalarLoop

done:
	VZEROUPPER
	RET
