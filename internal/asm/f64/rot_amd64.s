// Copyright ©2026 The Gonum Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

//go:build !noasm && !gccgo && !safe

#include "textflag.h"

// func rotAVX(n uintptr, x, y *float64, c, s float64)
TEXT ·rotAVX(SB), NOSPLIT, $0-40
	MOVQ n+0(FP), CX
	MOVQ x+8(FP), SI
	MOVQ y+16(FP), DI
	VBROADCASTSD c+24(FP), Y14
	VBROADCASTSD s+32(FP), Y15
	XORQ AX, AX
	MOVQ CX, DX
	ANDQ $~7, DX
	JZ   tail

loop:
	VMOVUPD (SI)(AX*8), Y0
	VMOVUPD (DI)(AX*8), Y1
	VMULPD Y0, Y14, Y2
	VMULPD Y1, Y15, Y3
	VMULPD Y1, Y14, Y1
	VMULPD Y0, Y15, Y0
	VADDPD Y3, Y2, Y2
	VSUBPD Y0, Y1, Y1
	VMOVUPD Y2, (SI)(AX*8)
	VMOVUPD Y1, (DI)(AX*8)
	VMOVUPD 32(SI)(AX*8), Y4
	VMOVUPD 32(DI)(AX*8), Y5
	VMULPD Y4, Y14, Y6
	VMULPD Y5, Y15, Y7
	VMULPD Y5, Y14, Y5
	VMULPD Y4, Y15, Y4
	VADDPD Y7, Y6, Y6
	VSUBPD Y4, Y5, Y5
	VMOVUPD Y6, 32(SI)(AX*8)
	VMOVUPD Y5, 32(DI)(AX*8)
	ADDQ $8, AX
	CMPQ AX, DX
	JLT  loop

tail:
	LEAQ 4(AX), DX
	CMPQ DX, CX
	JGT  scalar
	VMOVUPD (SI)(AX*8), Y0
	VMOVUPD (DI)(AX*8), Y1
	VMULPD Y0, Y14, Y2
	VMULPD Y1, Y15, Y3
	VMULPD Y1, Y14, Y1
	VMULPD Y0, Y15, Y0
	VADDPD Y3, Y2, Y2
	VSUBPD Y0, Y1, Y1
	VMOVUPD Y2, (SI)(AX*8)
	VMOVUPD Y1, (DI)(AX*8)
	MOVQ DX, AX

scalar:
	CMPQ AX, CX
	JGE  done

scalarLoop:
	VMOVSD (SI)(AX*8), X0
	VMOVSD (DI)(AX*8), X1
	VMULSD X0, X14, X2
	VMULSD X1, X15, X3
	VMULSD X1, X14, X1
	VMULSD X0, X15, X0
	VADDSD X3, X2, X2
	VSUBSD X0, X1, X1
	VMOVSD X2, (SI)(AX*8)
	VMOVSD X1, (DI)(AX*8)
	INCQ AX
	CMPQ AX, CX
	JLT  scalarLoop

done:
	VZEROUPPER
	RET

// func swapAVX(n uintptr, x, y *float64)
TEXT ·swapAVX(SB), NOSPLIT, $0-24
	MOVQ n+0(FP), CX
	MOVQ x+8(FP), SI
	MOVQ y+16(FP), DI
	XORQ AX, AX
	MOVQ CX, DX
	ANDQ $~7, DX
	JZ   tail

loop:
	VMOVUPD (SI)(AX*8), Y0
	VMOVUPD (DI)(AX*8), Y1
	VMOVUPD Y1, (SI)(AX*8)
	VMOVUPD Y0, (DI)(AX*8)
	VMOVUPD 32(SI)(AX*8), Y2
	VMOVUPD 32(DI)(AX*8), Y3
	VMOVUPD Y3, 32(SI)(AX*8)
	VMOVUPD Y2, 32(DI)(AX*8)
	ADDQ $8, AX
	CMPQ AX, DX
	JLT  loop

tail:
	LEAQ 4(AX), DX
	CMPQ DX, CX
	JGT  scalar
	VMOVUPD (SI)(AX*8), Y0
	VMOVUPD (DI)(AX*8), Y1
	VMOVUPD Y1, (SI)(AX*8)
	VMOVUPD Y0, (DI)(AX*8)
	MOVQ DX, AX

scalar:
	CMPQ AX, CX
	JGE  done

scalarLoop:
	VMOVSD (SI)(AX*8), X0
	VMOVSD (DI)(AX*8), X1
	VMOVSD X1, (SI)(AX*8)
	VMOVSD X0, (DI)(AX*8)
	INCQ AX
	CMPQ AX, CX
	JLT  scalarLoop

done:
	VZEROUPPER
	RET
