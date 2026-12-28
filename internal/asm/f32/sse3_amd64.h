// Copyright ©2026 The Gonum Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

// SSE3 operations used by the kernels in this package. GOAMD64=v1 guarantees
// only SSE2, so there each operation is an SSE2 sequence that gives the same
// value in every lane.

#ifdef GOAMD64_v1

// DUP_LOW(src, dst): dst = { src[0], src[0] }
#define DUP_LOW(src, dst) \
	MOVSD    src, dst \
	UNPCKLPD dst, dst

// HADD_PD(src, dst, tmp): dst = { dst[0]+dst[1], src[0]+src[1] }
// tmp is clobbered. src and dst may be the same register.
#define HADD_PD(src, dst, tmp) \
	MOVAPS   dst, tmp \
	UNPCKHPD src, tmp \
	UNPCKLPD src, dst \
	ADDPD    tmp, dst

// HADD_PS(src, dst, tmp): dst = { dst[0]+dst[1], dst[2]+dst[3], src[0]+src[1], src[2]+src[3] }
// tmp is clobbered. src and dst may be the same register.
#define HADD_PS(src, dst, tmp) \
	MOVAPS dst, tmp        \
	SHUFPS $0xDD, src, tmp \
	SHUFPS $0x88, src, dst \
	ADDPS  tmp, dst

// DUP_EVEN(src, dst): dst = { src[0], src[0], src[2], src[2] }
#define DUP_EVEN(src, dst) \
	MOVAPS src, dst        \
	SHUFPS $0xA0, dst, dst

// DUP_ODD(src, dst): dst = { src[1], src[1], src[3], src[3] }
#define DUP_ODD(src, dst) \
	MOVAPS src, dst        \
	SHUFPS $0xF5, dst, dst

#else

#define DUP_LOW(src, dst) MOVDDUP src, dst
#define HADD_PD(src, dst, tmp) HADDPD src, dst
#define HADD_PS(src, dst, tmp) HADDPS src, dst
#define DUP_EVEN(src, dst) MOVSLDUP src, dst
#define DUP_ODD(src, dst) MOVSHDUP src, dst

#endif
