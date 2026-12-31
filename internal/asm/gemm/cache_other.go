// Copyright ©2026 The Gonum Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

//go:build !(amd64 || (arm64 && (darwin || linux))) || noasm || gccgo || safe

package gemm

func detectCaches() Cache { return Cache{} }
