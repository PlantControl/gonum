// Copyright ©2026 The Gonum Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package simdbench

import (
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"strings"
	"testing"
)

// beyondSSE2 matches instructions that GOAMD64=v1 does not guarantee.
var beyondSSE2 = regexp.MustCompile(`^(ADDSUBP[SD]|HADDP[SD]|HSUBP[SD]|MOVDDUP|MOVS[HL]DUP|LDDQU|` + // SSE3
	`PSHUFB|PALIGNR|PABS[BWD]|PSIGN[BWD]|PHADD\w+|PHSUB\w+|PMADDUBSW|PMULHRSW|` + // SSSE3
	`P?BLEND\w+|DPP[SD]|ROUND[SP][SD]|INSERTPS|EXTRACTPS|PINSR[BDQ]|PEXTR[BDQ]|PTEST|PMULLD|PMULDQ|PCMPEQQ|PCMPGTQ|POPCNT\w*|CRC32\w*|` + // SSE4
	`V[A-Z]\w*)$`) // AVX and later

// TestAMD64BaselineInstructions checks that the assembly kernels in GOAMD64=v1
// builds use instructions newer than SSE2 only after testing the CPU.
func TestAMD64BaselineInstructions(t *testing.T) {
	if testing.Short() {
		t.Skip("builds and disassembles the kernels")
	}
	goTool, err := exec.LookPath("go")
	if err != nil {
		t.Skip("go tool not available")
	}
	dir := t.TempDir()
	for _, pkg := range []string{"c128", "c64", "f32", "f64"} {
		bin := filepath.Join(dir, pkg)
		build := exec.Command(goTool, "test", "-c", "-o", bin, "../"+pkg)
		build.Env = append(os.Environ(), "GOOS=linux", "GOARCH=amd64", "GOAMD64=v1", "CGO_ENABLED=0", "GOFLAGS=", "GOEXPERIMENT=")
		if out, err := build.CombinedOutput(); err != nil {
			t.Fatalf("build %s: %v\n%s", pkg, err, out)
		}
		out, err := exec.Command(goTool, "tool", "objdump", "-s", `/internal/asm/`+pkg+`\.`, bin).Output()
		if err != nil {
			t.Fatalf("disassemble %s: %v", pkg, err)
		}

		var guarded bool
		kernels := 0
		for _, line := range strings.Split(string(out), "\n") {
			if strings.HasPrefix(line, "TEXT ") {
				// Go code calls these only after testing useAVX.
				guarded = strings.Contains(line, ".rotAVX") || strings.Contains(line, ".swapAVX")
				if strings.Contains(line, "_amd64.s") {
					kernels++
				}
				continue
			}
			// Fields are the position, address, encoding, mnemonic and operands.
			f := strings.Fields(line)
			if len(f) < 4 || !strings.Contains(f[0], "_amd64.s:") {
				continue
			}
			switch {
			case strings.Contains(line, ".hasSSE3(SB)"):
				guarded = true
			case beyondSSE2.MatchString(f[3]) && !guarded:
				t.Errorf("%s: %s needs more than SSE2", f[0], f[3])
			}
		}
		if kernels == 0 {
			t.Errorf("no assembly kernels found in %s", pkg)
		}
	}
}
