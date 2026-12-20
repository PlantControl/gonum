// Copyright ©2026 The Gonum Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package lp

import (
	"errors"
	"math"
	"math/big"

	"plantcontrol.org/v1/gonum/mat"
)

// ErrIterationLimit reports that BoundedSimplex stopped before optimality.
var ErrIterationLimit = errors.New("lp: iteration limit reached")

// BoundedResult is an optimal solution from BoundedSimplex.
type BoundedResult struct {
	// F is the optimal objective cᵀx.
	F float64
	// X is the optimal point.
	X []float64
	// Dual holds the equality-row multipliers y, so that c - Aᵀy is
	// nonnegative where x is at its lower bound, nonpositive where x is at
	// its upper bound, and zero where x is strictly between its bounds.
	Dual []float64
	// Iterations counts primal simplex pivots and bound flips over both
	// phases, and dual simplex pivots, whose bound flips are not counted.
	Iterations int
	// Basis is the optimal basis, for a warm start with BoundedSimplexFrom.
	Basis *Basis
}

// Basis records an optimal basis of BoundedSimplex.
type Basis struct {
	head   []int // per row: the basic variable, or -1-i for row i's artificial
	status []int // per variable
}

// BoundedSimplex solves the linear program
//
//	minimize	cᵀ x
//	s.t.		A x = b,
//			lower ≤ x ≤ upper,
//
// where a bound may be infinite. It is a revised simplex method for bounded
// variables that starts from the basis of slack columns, one per row whose
// only nonzero is in that row, with an artificial variable fixed at zero
// where a row has none. From there the dual simplex method runs first
// (Koberstein, "The dual simplex method, techniques for a fast and stable
// implementation", PhD thesis, Paderborn, 2005): if the basis is not dual
// feasible, a phase 1 finds one that is by solving the problem with a zero
// right-hand side and each variable boxed around zero on the sides where
// it has no finite bound (Koberstein and Suhl, "Progress in the dual
// simplex method for large scale LP problems: practical dual phase 1
// algorithms", 2007). Reduced costs of the wrong sign at the level of the
// tolerance, as phase 1 can leave, are removed by shifting their costs, and
// a run of degenerate dual pivots perturbs the costs; the primal simplex
// method removes what the shifts and the perturbation leave. If the
// dual method gives up, the primal method solves from the artificial basis
// in two phases (Chvátal, Linear Programming, ch. 8), with devex pricing
// (Forrest and Goldfarb, "Steepest-edge simplex algorithms for linear
// programming", 1992) and Harris's two-pass ratio test. Its first phase
// ends once the artificial variables are zero. In the second, a run of
// degenerate pivots widens the bounds of the basic variables by small
// random amounts, and the dual simplex method removes what the widening
// leaves; once every basic variable is widened, Bland's rule takes over
// among pivots that are not small. That limits cycling but does not rule it
// out; a problem that still cycles ends in ErrIterationLimit.
//
// Each pivot reuses an LU factorization of an earlier basis through
// product-form eta updates, and updates the reduced costs from its row of
// the tableau. The basis is factorized again after 64 updates, or sooner
// when the updates have come to cost more than a factorization saves. The
// factorization is sparse, with Markowitz pivot selection, unless A is
// dense, so the cost of a pivot follows the nonzeros of the factors rather
// than m².
//
// A result is returned only for a basis that is optimal on a fresh
// factorization and satisfies A x = b. ErrInfeasible comes with row
// multipliers y for which yᵀA x cannot reach yᵀb within the bounds, and
// ErrUnbounded with a feasible point and a direction of falling cost that
// leaves A x unchanged and keeps the finite bounds. In both proofs a
// coefficient counts as zero only at rounding level; a small one is passed
// over only if it would take a move of more than 1e9 for it to matter.
// If a small price can move an unbounded variable, phase one checks
// the move before concluding that the constraints are infeasible.
// A separate search can find a decreasing direction in a finite box and
// check it against the original constraints at a fresh feasible point.
//
// If A implements mat.ColNonZeroDoer, only its nonzero elements are read,
// so a sparse A with many columns need not be stored densely.
//
// tol is the optimality and feasibility tolerance; zero selects 1e-9.
// BoundedSimplex returns ErrInfeasible, ErrUnbounded, ErrIterationLimit, or
// ErrSingular if a basis cannot be factorized or no method reaches a
// verdict it can check. It panics if the input sizes do not match or a
// lower bound exceeds its upper bound.
func BoundedSimplex(c []float64, A mat.Matrix, b, lower, upper []float64, tol float64) (BoundedResult, error) {
	return BoundedSimplexFrom(nil, c, A, b, lower, upper, tol)
}

// BoundedSimplexFrom is BoundedSimplex started from the basis of an earlier
// solve. Costs, right-hand sides and bounds may change. The earlier problem
// may have had fewer columns, which start nonbasic at a finite bound or at
// zero if free, and fewer rows, appended after its rows, which start with
// their artificial variable basic.
//
// If the basis is still primal feasible, the primal simplex method continues
// from it. Otherwise, if it is dual feasible, as after tightening bounds or
// appending rows to an optimal basis, the dual simplex method restores
// primal feasibility. If neither holds, the dual phase 1 starts from it. If
// the basis is singular, or no verdict is reached from it within
// 10·(n+m+1) pivots, BoundedSimplexFrom solves from scratch, so the verdict
// does not depend on whether the warm start was usable unless the pivots it
// spent leave too few for the rest. A nil start is the same as
// BoundedSimplex.
//
// One call of BoundedSimplex or BoundedSimplexFrom makes at most
// 50·(n+m+1) pivots over all the methods it tries, and returns
// ErrIterationLimit when they run out.
func BoundedSimplexFrom(start *Basis, c []float64, A mat.Matrix, b, lower, upper []float64, tol float64) (BoundedResult, error) {
	return BoundedSimplexLimited(start, c, A, b, lower, upper, tol, Limits{})
}

// Limits bounds one call of BoundedSimplexLimited.
type Limits struct {
	// Pivots caps the pivots over all the methods tried. Zero, or more
	// than 50·(n+m+1), selects 50·(n+m+1).
	Pivots int
	// Stop, if not nil, is called before each pivot. Once it reports
	// true, the call tries no other method and returns ErrIterationLimit.
	Stop func() bool
}

// BoundedSimplexLimited is BoundedSimplexFrom within lim.
func BoundedSimplexLimited(start *Basis, c []float64, A mat.Matrix, b, lower, upper []float64, tol float64, lim Limits) (BoundedResult, error) {
	m, n := A.Dims()
	budget := iterationFactor * (n + m + 1)
	if lim.Pivots > 0 {
		budget = min(budget, lim.Pivots)
	}
	return boundedSimplexStop(newFactor, start, c, A, b, lower, upper, tol, budget, lim.Stop)
}

// boundedSimplex is BoundedSimplexFrom with at most budget pivots in all.
func boundedSimplex(factor func(m, n, nnz int) basisFactor, start *Basis, c []float64, A mat.Matrix, b, lower, upper []float64, tol float64, budget int) (BoundedResult, error) {
	return boundedSimplexStop(factor, start, c, A, b, lower, upper, tol, budget, nil)
}

// boundedSimplexStop is boundedSimplex ended early once stop reports true.
func boundedSimplexStop(factor func(m, n, nnz int) basisFactor, start *Basis, c []float64, A mat.Matrix, b, lower, upper []float64, tol float64, budget int, stop func() bool) (BoundedResult, error) {
	m, n := A.Dims()
	if len(c) != n || len(b) != m || len(lower) != n || len(upper) != n {
		panic(badShape)
	}
	for j := range n {
		if lower[j] > upper[j] {
			panic("lp: lower bound exceeds upper bound")
		}
	}
	if tol == 0 {
		tol = 1e-9
	}
	if start != nil && (len(start.head) > m || len(start.status) > n) {
		panic(badShape)
	}
	s := newBounded(factor, c, A, b, lower, upper, tol)
	s.stop = stop
	// share caps an attempt that another follows, so that the last has
	// pivots left.
	share := func() int { return min(budget, s.iterations+dualFactor*(n+m+1)) }
	restart := func() {
		spent, weak := s.iterations, s.weak
		*s = *newBounded(factor, c, A, b, lower, upper, tol)
		s.iterations, s.weak, s.stop = spent, weak, stop
	}
	more := func(err error) bool { return unsettled(err) && !s.stopped }
	err := errUnsettled
	if start != nil {
		if s.warm(start) {
			s.limit = share()
			err = s.settle()
		}
		if more(err) {
			restart()
		}
	}
	if more(err) {
		// From the basis of slack columns the dual simplex method needs no
		// artificial variables to move.
		if s.warm(s.slackBasis()) {
			s.dualFirst = true
			s.limit = share()
			err = s.settle()
			// A fresh feasible basis can be lost to cycling after a cold restart.
			if err == errUnsettled && s.iterations < s.limit && s.refactor() == nil && s.within(s.tol) && s.residual() == nil {
				if s.retryRay(factor, A, s) {
					err = ErrUnbounded
				} else if s.stopped || s.iterations >= budget {
					err = ErrIterationLimit
				}
			}
		}
	}
	if more(err) {
		restart()
		s.limit = budget
		err = s.solve()
	}
	if more(err) && s.iterations < budget {
		if s.inconsistentRow() {
			err = ErrInfeasible
		} else if s.weak == ErrUnbounded {
			err = s.weak
		} else {
			s.limit = budget
			if s.retryRay(factor, A, nil) {
				err = ErrUnbounded
			} else if s.stopped || s.iterations >= budget {
				err = ErrIterationLimit
			}
		}
	}
	if err == nil && !s.finitePrices() {
		err = ErrSingular
	}
	if err != nil {
		if errors.Is(err, errUnsettled) {
			err = ErrSingular
		}
		return BoundedResult{Iterations: s.iterations}, err
	}
	res := BoundedResult{X: s.x[:n:n], Dual: s.y, Iterations: s.iterations, Basis: s.basis()}
	for j := range n {
		res.F += c[j] * s.x[j]
	}
	if math.IsInf(res.F, 0) || math.IsNaN(res.F) {
		return BoundedResult{Iterations: s.iterations}, ErrSingular
	}
	return res, nil
}

const (
	refactorEvery   = 64
	blandAfter      = 50
	pivotTol        = 1e-9
	iterationFactor = 50
	// dualFactor bounds the attempts from a warm start and from the slack
	// basis, so that a failure leaves most of the pivots to the primal
	// method.
	dualFactor   = 10
	settleRounds = 20
	// stablePivot is the smallest dual simplex pivot accepted, as a
	// fraction of the largest entry of its column.
	stablePivot = 1e-7
	// costShift scales the cost perturbation that separates tied dual
	// ratios.
	costShift = 1e-6
	// boundShift scales the widening of bounds that separates tied primal
	// ratios.
	boundShift = 1e-7
	// shiftLimit is how many times its tolerance a reduced cost of the wrong
	// sign may be for dualStart to shift its cost rather than refuse.
	shiftLimit = 1e3
	// rowDensity is the fraction of nonzeros in a row of the basis inverse
	// below which the pivot row is formed from the rows of A.
	rowDensity = 0.5
	// devexReset is the reference weight above which primal pricing starts
	// a new reference framework.
	devexReset = 1e7
	// roundTol is the size, against the terms of a sum, below which the
	// sum counts as rounding error when a verdict is checked.
	roundTol = 1e-12
)

// errUnsettled reports that a method gave up without a verdict, so another
// should be tried.
var errUnsettled = errors.New("lp: no verdict")

// halt reports whether the pivots have run out or the caller has stopped
// the call.
func (s *bounded) halt() bool {
	if s.iterations >= s.limit {
		return true
	}
	if s.stop != nil && !s.stopped {
		s.stopped = s.stop()
	}
	return s.stopped
}

// unsettled reports whether err leaves the problem undecided.
func unsettled(err error) bool {
	return err != nil && !errors.Is(err, ErrInfeasible) && !errors.Is(err, ErrUnbounded)
}

// blandPivot is the smallest pivot Bland's rule takes, as a fraction of the
// largest among the rows that tie. Taking the smallest index whatever its
// pivot can choose one at rounding level, after which the basis cannot be
// factorized. A larger fraction leaves fewer such bases but lets more
// degenerate problems cycle to the iteration limit.
const blandPivot = 1e-5

const (
	atLower = iota
	atUpper
	atZero // free nonbasic variable held at zero
	basic
)

type bounded struct {
	m, n, total int
	tol         float64
	columns     // [A | artificial identity]

	b            []float64
	cost         []float64 // phase cost
	c            []float64 // original cost, padded with zeros
	lower, upper []float64
	x            []float64
	status       []int
	head         []int // head[i] is the variable basic in row i

	lu         basisFactor
	fresh      bool   // no update since the last factorization
	barred     []bool // per row: its pivot was unstable in this basis
	bars       []int
	shifted    []bool       // per variable: its cost is perturbed
	expanded   []bool       // per structural variable: its bounds are widened
	bounds     [2][]float64 // the lower and upper bounds before expand
	ray        []float64    // a direction of falling cost found by phase 1
	weak       error        // the verdict of a proof that holds only to tolerance
	dualFirst  bool         // seek a dual feasible basis before any primal pivot
	seed       uint64
	rows       []int // ratio test candidates
	y          []float64
	alpha      []float64
	work       []float64
	rho        []float64 // a row of the basis inverse
	arow       []float64 // per variable: its entry of the pivot row
	d          []float64 // per nonbasic variable: its reduced cost, updated at each pivot
	dtol       []float64 // the tolerance for the sign of d
	priced     bool      // y, d and dtol belong to the basis and the phase costs
	devex      []float64 // per nonbasic variable: its reference weight in primal pricing
	byRow      *columns  // the columns of A by rows, built when first used
	bland      bool
	objScale   float64 // magnitude of the phase objective, for progress tests
	stall      int
	limit      int
	iterations int
	stop       func() bool
	stopped    bool

	densePivots int
	panel       *pivotPanel
}

func newBounded(factor func(m, n, nnz int) basisFactor, c []float64, A mat.Matrix, b, lower, upper []float64, tol float64) *bounded {
	m, n := A.Dims()
	s := &bounded{m: m, n: n, total: n + m, tol: tol}
	s.start = make([]int, 0, n+m+1)
	add := func(i, _ int, v float64) {
		if v != 0 {
			s.index = append(s.index, i)
			s.value = append(s.value, v)
		}
	}
	cols, sparse := A.(mat.ColNonZeroDoer)
	for j := range n {
		s.start = append(s.start, len(s.index))
		if sparse {
			cols.DoColNonZero(j, add)
			continue
		}
		for i := range m {
			add(i, j, A.At(i, j))
		}
	}
	s.start = append(s.start, len(s.index))
	s.b = append([]float64(nil), b...)
	s.c = make([]float64, n+m)
	copy(s.c, c)
	s.cost = make([]float64, n+m)
	s.lower = make([]float64, n+m)
	s.upper = make([]float64, n+m)
	copy(s.lower, lower)
	copy(s.upper, upper)
	s.x = make([]float64, n+m)
	s.status = make([]int, n+m)
	for j := range n {
		switch {
		case !math.IsInf(lower[j], -1):
			s.x[j], s.status[j] = lower[j], atLower
		case !math.IsInf(upper[j], 1):
			s.x[j], s.status[j] = upper[j], atUpper
		default:
			s.x[j], s.status[j] = 0, atZero
		}
	}
	// Artificial i carries the row residual with a sign that makes it
	// nonnegative, so the starting basis is a signed identity.
	residual := append([]float64(nil), b...)
	for j := range n {
		if s.x[j] != 0 {
			for k := s.start[j]; k < s.start[j+1]; k++ {
				residual[s.index[k]] -= s.value[k] * s.x[j]
			}
		}
	}
	s.head = make([]int, m)
	for i := range m {
		j := n + i
		s.index = append(s.index, i)
		sign := 1.0
		if residual[i] < 0 {
			sign = -1
		}
		s.value = append(s.value, sign)
		s.start = append(s.start, len(s.index))
		s.x[j] = math.Abs(residual[i])
		s.lower[j], s.upper[j] = 0, math.Inf(1)
		s.cost[j] = 1
		s.status[j] = basic
		s.head[i] = j
	}
	s.y = make([]float64, m)
	s.alpha = make([]float64, m)
	s.lu = factor(m, n, s.start[n])
	s.work = make([]float64, m)
	buf := make([]float64, 3*(n+m)+m)
	s.arow, buf = buf[:n+m:n+m], buf[n+m:]
	s.d, buf = buf[:n+m:n+m], buf[n+m:]
	s.dtol, s.rho = buf[:n+m:n+m], buf[n+m:]
	s.barred = make([]bool, m)
	s.limit = iterationFactor * (n + m + 1)
	return s
}

// solve is the primal simplex method in two phases from the artificial
// basis.
func (s *bounded) solve() error {
	if err := s.refactor(); err != nil {
		return err
	}
	if err := s.run(); err != nil {
		return err
	}
	infeasibility := 0.0
	scale := 1.0
	for i := range s.m {
		infeasibility += s.x[s.n+i]
		scale = math.Max(scale, math.Abs(s.b[i]))
	}
	if infeasibility > s.tol*scale*float64(max(s.m, 1)) {
		if !s.fresh {
			if err := s.refactor(); err != nil {
				return err
			}
		}
		s.btran()
		if s.certify(s.y) {
			return ErrInfeasible
		}
		return errUnsettled
	}
	// Phase 2: artificials are fixed at zero; basic ones may still leave.
	for i := range s.m {
		j := s.n + i
		s.upper[j] = 0
		if s.status[j] != basic {
			s.x[j], s.status[j] = 0, atLower
		}
	}
	copy(s.cost, s.c)
	s.priced = false
	s.bland, s.stall = false, 0
	if err := s.run(); err != nil {
		return err
	}
	return s.settle()
}

// settle brings an installed phase 2 basis to optimality: by the primal
// simplex method if it is primal feasible, by the dual if it is dual
// feasible, and otherwise after a dual phase 1. It returns nil only for a
// basis that is optimal on a fresh factorization.
func (s *bounded) settle() error {
	started, reached := false, false
	for range settleRounds {
		if !s.fresh {
			if err := s.refactor(); err != nil {
				return err
			}
		}
		if s.within(2*s.tol) && s.optimal() {
			return s.residual()
		}
		if s.ray != nil && s.within(s.tol) && s.residual() == nil {
			strict, weak := s.rayProof(s.ray)
			if strict {
				return ErrUnbounded
			}
			if s.stopped || s.iterations >= s.limit {
				return ErrIterationLimit
			}
			// The ray keeps the bounds only to the tolerance of phase 1.
			if weak && s.weak == nil {
				s.weak = ErrUnbounded
			}
			s.ray = nil
		}
		switch {
		case s.within(s.tol) && (started || !s.dualFirst):
			s.bland, s.stall = false, 0
			if err := s.run(); err != nil {
				return err
			}
		case s.dualStart():
			if err := s.dual(); err != nil {
				return err
			}
		case !started:
			started = true
			if err := s.phase1(); err != nil {
				return err
			}
		case !reached:
			// No dual feasible basis was found. A feasible point decides
			// it: with the ray of phase 1 the problem is unbounded, and
			// without one the primal method goes on from there.
			reached = true
			if err := s.reach(); err != nil {
				return err
			}
		default:
			return errUnsettled
		}
	}
	return errUnsettled
}

// falls reports whether x, a point of the phase 1 problem, has a negative
// cost. Such a point is a direction that keeps A x and every finite bound
// of the original problem, so from a feasible point the objective falls
// without limit along it.
func (s *bounded) falls() bool {
	if !s.fresh {
		if s.refactor() != nil {
			return false
		}
	}
	if !s.within(s.tol) || s.residual() != nil {
		return false
	}
	f, size := 0.0, 0.0
	for j := range s.n {
		f += s.c[j] * s.x[j]
		size += math.Abs(s.c[j] * s.x[j])
	}
	return f < -math.Max(1e3*s.tol, 1e-9)*math.Max(1, size)
}

// reach moves an installed basis to a primal feasible one by the dual
// simplex method with zero costs, for which every basis is dual feasible.
func (s *bounded) reach() error {
	c := s.c
	s.c = make([]float64, s.total)
	clear(s.cost)
	s.priced = false
	err := errUnsettled
	if s.dualStart() {
		err = s.dual()
	}
	s.c = c
	copy(s.cost, c)
	s.priced = false
	return err
}

// optimal reports whether no nonbasic variable prices out, and leaves the
// multipliers of the true costs in y.
func (s *bounded) optimal() bool {
	s.bland = false
	if !s.priced {
		s.reprice()
	}
	for j := range s.total {
		if s.way(j) != 0 {
			return false
		}
	}
	return true
}

// A non-finite multiplier or price can make both sign tests in way
// false. Only unfixed nonbasic variables have current reduced costs.
func (s *bounded) finitePrices() bool {
	finite := func(v float64) bool { return !math.IsNaN(v) && !math.IsInf(v, 0) }
	for _, v := range s.y {
		if !finite(v) {
			return false
		}
	}
	for j := range s.n {
		if s.status[j] != basic && s.lower[j] != s.upper[j] && (!finite(s.d[j]) || !finite(s.dtol[j])) {
			return false
		}
	}
	return true
}

// residual checks A x = b, which holds after a factorization unless the
// basis is too ill-conditioned for its factors to mean anything.
func (s *bounded) residual() error {
	r, size := s.work, s.alpha
	for i := range r {
		r[i], size[i] = s.b[i], math.Abs(s.b[i])
	}
	for j := range s.total {
		if s.x[j] == 0 {
			continue
		}
		if math.IsInf(s.x[j], 0) || math.IsNaN(s.x[j]) {
			return errUnsettled
		}
		for k := s.start[j]; k < s.start[j+1]; k++ {
			t := s.value[k] * s.x[j]
			r[s.index[k]] -= t
			size[s.index[k]] += math.Abs(t)
		}
	}
	tol := math.Max(1e3*s.tol, 1e-9)
	for i := range r {
		if r[i] != 0 && !(math.Abs(r[i]) <= tol*math.Max(1, size[i]) && size[i] <= math.MaxFloat64) {
			return errUnsettled
		}
	}
	return nil
}

// A failed basis search may still leave a single row outside the box.
// Use the original bounds, including every open side.
func (s *bounded) inconsistentRow() bool {
	lo, hi, size := s.work, s.alpha, s.y
	clear(lo)
	clear(hi)
	clear(size)
	for j := range s.n {
		for k := s.start[j]; k < s.start[j+1]; k++ {
			i, a := s.index[k], s.value[k]
			if a == 0 {
				continue
			}
			l, u := s.lower[j], s.upper[j]
			if a < 0 {
				l, u = u, l
			}
			v, w := a*l, a*u
			lo[i] += v
			hi[i] += w
			if !math.IsInf(v, 0) {
				size[i] += math.Abs(v)
			}
			if !math.IsInf(w, 0) {
				size[i] += math.Abs(w)
			}
		}
	}
	for i, rhs := range s.b {
		margin := s.tol * math.Max(1, math.Abs(rhs)+size[i])
		if lo[i] < math.Inf(1) && lo[i]-rhs > margin || hi[i] > math.Inf(-1) && rhs-hi[i] > margin {
			return true
		}
	}
	return false
}

// Near the normal boundary even the product error can underflow.
// Scaling the operands exposes the low bits lost by the unscaled FMA.
func lostProduct(a, b, p float64) bool {
	if math.Abs(p) >= 0x1p-968 || a == 0 || b == 0 {
		return false
	}
	if p == 0 {
		return true
	}
	rem := math.FMA(a*0x1p128, b, -p*0x1p128)
	return rem != math.FMA(a, b, -p)*0x1p128
}

// certify reports whether y proves the problem infeasible: over the bounds,
// yᵀA x cannot reach yᵀb. A column with no bound on the side that would
// help is passed over only if closing the gap would move it by more than
// 1/pivotTol, or if its entry of yᵀA is at rounding level against its
// terms. An entry that is merely small does not qualify: on such a column
// it moves yᵀA x as far as the gap asks. A proof that holds only with
// every entry below the pivot tolerance taken for zero is recorded as
// weak.
func (s *bounded) certify(y []float64) bool {
	return s.boxContradiction(y, false)
}

// Roundoff in a dense triangular solve can spread a few nonzero
// multipliers into unrelated rows. Drop small terms only in y, then
// test this new certificate without overlooking any open column.
func (s *bounded) sparseCertificate(y []float64) bool {
	var peak float64
	for _, v := range y {
		peak = math.Max(peak, math.Abs(v))
	}
	if !(peak > 0 && peak <= math.MaxFloat64) {
		return false
	}
	changed := false
	for i, v := range y {
		if v != 0 && math.Abs(v) <= roundTol*peak {
			v = 0
			changed = true
		}
		s.work[i] = v
	}
	return changed && s.boxContradiction(s.work, true)
}

func (s *bounded) boxContradiction(y []float64, strict bool) bool {
	rhs, size := 0.0, 0.0
	for i, v := range y {
		rhs += v * s.b[i]
		size += math.Abs(v * s.b[i])
	}
	// lo and hi bound yᵀA x over the finite bounds; openLo and openHi are
	// the largest entries on columns that could carry it past them.
	lo, hi, openLo, openHi := 0.0, 0.0, 0.0, 0.0
	for j := range s.n {
		z, terms := 0.0, 0.0
		for k := s.start[j]; k < s.start[j+1]; k++ {
			t := y[s.index[k]] * s.value[k]
			if lostProduct(y[s.index[k]], s.value[k], t) {
				return false
			}
			z += t
			terms += math.Abs(t)
		}
		if !(terms <= math.MaxFloat64) {
			return false
		}
		if math.Abs(z) <= roundTol*terms {
			if terms == 0 || !strict && s.status[j] == basic {
				continue
			}
			if strict && (math.IsInf(s.lower[j], -1) || math.IsInf(s.upper[j], 1)) {
				return false
			}
			z = s.precisePrice(j, y)
			if math.Abs(z) <= roundTol*roundTol*terms {
				var ok bool
				z, ok = s.exactPrice(j, y)
				if !ok {
					return false
				}
			}
			if z == 0 {
				continue
			}
		}
		l, u := s.lower[j], s.upper[j]
		if z < 0 {
			l, u = u, l
		}
		magnitude := math.Abs(z)
		if strict {
			magnitude = terms
		}
		if math.IsInf(l, 0) {
			openLo = math.Max(openLo, math.Abs(z))
		} else {
			lo += z * l
			size += magnitude * math.Abs(l)
		}
		if math.IsInf(u, 0) {
			openHi = math.Max(openHi, math.Abs(z))
		} else {
			hi += z * u
			size += magnitude * math.Abs(u)
		}
	}
	if !(size <= math.MaxFloat64) {
		return false
	}
	if strict {
		margin := math.Max(roundTol, s.tol) * math.Max(1, size)
		return openHi == 0 && rhs-hi > margin || openLo == 0 && lo-rhs > margin
	}
	margin := s.tol * math.Max(1, size)
	for _, side := range [][2]float64{{rhs - hi, openHi}, {lo - rhs, openLo}} {
		gap, open := side[0], side[1]
		// A move outside floating-point range is not a proof of infeasibility.
		if gap <= margin || open > 0 && math.IsInf(gap/open, 1) {
			continue
		}
		if open <= pivotTol*gap {
			return true
		}
		// With open columns taken for zero below the pivot tolerance
		// alone, the proof holds only if they stay within 1/pivotTol of
		// the gap.
		if open <= pivotTol && s.weak == nil {
			s.weak = ErrInfeasible
		}
	}
	return false
}

// The recession cone contains a decreasing direction if and only if
// its intersection with any positive-width box around zero does.
// Balance nonzero costs first. On the last restart, scaling the box
// by column norms can resolve rays hidden by large coefficients.
// Check the direction and a fresh feasible point in the original LP.
func (s *bounded) retryRay(factor func(m, n, nnz int) basisFactor, a mat.Matrix, point *bounded) bool {
	n := s.n
	lo, hi := make([]float64, n), make([]float64, n)
	attempt := func(p *bounded, solve func() error) bool {
		if s.halt() {
			return false
		}
		p.limit, p.iterations, p.stop = s.limit, s.iterations, s.stop
		err := solve()
		s.iterations, s.stopped = p.iterations, p.stopped
		return err == nil && !s.stopped
	}
	passes := 2
	if point == nil {
		passes++
	}
	for pass := range passes {
		open, scaled := false, false
		for j := range n {
			if !math.IsInf(s.lower[j], -1) && !math.IsInf(s.upper[j], 1) {
				continue
			}
			open = true
			scale := 1.
			switch pass {
			case 0:
				scale = math.Abs(s.c[j])
			case 2:
				scale = 0
				for k := s.start[j]; k < s.start[j+1]; k++ {
					scale = math.Max(scale, math.Abs(s.value[k]))
				}
			}
			width := 1.0
			if scale > 0 && scale <= math.MaxFloat64 {
				width = math.Ldexp(1, min(1023, -math.Ilogb(scale)))
				scaled = scaled || width != 1
			}
			if math.IsInf(s.lower[j], -1) {
				lo[j] = -width
			}
			if math.IsInf(s.upper[j], 1) {
				hi[j] = width
			}
		}
		if !open || s.stopped || s.iterations >= s.limit {
			return false
		}
		if !scaled && pass != 1 {
			continue
		}
		ray := newBounded(factor, s.c[:n], a, make([]float64, s.m), lo, hi, s.tol)
		if !attempt(ray, ray.solve) || !ray.falls() {
			continue
		}
		if point == nil {
			feasible := func() bool {
				return (point.fresh || point.refactor() == nil) && point.within(s.tol) && point.residual() == nil
			}
			point = newBounded(factor, s.c[:n], a, s.b, s.lower[:n], s.upper[:n], s.tol)
			if !point.warm(point.slackBasis()) || !attempt(point, point.reach) || !feasible() {
				if s.stopped || s.iterations >= s.limit {
					return false
				}
				point = newBounded(factor, make([]float64, n), a, s.b, s.lower[:n], s.upper[:n], s.tol)
				if !attempt(point, point.solve) || !feasible() {
					return false
				}
				copy(point.c, s.c)
			}
		}
		point.limit, point.iterations, point.stop = s.limit, s.iterations, s.stop
		ok := point.recedes(ray.x)
		s.iterations, s.stopped = point.iterations, point.stopped
		if ok {
			return true
		}
	}
	return false
}

// slackBasis is the basis of one column per row whose only nonzero is in
// that row, the widest by its bounds, and of the row's artificial variable
// where there is none.
func (s *bounded) slackBasis() *Basis {
	b := &Basis{head: make([]int, s.m), status: make([]int, s.n)}
	for i := range b.head {
		b.head[i] = -1 - i
	}
	for j := range s.n {
		if s.start[j+1]-s.start[j] != 1 || s.lower[j] == s.upper[j] {
			continue
		}
		i := s.index[s.start[j]]
		if k := b.head[i]; k >= 0 {
			if s.upper[k]-s.lower[k] >= s.upper[j]-s.lower[j] {
				continue
			}
			b.status[k] = atLower
		}
		b.head[i], b.status[j] = j, basic
	}
	return b
}

// phase1 moves an installed basis to a dual feasible one by the dual
// simplex method on the problem with a zero right-hand side whose
// variables are boxed around zero on the sides where they have no finite
// bound to rest on (Koberstein and Suhl, 2007). Its optimal basis is dual
// feasible for the original problem if any basis is.
func (s *bounded) phase1() error {
	lower := append([]float64(nil), s.lower...)
	upper := append([]float64(nil), s.upper...)
	b := append([]float64(nil), s.b...)
	clear(s.b)
	s.priced = false
	for j := range s.n {
		lo, up := !math.IsInf(lower[j], -1), !math.IsInf(upper[j], 1)
		switch {
		case lo && up:
			s.lower[j], s.upper[j] = 0, 0
		case lo:
			s.lower[j], s.upper[j] = 0, 1
		case up:
			s.lower[j], s.upper[j] = -1, 0
		default:
			s.lower[j], s.upper[j] = -1000, 1000
		}
		if s.status[j] != basic {
			s.x[j], s.status[j] = s.lower[j], atLower
		}
	}
	err := errUnsettled
	if s.dualStart() {
		err = s.dual()
	}
	if err == nil {
		if s.falls() {
			s.ray = append([]float64(nil), s.x...)
		}
	}
	copy(s.lower, lower)
	copy(s.upper, upper)
	copy(s.b, b)
	s.priced = false
	for j := range s.n {
		if s.status[j] == basic {
			continue
		}
		switch {
		case !math.IsInf(lower[j], -1):
			s.x[j], s.status[j] = lower[j], atLower
		case !math.IsInf(upper[j], 1):
			s.x[j], s.status[j] = upper[j], atUpper
		default:
			s.x[j], s.status[j] = 0, atZero
		}
	}
	if err != nil {
		if errors.Is(err, ErrInfeasible) {
			err = errUnsettled
		}
		return err
	}
	if s.fresh {
		s.place()
		return nil
	}
	return s.refactor()
}

// warm installs a previous basis for phase 2 and reports whether it is
// nonsingular. Rows beyond those of start keep their artificial basic.
func (s *bounded) warm(start *Basis) bool {
	n := s.n
	for i := range s.m {
		j := n + i
		s.upper[j], s.x[j], s.status[j] = 0, 0, atLower
		s.value[s.start[j]] = 1
	}
	for j, st := range start.status {
		if st == basic {
			continue
		}
		switch {
		case st == atUpper && !math.IsInf(s.upper[j], 1):
			s.x[j], s.status[j] = s.upper[j], atUpper
		case !math.IsInf(s.lower[j], -1):
			s.x[j], s.status[j] = s.lower[j], atLower
		case !math.IsInf(s.upper[j], 1):
			s.x[j], s.status[j] = s.upper[j], atUpper
		default:
			s.x[j], s.status[j] = 0, atZero
		}
	}
	for i := range s.m {
		j := n + i
		if i < len(start.head) {
			j = start.head[i]
			if j < 0 {
				j = n + (-1 - j)
			}
		}
		if s.status[j] == basic {
			return false
		}
		s.head[i] = j
		s.status[j] = basic
	}
	for j := range start.status {
		if start.status[j] == basic && s.status[j] != basic {
			return false
		}
	}
	if s.refactor() != nil {
		return false
	}
	copy(s.cost, s.c)
	return true
}

// within reports whether the basic values are within their bounds relaxed
// by tol. The ratio test relaxes bounds by s.tol only, so a basic value
// further outside would block every primal step.
func (s *bounded) within(tol float64) bool {
	for _, j := range s.head {
		if s.x[j] < s.lower[j]-tol || s.x[j] > s.upper[j]+tol {
			return false
		}
	}
	return true
}

func (s *bounded) basis() *Basis {
	b := &Basis{head: make([]int, s.m), status: append([]int(nil), s.status[:s.n]...)}
	for i, j := range s.head {
		if j >= s.n {
			j = -1 - (j - s.n)
		}
		b.head[i] = j
	}
	return b
}

// run iterates the primal simplex method on the current phase cost. The
// entering variable has the largest reduced cost against its devex
// reference weight (Forrest and Goldfarb, "Steepest-edge simplex algorithms
// for linear programming", Math. Programming 57, 1992, section 5). Reduced
// costs, multipliers and weights are updated from the pivot row, and the
// first two recomputed after each factorization; the reduced cost of the
// variable chosen is always recomputed from the multipliers, and run
// returns only when a pricing of every column from fresh multipliers finds
// none, or, with the costs of the first phase, once every artificial
// variable is within the tolerance of zero on a fresh factorization: a
// feasible basis is all that phase is for, and pivots past it are
// degenerate.
func (s *bounded) run() (err error) {
	defer func() { s.unexpand(err == nil) }()
	first := false
	for i := range s.m {
		first = first || s.cost[s.n+i] != 0
	}
	s.objScale = 0
	for j := range s.total {
		s.objScale += math.Abs(s.cost[j] * s.x[j])
	}
	if s.devex == nil {
		s.devex = make([]float64, s.total)
	}
	for j := range s.devex {
		s.devex[j] = 1
	}
	// exact: the reduced costs were computed from the multipliers of this
	// basis, with no update since.
	exact := s.priced
	for {
		if s.halt() {
			return ErrIterationLimit
		}
		if first && s.artificialsClear() {
			if s.fresh {
				return nil
			}
			if err := s.refactor(); err != nil {
				return err
			}
			continue
		}
		if !s.priced {
			s.reprice()
			exact = true
		}
		q, dir := s.enter()
		if q < 0 && first && exact {
			q, dir = s.openImprovement()
			if q >= 0 && !s.fresh {
				if err := s.refactor(); err != nil {
					return err
				}
				continue
			}
		}
		if q < 0 {
			if exact {
				return nil
			}
			s.priced = false
			continue
		}
		if !exact {
			// Updated values chose q; the multipliers decide.
			s.d[q], s.dtol[q] = s.reducedCost(q)
			if d := float64(dir) * s.d[q]; d >= -s.dtol[q] {
				continue
			}
		}
		gain := math.Abs(s.d[q])
		s.ftran(q)
		theta, row, flip := s.ratio(q, dir)
		if row >= 0 && math.Abs(s.alpha[row]) <= pivotTol && !s.fresh {
			if err := s.refactor(); err != nil {
				return err
			}
			continue
		}
		if math.IsInf(theta, 1) {
			// Confirm the ray on a fresh factorization and against the
			// problem data. If only stale factors showed it, go on.
			stale := !s.fresh
			if stale {
				if err := s.refactor(); err != nil {
					return err
				}
			}
			if s.descends(q, dir) {
				return ErrUnbounded
			}
			if s.stopped || s.iterations >= s.limit {
				return ErrIterationLimit
			}
			if stale {
				continue
			}
			// The ratio test passed over a row that stops the step.
			if !s.priced {
				s.reprice()
				exact = true
			}
			s.ftran(q)
			if theta, row = s.blocker(q, dir); row < 0 {
				return errUnsettled
			}
		}
		s.iterations++
		// A step that barely changes the objective counts as degenerate,
		// so near-duplicate columns cannot alternate forever.
		if theta*gain <= s.tol*math.Max(1, s.objScale) {
			if s.stall++; s.stall >= blandAfter {
				if !first && s.expand() {
					s.stall = 0
				} else {
					s.bland = true
				}
			}
		} else {
			s.stall, s.bland = 0, false
		}
		step := float64(dir) * theta
		for i, a := range s.alpha {
			s.x[s.head[i]] -= step * a
		}
		s.x[q] += step
		if flip {
			if dir > 0 {
				s.x[q], s.status[q] = s.upper[q], atUpper
			} else {
				s.x[q], s.status[q] = s.lower[q], atLower
			}
			continue
		}
		leave := s.head[row]
		if float64(dir)*s.alpha[row] > 0 {
			s.x[leave], s.status[leave] = s.lower[leave], atLower
		} else {
			s.x[leave], s.status[leave] = s.upper[leave], atUpper
		}
		if !s.stable(row) {
			// An update on a pivot this small against its column would
			// multiply the error in every later solve; factorize instead.
			s.head[row] = q
			s.status[q] = basic
			s.unbar()
			if err := s.refactor(); err != nil {
				return err
			}
			continue
		}
		s.reduce(q, leave, row)
		exact = false
		s.head[row] = q
		s.status[q] = basic
		if err := s.pivoted(row); err != nil {
			return err
		}
	}
}

// expand widens the finite bounds of each basic structural variable not yet
// widened by a small random amount, and reports whether there was one. Basic
// variables at a bound then have room to move, which turns degenerate primal
// pivots into short steps (Harris and Forrest's bound perturbation, as in
// Huangfu and Hall, "Parallelizing the dual revised simplex method", 2018).
func (s *bounded) expand() bool {
	if s.expanded == nil {
		s.expanded = make([]bool, s.n)
		s.bounds = [2][]float64{append([]float64(nil), s.lower[:s.n]...), append([]float64(nil), s.upper[:s.n]...)}
		if s.seed == 0 {
			s.seed = 0x9e3779b97f4a7c15
		}
	}
	any := false
	for _, j := range s.head {
		if j >= s.n || s.expanded[j] || s.lower[j] == s.upper[j] {
			continue
		}
		s.seed ^= s.seed << 13
		s.seed ^= s.seed >> 7
		s.seed ^= s.seed << 17
		e := boundShift * (0.5 + 0.5*float64(s.seed>>11)/(1<<53))
		if !math.IsInf(s.lower[j], -1) {
			s.lower[j] -= e * (1 + math.Abs(s.lower[j]))
		}
		if !math.IsInf(s.upper[j], 1) {
			s.upper[j] += e * (1 + math.Abs(s.upper[j]))
		}
		s.expanded[j], any = true, true
	}
	return any
}

// unexpand restores the bounds that expand widened and moves nonbasic
// variables back onto them. With place, it recomputes the basic values,
// which may then lie outside their bounds by as much as the widening; the
// dual simplex method removes that.
func (s *bounded) unexpand(place bool) {
	if s.expanded == nil {
		return
	}
	for j, e := range s.expanded {
		if !e {
			continue
		}
		s.lower[j], s.upper[j] = s.bounds[0][j], s.bounds[1][j]
		switch s.status[j] {
		case atLower:
			s.x[j] = s.lower[j]
		case atUpper:
			s.x[j] = s.upper[j]
		}
	}
	s.expanded = nil
	s.priced = false
	if place {
		s.place()
	}
}

// artificialsClear reports whether every basic artificial variable is
// within the tolerance of zero.
func (s *bounded) artificialsClear() bool {
	for _, j := range s.head {
		if j >= s.n && s.x[j] > s.tol {
			return false
		}
	}
	return true
}

// enter returns the entering variable and its direction (+1 increase, -1
// decrease) by the reduced costs in d, or -1 if none prices out: the first
// under Bland's rule, and otherwise the one with the largest reduced cost
// against its reference weight.
func (s *bounded) enter() (q, dir int) {
	best := 0.0
	q = -1
	for j := range s.total {
		way := s.way(j)
		if way == 0 {
			continue
		}
		if s.bland {
			return j, way
		}
		if d := s.d[j]; d*d > best*s.devex[j] {
			best, q, dir = d*d/s.devex[j], j, way
		}
	}
	return q, dir
}

// A phase-one price below the optimality tolerance can still remove
// the entire infeasibility through an open column. Ignore cancellation
// at the scale of the products forming that price.
func (s *bounded) openImprovement() (q, dir int) {
	q = -1
	best := 0.
	for j := range s.n {
		d := s.d[j]
		if s.status[j] == basic || !(math.Abs(d) > best) {
			continue
		}
		way := 1
		if d > 0 {
			way = -1
		}
		if way > 0 && !math.IsInf(s.upper[j], 1) || way < 0 && !math.IsInf(s.lower[j], -1) {
			continue
		}
		sum := 0.
		for k := s.start[j]; k < s.start[j+1]; k++ {
			sum += math.Abs(s.y[s.index[k]] * s.value[k])
		}
		if math.Abs(d) > roundTol*sum || math.Abs(d+s.precisePrice(j, s.y)) <= 1e-6*math.Abs(d) {
			q, dir, best = j, way, math.Abs(d)
		}
	}
	return q, dir
}

// way returns the direction in which nonbasic j prices out by its reduced
// cost in d, or 0 if it does not.
func (s *bounded) way(j int) int {
	st := s.status[j]
	if st == basic || s.lower[j] == s.upper[j] {
		return 0
	}
	switch d, tol := s.d[j], s.dtol[j]; {
	case d < -tol && (st == atLower || st == atZero):
		return 1
	case d > tol && (st == atUpper || st == atZero):
		return -1
	}
	return 0
}

// exchange updates the reduced costs for the pivot in which nonbasic q
// replaces leave, the basic variable of the row whose pivot row is in arow,
// and returns the step of the multipliers along rho.
func (s *bounded) exchange(q, leave int) float64 {
	step := s.d[q] / s.arow[q]
	for j := range s.total {
		if s.status[j] == basic || s.lower[j] == s.upper[j] {
			continue
		}
		if a := s.arow[j]; a != 0 {
			s.d[j] -= step * a
		}
	}
	s.d[q], s.d[leave] = 0, -step
	return step
}

// reduce updates the reduced costs, the multipliers and the reference
// weights for the primal pivot in which q replaces leave, the basic
// variable of row.
func (s *bounded) reduce(q, leave, row int) {
	s.pivotRow(row)
	step := s.exchange(q, leave)
	for i, v := range s.rho {
		s.y[i] += step * v
	}
	s.d[leave], s.dtol[leave] = s.reducedCost(leave)
	pivot, wq := s.arow[q], s.devex[q]
	for j := range s.total {
		if s.status[j] == basic || s.lower[j] == s.upper[j] {
			continue
		}
		if w := s.arow[j] / pivot; w*w*wq > s.devex[j] {
			s.devex[j] = w * w * wq
		}
	}
	s.devex[leave] = math.Max(wq/(pivot*pivot), 1)
	if s.devex[leave] > devexReset {
		for j := range s.devex {
			s.devex[j] = 1
		}
	}
}

// descends reports whether moving nonbasic q in direction dir from the
// current point, with alpha solving B alpha = a_q, is a ray of the problem
// along which the cost falls. With the costs of the first phase it never
// is, since that phase is bounded below by zero.
func (s *bounded) descends(q, dir int) bool {
	for i := range s.m {
		if s.cost[s.n+i] != 0 {
			return false
		}
	}
	if !s.within(s.tol) || s.residual() != nil {
		return false
	}
	s.ftran(q) // residual used alpha
	d := make([]float64, s.total)
	d[q] = float64(dir)
	for i, a := range s.alpha {
		d[s.head[i]] = -float64(dir) * a
	}
	return s.recedes(d)
}

// blocker returns the row whose basic variable first reaches a bound as the
// entering variable moves in direction dir, and the step to it. When a
// variable has almost no room, even a pivot at rounding level may stop
// the step if the direction fails the row checks without it.
func (s *bounded) blocker(q, dir int) (float64, int) {
	theta, row := math.Inf(1), -1
	for i, a := range s.alpha {
		if a == 0 {
			continue
		}
		j := s.head[i]
		room := s.upper[j] - s.x[j]
		if float64(dir)*a > 0 {
			room = s.x[j] - s.lower[j]
		}
		if t := math.Max(room, 0) / math.Abs(a); t < theta {
			if math.Abs(a) <= pivotTol && s.fresh && !s.realPivot(q, i) {
				continue
			}
			theta, row = t, i
		}
	}
	return theta, row
}

// A nonzero move out of a bound stops immediately, however small it is
// against the tolerance on the point.
func (s *bounded) blocksRay(v, room, big float64) bool {
	return room <= 0 || math.Abs(v) > big*(pivotTol*(room+s.tol))
}

// Check a tiny pivot by solving from the other side. A small
// product can be genuine even below the absolute pivot tolerance.
func (s *bounded) realPivot(q, row int) bool {
	rho := s.rho
	clear(rho)
	rho[row] = 1
	s.lu.btran(rho)
	return s.rowConfirms(q, s.alpha[row])
}

// An addition error can be the entire movement of a constrained variable.
// Accumulate the errors of both the rounded product t=a*b and the sum.
func sumProduct(sum, lo, a, b, t float64) (float64, float64) {
	v := sum + t
	u := v - sum
	return v, lo + (((sum - (v - u)) + (t - u)) + math.FMA(a, b, -t))
}

func (s *bounded) precisePrice(j int, y []float64) float64 {
	sum, lo := 0., 0.
	for k := s.start[j]; k < s.start[j+1]; k++ {
		a, b := s.value[k], y[s.index[k]]
		sum, lo = sumProduct(sum, lo, a, b, float64(a*b))
	}
	return sum + lo
}

// A price can cancel beyond even the compensated dot product. At
// that point verify the stored coefficients before dropping a column.
// The caller has checked that every product has finite magnitude.
func (s *bounded) exactPrice(j int, y []float64) (float64, bool) {
	var sum, a, b big.Rat
	for k := s.start[j]; k < s.start[j+1]; k++ {
		a.SetFloat64(s.value[k])
		b.SetFloat64(y[s.index[k]])
		sum.Add(&sum, a.Mul(&a, &b))
	}
	v, _ := sum.Float64()
	return v, v != 0 || sum.Sign() == 0
}

func (s *bounded) rowConfirms(q int, a float64) bool {
	z, size := 0.0, 0.0
	for k := s.start[q]; k < s.start[q+1]; k++ {
		v := s.rho[s.index[k]] * s.value[k]
		z += v
		size += math.Abs(v)
	}
	if math.Abs(z) <= roundTol*size {
		z = s.precisePrice(q, s.rho)
	}
	return z != 0 && math.Abs(z-a) <= 1e-6*math.Abs(a)
}

func (s *bounded) unbar() {
	for _, i := range s.bars {
		s.barred[i] = false
	}
	s.bars = s.bars[:0]
}

// pivoted records that alpha replaced the basis column of row.
func (s *bounded) pivoted(row int) error {
	s.unbar()
	s.fresh = false
	if s.lu.update(row, s.alpha) {
		return s.refactor()
	}
	return nil
}

// refactor factorizes the current basis and recomputes basic values from
// the nonbasic ones to remove accumulated drift.
func (s *bounded) refactor() error {
	s.priced = false
	if err := s.lu.factorize(&s.columns, s.head); err != nil {
		return err
	}
	s.fresh = true
	s.place()
	return nil
}

// place recomputes the basic values from the nonbasic ones.
func (s *bounded) place() {
	if s.m == 0 {
		return
	}
	r := s.work
	copy(r, s.b)
	for j := range s.total {
		if s.status[j] != basic && s.x[j] != 0 {
			for k := s.start[j]; k < s.start[j+1]; k++ {
				r[s.index[k]] -= s.value[k] * s.x[j]
			}
		}
	}
	s.lu.ftran(r)
	for i, j := range s.head {
		s.x[j] = r[i]
	}
}

// btran sets y to solve Bᵀy = c_B.
func (s *bounded) btran() {
	for i, j := range s.head {
		s.y[i] = s.cost[j]
	}
	s.lu.btran(s.y)
}

// ftran sets alpha to solve B alpha = a_q.
func (s *bounded) ftran(q int) {
	z := s.alpha
	clear(z)
	for k := s.start[q]; k < s.start[q+1]; k++ {
		z[s.index[k]] = s.value[k]
	}
	s.lu.ftran(z)
}

// reprice sets y to the multipliers of the phase costs, and d and dtol to
// the reduced cost of each nonbasic variable that is not fixed and the
// tolerance for its sign. They stay valid, through the updates of each
// pivot, until the costs, the bounds that fix a variable or the
// factorization change, or y is used as work space.
func (s *bounded) reprice() {
	s.btran()
	for j := range s.total {
		if s.status[j] == basic || s.lower[j] == s.upper[j] {
			continue
		}
		s.d[j], s.dtol[j] = s.reducedCost(j)
	}
	s.priced = true
}

// pivotRow sets arow to row r of B⁻¹[A | artificials] and rho to row r of
// B⁻¹. The entries of basic and of fixed variables are not meaningful.
//
// A sparse rho is multiplied by the rows of A, which costs their nonzeros
// rather than all of A's. Both orders add the terms of an entry by
// increasing row when the columns are stored that way, so they agree to the
// last bit.
func (s *bounded) pivotRow(r int) {
	rho := s.rho
	clear(rho)
	rho[r] = 1
	s.lu.btran(rho)
	nz := 0
	for _, v := range rho {
		if v != 0 {
			nz++
		}
	}
	if float64(nz) > rowDensity*float64(s.m) {
		// Amortize packing over repeated dense pivots. Short runs and
		// matrices with few nonzeros stay in column order.
		s.densePivots++
		if s.densePivots == 16 && s.m >= 32 && s.n >= 128 && s.start[s.n]/s.n >= s.m/5 {
			s.panel = s.packRows()
		}
		if s.panel != nil && s.panel.product(s) {
			return
		}
		for j := range s.total {
			if s.status[j] == basic || s.lower[j] == s.upper[j] {
				continue
			}
			s.arow[j] = s.columnDot(j)
		}
		return
	}
	if s.byRow == nil {
		s.byRow = s.transpose()
	}
	rows := s.byRow
	clear(s.arow[:s.n])
	for i, v := range rho {
		if v == 0 {
			s.arow[s.n+i] = 0
			continue
		}
		index := rows.index[rows.start[i]:rows.start[i+1]]
		value := rows.value[rows.start[i]:rows.start[i+1]]
		for k, j := range index {
			s.arow[j] += v * value[k]
		}
		s.arow[s.n+i] = v * s.value[s.start[s.n+i]]
	}
}

func (s *bounded) columnDot(j int) float64 {
	rho := s.rho
	index := s.index[s.start[j]:s.start[j+1]]
	value := s.value[s.start[j]:s.start[j+1]]
	a := 0.0
	for k, i := range index {
		a += rho[i] * value[k]
	}
	return a
}

// transpose returns the n columns of A stored by rows.
func (s *bounded) transpose() *columns {
	nnz := s.start[s.n]
	t := &columns{start: make([]int, s.m+1), index: make([]int, nnz), value: make([]float64, nnz)}
	for _, i := range s.index[:nnz] {
		t.start[i+1]++
	}
	for i := range s.m {
		t.start[i+1] += t.start[i]
	}
	next := append([]int(nil), t.start[:s.m]...)
	for j := range s.n {
		for k := s.start[j]; k < s.start[j+1]; k++ {
			at := next[s.index[k]]
			next[s.index[k]]++
			t.index[at], t.value[at] = j, s.value[k]
		}
	}
	return t
}

// ratio returns the step length, the leaving row, and whether the entering
// variable instead moves to its opposite bound.
func (s *bounded) ratio(q, dir int) (float64, int, bool) {
	limit := func(i int, slack float64) float64 {
		delta := -float64(dir) * s.alpha[i]
		j := s.head[i]
		switch {
		case delta < 0 && !math.IsInf(s.lower[j], -1):
			return (s.x[j] - s.lower[j] + slack) / -delta
		case delta > 0 && !math.IsInf(s.upper[j], 1):
			return (s.upper[j] - s.x[j] + slack) / delta
		}
		return math.Inf(1)
	}
	// Harris pass 1: the largest step with bounds relaxed by tol.
	// Only rows with a nonzero pivot entry can limit the step.
	relaxed, tiny := math.Inf(1), math.Inf(1)
	s.rows = s.rows[:0]
	for i, a := range s.alpha {
		if math.Abs(a) <= pivotTol {
			if a != 0 {
				tiny = math.Min(tiny, limit(i, s.tol))
			}
			continue
		}
		s.rows = append(s.rows, i)
		relaxed = math.Min(relaxed, limit(i, s.tol))
	}
	flip := s.upper[q] - s.lower[q]
	if math.IsInf(flip, 1) && math.IsInf(relaxed, 1) {
		return relaxed, -1, false
	}
	if flip <= relaxed {
		if tiny < flip {
			if theta, row := s.blocker(q, dir); row >= 0 && theta < flip {
				return theta, row, false
			}
		}
		return flip, -1, true
	}
	if math.IsInf(relaxed, 1) {
		return relaxed, -1, false
	}
	// Pass 2: among rows within that step, the largest pivot; Bland's rule
	// takes the smallest variable index instead, among pivots that are not
	// small against the largest.
	row, size := -1, 0.0
	for _, i := range s.rows {
		if limit(i, 0) > relaxed {
			continue
		}
		if a := math.Abs(s.alpha[i]); a > size {
			row, size = i, a
		}
	}
	if s.bland && row >= 0 {
		for _, i := range s.rows {
			if s.head[i] < s.head[row] && math.Abs(s.alpha[i]) >= blandPivot*size && limit(i, 0) <= relaxed {
				row = i
			}
		}
	}
	if row < 0 {
		return math.Inf(1), -1, false
	}
	theta := math.Max(limit(row, 0), 0)
	if tiny < theta {
		if t, i := s.blocker(q, dir); i >= 0 && t < theta {
			return t, i, false
		}
	}
	return theta, row, false
}
