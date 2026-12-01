# E0 mathematical and numerical contract

All lengths are dimensionless. The original analytic max-CSG `AnalyticCSG` and
unchanged clamped Q1 maps/Newton solver are reused. The section field is
`f(u,v)=d0(Phi^{-1}(o+u*e_u+v*e_v))`, negative in material. The stored Plane
coefficients and input floats specify exact real numbers. The integer lattice
has N cells per axis and N+1 nodes; its exact coordinates are
`window_lo + (window_hi-window_lo)*(i,j)/N`. Coordinate construction is enclosed.
The primary window is [-1/8,9/8]^2 and z is the stored binary64 0.52.

## Global bound

Use infinity norm throughout. `Phi(X)=X+u(clamp(X))` for these four controls.
The nonlinear tent amplitudes are 1 and 2. On each structured Q1 cell each
derivative column is bilinear: its extrema lie in the convex hull of the four
other-coordinate corners. Exact Fraction differences of the original dyadic
displacement nodes bound every entry, including one-sided limits. Union these
entries over all cells before taking row sums. Recomputed exact q values must
equal 0, 7/32, 15/32, 15/16 for identity, affine, mild and strong respectively.
Clamping zeros exterior derivative columns and cannot increase the bound.
Continuity and the derivative bound imply global q-Lipschitz displacement.
Banach contraction on R^3 proves an inverse exists everywhere and
`||Phi^-1(y)-Phi^-1(z)||inf <= alpha ||y-z||inf`, alpha=1/(1-q).
The affine control uses its actual clamped extension, not a globally affine
substitute. Nontrivial affine-composition maps outside these controls are rejected.

The box faces have L=1; radius-minus-radial-distance has L=sqrt(2) in infinity
norm. Max preserves this constant. B=||[e_u,e_v]||inf converts plane infinity
norm to spatial infinity norm. Thus section L <= sqrt(2)*alpha*B.
No sampled Jacobian or determinant supplies a purported global certificate.

## Numerical uncertainty

Newton remains `engine.solve` from Exp07-A. For its returned stored Xhat,
independently enclose the exact residual `Phi(Xhat)-y` using `intervals.py`.
If its infinity-norm upper bound is R, the inverse error is <= R/(1-q).
An outward interval for d0(Xhat), expanded by L*R/(1-q), encloses f at the node.
This includes all inverse residual, target construction, and field arithmetic.
There is no data-tuned residual or sign threshold. Exceptions/nonfinite values
produce an unqualified node and UNKNOWN incident cells; failed batches are
bisected to isolate failures using the same solver. Do not count failed batch
work as successfully observed point iterations; exceptions have a separate counter.

The enclosure implementation assumes IEEE-754 round-to-nearest binary64 basic
operations and correctly rounded sqrt, gradual underflow, and no fast-math or
reassociation. Each primitive result is expanded with nextafter. This is a
conditional floating-point enclosure implementation, not a machine-verified
interval library. Finite exact-rational and independent Q1 tests audit the kernel;
they do not prove these platform assumptions universally. Unsupported maps,
arithmetic, or bounds must remain UNKNOWN, never borrow these constants.

## Tile exclusion

For a tile of plane widths (h_u,h_v), every location is within
`r=max(h_u,h_v)/2` in plane infinity norm of some corner. If **all four** node
interval lower endpoints exceed `L*alpha*B*r`, the entire tile is positive.
If all upper endpoints are below its negative, the entire tile is negative.
Inequalities are strict and the threshold is rounded upward. Otherwise refine.
An invalid corner forces refinement as UNKNOWN. At finest depth valid unresolved
tiles are ACTIVE, invalid ones UNKNOWN. Neither asserts a surface exists there.
All unresolved leaves have span=1 on the common finest lattice; pruned leaves
are also expanded to the finest cell status array for validation/export.

## Qualified global-to-local bound

Anchor at the first corner's Xhat. The entire inverse tile lies in its global
source box of radius `inverse_error + alpha_global*B*max(h_u,h_v)`.
Round box endpoints outward. Clamp this box and collect **all closed-overlap**
Q1 cells (including both one-sided cells on interfaces and exterior-clamp images).
Take the maximum exact whole-cell derivative row-sum bound over this cover.
The box is convex and contains all source points and their connecting segments;
therefore displacement is q_local-Lipschitz on it. The reverse triangle inequality
gives alpha_local=1/(1-q_local) between relevant source points. It is now valid
to use alpha_local in the same nearest-corner exclusion inequality. No estimate
from only the anchor's containing cell is used. The global bound supplies node
uncertainty even in this variant. Failed enclosure/cover qualification uses the
global tile bound; invalid nodes remain UNKNOWN. All tile bounds, source boxes,
cover counts and corner IDs are retained in `tiles.npz`.

## Gate and scope

Frozen `config.json` requires >=2x fewer unique node queries at 1024^2 for both
strong principal/strong small-hole cases, with justified bounds, no demonstrated
false exclusions and no unresolved inverse failures in those primary cases.
Compare both variants; report each gate separately. A GO for a qualified local
variant does not make global-only a GO. Supporting 512/2048 runs do not change
the primary threshold. Deliberately loose valid bounds and injected failures are
controls, not cases to hide. Query reduction is separate from wall time.

Dense-node agreement and independent forward boundary samples are finite
validation. A valid sign inequality excludes zero throughout a pruned tile,
but corner sampling and marching squares do not certify topology inside ACTIVE
tiles. Missed subpixel components remain possible there. No topology certificate,
GPU speedup, adaptive CUDA kernel, new inverse solver or Boolean method is claimed.
