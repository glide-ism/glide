"""Bed-slope metric terms of the sliding law (BED METRIC, glide/cuda/common.cu).

The drag is the gradient of one discrete dissipation potential integrated over
the bed, with the full sliding speed:

    Phi = sum_cells J beta xi^p Psi(S),     Psi' = K / 2
    S   = |u_b|^2 + w_b^2 + u_reg,          w_b = u_b . grad(bed)
    J   = sqrt(1 + |grad(bed)|^2)

Checks, each isolating the drag as r(beta) - r(beta = 0) (every other term of
the residual is independent of beta):

  1. plane bed, uniform sliding: the drag is the continuum traction
     -J beta K(S) (u + w grad(bed)), with the slopes taken from the driving
     stress so the sign convention of y is not assumed here;
  2. the metric fields against a float64 centred difference of the bed, and
     sliding.metric = 0 against the flat-bed fields;
  3. rough bed, random velocities: the drag against a float64 reference of
     the discrete form;
  4. the drag Jacobian (JVP) against a float64 finite difference of that
     reference, and its symmetry;
  5. <vjp, dx> = <jvp, lambda> for the whole operator;
  6. the beta gradient against the (exactly linear) beta dependence of the
     residual;
  7. coarse levels hold the restricted fields (block means), which stay
     positive semi-definite.
"""
import cupy as cp
import numpy as np

from glide.grid import Grid
from glide.multigrid import Multigrid

rs = np.random.RandomState(0)
dt = cp.float32(1.0)
rho_i, g = 917.0, 9.81
B0 = (1e-16 ** -(1. / 3)) / (rho_i * g)


def rnd(shape, scale=1.0):
    return cp.asarray((scale * rs.randn(*shape)).astype(np.float32))


def rel(a, b):
    a = np.asarray(a, dtype=np.float64); b = np.asarray(b, dtype=np.float64)
    return float(np.abs(a - b).max() / max(np.abs(b).max(), 1e-300))


def K_ref(S, m, u0, b):
    K = S ** ((m - 1.0) / 2.0)
    if u0 > 0.0 and b != 0.0:
        K = K * (u0 / (np.sqrt(S) + u0)) ** b
    return K


def metric_ref(bed, dx):
    """float64 J, hxx, hxy, hyy: centred differences (one-sided on the domain
    edge); y increases with decreasing row index."""
    bed = np.asarray(bed, dtype=np.float64)
    bx = np.empty_like(bed); by = np.empty_like(bed)
    bx[:, 1:-1] = (bed[:, 2:] - bed[:, :-2]) / (2 * dx)
    bx[:, 0] = (bed[:, 1] - bed[:, 0]) / dx
    bx[:, -1] = (bed[:, -1] - bed[:, -2]) / dx
    by[1:-1, :] = (bed[:-2, :] - bed[2:, :]) / (2 * dx)
    by[0, :] = (bed[0, :] - bed[1, :]) / dx
    by[-1, :] = (bed[-2, :] - bed[-1, :]) / dx
    return np.sqrt(1 + bx**2 + by**2), bx * bx, bx * by, by * by


def drag_ref(ub, vb, met, beta_eff, m, u_reg, u0, b):
    """float64 drag rows (water_drag excluded) on the interior facets."""
    J, hxx, hxy, hyy = met
    uw, ue = ub[:, :-1], ub[:, 1:]
    vn, vs = vb[:-1, :], vb[1:, :]
    ubar, vbar = 0.5 * (uw + ue), 0.5 * (vn + vs)
    tx = hxx * ubar + hxy * vbar
    ty = hxy * ubar + hyy * vbar
    S = 0.5 * (uw**2 + ue**2 + vn**2 + vs**2) + tx * ubar + ty * vbar + u_reg
    k = J * beta_eff * K_ref(S, m, u0, b)
    ru = -0.5 * (k[:, :-1] * (ub[:, 1:-1] + tx[:, :-1]) + k[:, 1:] * (ub[:, 1:-1] + tx[:, 1:]))
    rv = -0.5 * (k[:-1, :] * (vb[1:-1, :] + ty[:-1, :]) + k[1:, :] * (vb[1:-1, :] + ty[1:, :]))
    return ru, rv


def set_state(grid, bed, thk, depth, beta, B):
    grid.geometry.bed.set(bed)
    grid.geometry.depth.set(depth)
    grid.rheology.B.set(B)
    grid.sliding.beta.set(beta)
    grid.state.H.set(thk)
    grid.state.H_prev.set(thk)
    grid.forward_operators.set_rhs(dt)


def residual(grid, beta=None):
    """Residual rows as float64 numpy; beta overrides the grid's for this call."""
    fo = grid.forward_operators
    keep = grid.sliding.beta.data.copy()
    if beta is not None:
        grid.sliding.beta.data[:, :] = beta
    fo.compute_residual(dt)
    grid.sliding.beta.data[:, :] = keep
    return [cp.asnumpy(getattr(fo, 'r_' + k)).astype(np.float64) for k in ('u', 'v', 'ud', 'vd')]


def jvp(grid, beta=None):
    fo = grid.forward_operators
    keep = grid.sliding.beta.data.copy()
    if beta is not None:
        grid.sliding.beta.data[:, :] = beta
    fo.compute_jvp(dt)
    grid.sliding.beta.data[:, :] = keep
    return [cp.asnumpy(getattr(fo, 'jvp_' + k)).astype(np.float64) for k in ('u', 'v', 'ud', 'vd')]


# ------------------------------------------------------------------ 1. plane
ny, nx, dx = 48, 64, 500.0
jj, ii = cp.meshgrid(cp.arange(nx, dtype=cp.float32), cp.arange(ny, dtype=cp.float32))
a_in, c_in = 0.25, -0.15
Hc = 1000.0
bed = (5000.0 + a_in * dx * jj + c_in * dx * ii).astype(cp.float32)
thk = cp.full((ny, nx), Hc, dtype=cp.float32)
U, V = 40.0, -25.0
zero = cp.zeros((ny, nx), dtype=cp.float32)

for m, u0, b in ((1.0, 0.0, 0.0), (1.0 / 3.0, 0.0, 0.0), (1.0 / 3.0, 60.0, 1.0 / 3.0)):
    grid = Grid(ny, nx, dx)
    beta = cp.full((ny, nx), 0.3, dtype=cp.float32)
    set_state(grid, bed, thk, -bed, beta, cp.full((ny, nx), B0, dtype=cp.float32))
    grid.sliding.m.set(m); grid.sliding.u0.set(u0); grid.sliding.b.set(b)
    u_reg = float(grid.sliding.u_reg.value)

    # slopes as the DRIVING STRESS sees them: at rest, without drag, the
    # momentum rows are -H dS/dx, -H dS/dy
    r0 = residual(grid, beta=zero)
    a = float(-r0[0][ny // 2, nx // 2] / Hc)
    c = float(-r0[1][ny // 2, nx // 2] / Hc)
    assert abs(a - a_in) < 1e-4 and abs(abs(c) - abs(c_in)) < 1e-4, (a, c)

    grid.state.u.data[:, :] = U
    grid.state.v.data[:, :] = V
    r1, r0 = residual(grid), residual(grid, beta=zero)
    w = a * U + c * V
    S = U * U + V * V + w * w + u_reg
    Jf = np.sqrt(1 + a * a + c * c)
    tau = Jf * 0.3 * K_ref(S, m, u0, b)
    inner = (slice(4, -4), slice(4, -4))
    eu = rel((r1[0] - r0[0])[inner], -tau * (U + w * a))
    ev = rel((r1[1] - r0[1])[inner], -tau * (V + w * c))
    eud = rel((r1[2] - r0[2])[inner], tau * (U + w * a))
    evd = rel((r1[3] - r0[3])[inner], tau * (V + w * c))
    print(f"1. plane bed  m={m:.3f} u0={u0:5.1f} b={b:.3f}: slopes ({a:+.4f},{c:+.4f}), "
          f"w_b={w:+.2f}, J={Jf:.4f}; rel err u {eu:.1e}, v {ev:.1e}, ud {eud:.1e}, vd {evd:.1e}")
    # the u/v rows carry the driving stress (~H * slope = 250), so their beta
    # difference keeps ~1e-5; the ud/vd rows hold the drag alone
    assert max(eu, ev) < 1e-4 and max(eud, evd) < 5e-6
    assert w * (a * (r1[0] - r0[0])[inner].mean() + c * (r1[1] - r0[1])[inner].mean()) < 0   # drag opposes the climb

    # and the switch: off is the horizontal-only law
    grid.sliding.metric.set(0.0)
    r1, r0 = residual(grid), residual(grid, beta=zero)
    tau0 = 0.3 * K_ref(U * U + V * V + u_reg, m, u0, b)
    assert rel((r1[2] - r0[2])[inner], tau0 * U) < 5e-6
    assert rel((r1[3] - r0[3])[inner], tau0 * V) < 5e-6
    assert float(cp.abs(grid.state.met_J.data - 1).max()) == 0.0
    assert all(float(cp.abs(getattr(grid.state, n).data).max()) == 0.0 for n in ('met_xx', 'met_xy', 'met_yy'))

# 1b. thermal model: the frictional heat is the work of that drag on u_b,
#     per unit horizontal area (same plane, last sliding law of the loop)
from glide.model import ThermalModel
grid.sliding.metric.set(1.0)
r1, r0 = residual(grid), residual(grid, beta=zero)
# the ud/vd rows hold -tau, so -tau . u_b is their beta difference dotted with u_b
power = (r1[2] - r0[2])[inner].mean() * U + (r1[3] - r0[3])[inner].mean() * V
tm = ThermalModel(grid)
tm.ops.broadcast_velocity()
tm.ops.enthalpy_velocity.u3d /= cp.float32(tm.SEC_PER_YR)
tm.ops.enthalpy_velocity.v3d /= cp.float32(tm.SEC_PER_YR)
tm._compute_frictional_heating()
q = cp.asnumpy(tm.ops.enthalpy_forcing.Q_fh).astype(np.float64)[inner] / (tm.rho_i * tm.g / tm.SEC_PER_YR)
q_ref = Jf * 0.3 * K_ref(S, m, u0, b) * (S - u_reg)
print(f"1b. frictional heat (head units): {q.mean():.5f}, J beta K S = {q_ref:.5f}, "
      f"drag power -tau.u_b = {power:.5f}; rel {rel(q, q_ref):.1e}, {abs(power - q_ref) / q_ref:.1e}")
assert rel(q, q_ref) < 1e-5 and abs(power - q_ref) / q_ref < 1e-5

# ------------------------------------------------------------- rough bed
ny, nx, dx = 96, 128, 500.0
x = cp.arange(nx, dtype=cp.float32) * dx
y = cp.arange(ny, dtype=cp.float32) * dx
X, Y = cp.meshgrid(x, y)
bed = (250.0 * cp.sin(2 * cp.pi * X / 4000.0) * cp.cos(2 * cp.pi * Y / 6000.0)
       + 120.0 * cp.sin(2 * cp.pi * (X + 2 * Y) / 9000.0) - 0.02 * X + 600.0).astype(cp.float32)
srf = cp.full((ny, nx), 2000.0, dtype=cp.float32)      # flat surface: no driving stress
thk = srf - bed
# marine on the right third (partial flotation), terrestrial elsewhere
depth = cp.where(X > 0.66 * float(x[-1]), 0.8 * 0.917 * thk, -bed).astype(cp.float32)
beta = ((1000 * cp.sin(2 * cp.pi * X / 20000.0) * cp.sin(2 * cp.pi * Y / 20000.0) + 1500)
        / (rho_i * g)).astype(cp.float32)
zero = cp.zeros((ny, nx), dtype=cp.float32)
m, u0, b, p = 1.0 / 3.0, 50.0, 0.25, 1.0

grid = Grid(ny, nx, dx)
# the drag is isolated as a beta difference of the residual; without the zeta-metric
# stresses (tests/zeta_metric_test.py) less of the viscous part has to cancel in fp32
grid.rheology.zeta_metric.set(0.0)
# a soft rheology leaves the residual drag-dominated, so the beta difference
# keeps its digits
set_state(grid, bed, thk, depth, beta, cp.full((ny, nx), 1e-4 * B0, dtype=cp.float32))
grid.sliding.m.set(m); grid.sliding.u0.set(u0); grid.sliding.b.set(b)
u_reg = float(grid.sliding.u_reg.value)
grid.state.u.data[:, :] = 30.0 + rnd((ny, nx + 1), 10.0)
grid.state.v.data[:, :] = -12.0 + rnd((ny + 1, nx), 10.0)
grid.state.ud.data[:, :] = rnd((ny, nx + 1), 3.0)
grid.state.vd.data[:, :] = rnd((ny + 1, nx), 3.0)

r1, r0 = residual(grid), residual(grid, beta=zero)

# 2. metric fields
met = metric_ref(cp.asnumpy(bed), dx)
errs = [rel(cp.asnumpy(getattr(grid.state, n).data), ref)
        for n, ref in zip(('met_J', 'met_xx', 'met_xy', 'met_yy'), met)]
print(f"2. metric fields vs float64: J {errs[0]:.1e}, hxx {errs[1]:.1e}, hxy {errs[2]:.1e}, hyy {errs[3]:.1e}"
      f"   (max slope {np.sqrt(met[1] + met[3]).max():.2f}, max J {met[0].max():.3f})")
assert max(errs) < 2e-4      # fp32 difference of ~1e3 m elevations over 2 dx

# 3. drag residual
ub = cp.asnumpy(grid.state.u.data - grid.state.ud.data).astype(np.float64)
vb = cp.asnumpy(grid.state.v.data - grid.state.vd.data).astype(np.float64)
xi = cp.asnumpy(grid.state.xi.data).astype(np.float64)
beta_eff = cp.asnumpy(beta).astype(np.float64) * np.where(xi > 0, xi ** p, 0.0)
assert 0.0 < (xi < 1).mean() < 1.0
ru, rv = drag_ref(ub, vb, met, beta_eff, m, u_reg, u0, b)
flat = (np.ones_like(met[0]), 0 * met[1], 0 * met[1], 0 * met[1])
ru_f, rv_f = drag_ref(ub, vb, flat, beta_eff, m, u_reg, u0, b)
eu = rel((r1[0] - r0[0])[:, 1:-1], ru); ev = rel((r1[1] - r0[1])[1:-1, :], rv)
eud = rel((r1[2] - r0[2])[:, 1:-1], -ru); evd = rel((r1[3] - r0[3])[1:-1, :], -rv)
print(f"3. drag vs float64 reference: u {eu:.1e}, v {ev:.1e}, ud {eud:.1e}, vd {evd:.1e}"
      f"   (metric changes the drag by up to {rel(ru, ru_f):.2f} of its max)")
assert max(eu, ev, eud, evd) < 2e-4

# 4. drag Jacobian: JVP vs float64 FD of the reference, and symmetry
fo = grid.forward_operators
def interior(a, axis):
    a = a.copy()
    if axis == 1: a[:, 0] = 0; a[:, -1] = 0
    else: a[0, :] = 0; a[-1, :] = 0
    return a
dirs = []
for _ in range(2):
    dirs.append((interior(rnd((ny, nx + 1)), 1), interior(rnd((ny + 1, nx)), 0),
                 interior(rnd((ny, nx + 1)), 1), interior(rnd((ny + 1, nx)), 0)))
Jd = []
for du, dv, dud, dvd in dirs:
    fo.var_u[:, :] = du; fo.var_v[:, :] = dv; fo.var_ud[:, :] = dud; fo.var_vd[:, :] = dvd
    fo.var_H[:, :] = 0.0
    j1, j0 = jvp(grid), jvp(grid, beta=zero)
    Jd.append([a_ - b_ for a_, b_ in zip(j1, j0)])
du, dv, dud, dvd = [cp.asnumpy(d).astype(np.float64) for d in dirs[0]]
eps = 1e-4
rp = drag_ref(ub + eps * (du - dud), vb + eps * (dv - dvd), met, beta_eff, m, u_reg, u0, b)
rm = drag_ref(ub - eps * (du - dud), vb - eps * (dv - dvd), met, beta_eff, m, u_reg, u0, b)
fd_u, fd_v = (rp[0] - rm[0]) / (2 * eps), (rp[1] - rm[1]) / (2 * eps)
eu = rel(Jd[0][0][:, 1:-1], fd_u); ev = rel(Jd[0][1][1:-1, :], fd_v)
eud = rel(Jd[0][2][:, 1:-1], -fd_u); evd = rel(Jd[0][3][1:-1, :], -fd_v)
print(f"4. drag JVP vs float64 FD: u {eu:.1e}, v {ev:.1e}, ud {eud:.1e}, vd {evd:.1e}")
assert max(eu, ev, eud, evd) < 5e-4
dot = lambda A, d: sum(float((A[k] * cp.asnumpy(d[k]).astype(np.float64)).sum()) for k in range(4))
s01, s10 = dot(Jd[0], dirs[1]), dot(Jd[1], dirs[0])
print(f"   drag block symmetry: <J x, y> = {s01:.6f}, <x, J y> = {s10:.6f}, rel {abs(s01 - s10) / abs(s01):.1e}")
assert abs(s01 - s10) / abs(s01) < 1e-4

# 5. adjoint: the drag's transpose, isolated as vjp(beta) - vjp(0) against
#    jvp(beta) - jvp(0), over all velocity columns and rows
ao = grid.adjoint_operators
f64 = lambda a: cp.asnumpy(a).astype(np.float64)
vel = ('u', 'v', 'ud', 'vd')
shapes = dict(u=(ny, nx + 1), v=(ny + 1, nx), ud=(ny, nx + 1), vd=(ny + 1, nx), H=(ny, nx))
for k in vel + ('H',):
    getattr(fo, 'var_' + k)[:, :] = rnd(shapes[k])
    getattr(grid.adjoint, 'lambda_' + k).data[:, :] = rnd(shapes[k])

def vjp(beta_=None):
    keep = grid.sliding.beta.data.copy()
    if beta_ is not None:
        grid.sliding.beta.data[:, :] = beta_
    ao.compute_vjp(dt)
    grid.sliding.beta.data[:, :] = keep
    return [f64(getattr(ao, 'vjp_' + k)) for k in vel]

dj = [a_ - b_ for a_, b_ in zip(jvp(grid), jvp(grid, beta=zero))]
dv_ = [a_ - b_ for a_, b_ in zip(vjp(), vjp(zero))]
t1 = sum(float((dv_[n] * f64(getattr(fo, 'var_' + k))).sum()) for n, k in enumerate(vel))
t2 = sum(float((dj[n] * f64(getattr(grid.adjoint, 'lambda_' + k).data)).sum()) for n, k in enumerate(vel))
print(f"5. drag adjoint: <vjp, dx> = {t1:.6f}, <jvp, lambda> = {t2:.6f}, rel {abs(t1 - t2) / abs(t2):.1e}")
assert abs(t1 - t2) / abs(t2) < 1e-5

# 6. beta gradient: the residual is linear in beta, so
#    <lambda, r(beta + d) - r(beta)> = <grad_beta, d> exactly.
#    Checked over all cells, and again over the last row and column alone,
#    whose inner-facet contribution was once dropped by an off-by-one guard.
#    lambda along the sliding direction makes the sum sign-definite (no
#    cancellation); lambda_ud = -0.3 lambda_u exercises the (1,-1) row weights.
ub_c = grid.state.u.data - grid.state.ud.data
vb_c = grid.state.v.data - grid.state.vd.data
for k, axis, val in (('u', 1, ub_c), ('ud', 1, -0.3 * ub_c), ('v', 0, vb_c), ('vd', 0, -0.3 * vb_c)):
    getattr(grid.adjoint, 'lambda_' + k).data[:, :] = interior(val, axis)
ao.compute_gradient_beta()
grad = f64(grid.sliding.beta.grad)
lam = [f64(getattr(grid.adjoint, 'lambda_' + k).data) for k in ('u', 'v', 'ud', 'vd')]
def beta_dir(edge_only):
    d = rs.rand(ny, nx)
    if edge_only:
        d[:-1, :-1] = 0
    return d
for label, edge_only in (('all cells', False), ('last row/column only', True)):
    d = beta_dir(edge_only)
    ra = residual(grid, beta=beta + cp.asarray(0.5 * d, dtype=cp.float32) * beta)
    rb = residual(grid, beta=beta - cp.asarray(0.5 * d, dtype=cp.float32) * beta)
    lhs = sum(float((lam[k] * (ra[k] - rb[k])).sum()) for k in range(4))
    rhs = float((grad * d * f64(beta)).sum())
    print(f"6. beta gradient, {label}: <lambda, dr> = {lhs:.5f}, <grad, dbeta> = {rhs:.5f}, "
          f"rel {abs(lhs - rhs) / abs(lhs):.1e}")
    assert abs(lhs - rhs) / abs(lhs) < 1e-5

# 7. coarse levels: restricted, not recomputed
mg = Multigrid(3, ny=ny, nx=nx, dx=dx)
mg.geometry.bed.set(bed)
mg.levels[0].forward_operators.compute_metric()
for n in ('met_J', 'met_xx', 'met_xy', 'met_yy'):
    getattr(mg.state, n).restrict_down(0)
names = ('met_J', 'met_xx', 'met_xy', 'met_yy')
block = lambda a: a.reshape(a.shape[0] // 2, 2, a.shape[1] // 2, 2).mean(axis=(1, 3))
worst = 0.0
for l in (1, 2):
    fine = [f64(getattr(mg.levels[l - 1].state, n).data) for n in names]
    coarse = [f64(getattr(mg.levels[l].state, n).data) for n in names]
    worst = max(worst, max(rel(c_, block(f_)) for c_, f_ in zip(coarse, fine)))
    assert (coarse[1] * coarse[3] - coarse[2] ** 2).min() > -1e-7 and coarse[1].min() >= 0 and coarse[3].min() >= 0
Jc = f64(mg.levels[2].state.met_J.data)
Jr = metric_ref(block(block(cp.asnumpy(bed).astype(np.float64))), 4 * dx)[0]
print(f"7. coarse fields vs block means: {worst:.1e}; level-2 mean J restricted {Jc.mean():.4f} "
      f"vs recomputed from the averaged bed {Jr.mean():.4f} (fine {met[0].mean():.4f})")
assert worst < 1e-5

print("metric_test: all checks passed")
