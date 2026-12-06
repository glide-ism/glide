// =====================================================================
// COMMON UTILITIES: DualFloat, array access helpers, LU solvers
// =====================================================================

// Compile-time stress scheme switch. GLIDE_MOLHO=1 (default) compiles the
// full two-field model; GLIDE_MOLHO=0 (passed as -DGLIDE_MOLHO=0 when
// grid.stress_scheme == 'ssa') compiles out all deformational physics and
// shrinks the Vanka patch solves to the 5 live dofs. The runtime `ssa`
// kernel flag remains the semantic source of truth (see the constraint
// convention below); the SSA build is its specialization and must produce
// the same results as a MOLHO build running with ssa=true.
#ifndef GLIDE_MOLHO
#define GLIDE_MOLHO 1
#endif
struct DualFloat {
    float v; // Primal value
    float d; // Derivative/Perturbation component

    // Addition: (u + v, du + dv)
    __device__ __forceinline__ friend DualFloat operator+(DualFloat a, DualFloat b) {
        return {a.v + b.v, a.d + b.d};
    }

    // Subtraction: (u - v, du - dv)
    __device__ __forceinline__ friend DualFloat operator-(DualFloat a, DualFloat b) {
        return {a.v - b.v, a.d - b.d};
    }

    // Multiplication: (u * v, u * dv + v * du)
    __device__ __forceinline__ friend DualFloat operator*(DualFloat a, DualFloat b) {
        return {a.v * b.v, __fmaf_rn(a.v, b.d, a.d * b.v)};
    }

    // Multiplication by Scalar: (u * s, du * s)
    __device__ __forceinline__ friend DualFloat operator*(DualFloat a, float s) {
        return {a.v * s, a.d * s};
    }

    __device__ __forceinline__ friend DualFloat operator*(float s, DualFloat a) {
        return {a.v * s, a.d * s};
    }

    // Addition with Scalar: (u + s, du)
    __device__ __forceinline__ friend DualFloat operator+(DualFloat a, float s) {
	return {a.v + s, a.d};
    }

    // Commutative version: (s + u, du)
    __device__ __forceinline__ friend DualFloat operator+(float s, DualFloat a) {
	return {s + a.v, a.d};
    }

    // Subtraction with Scalar
    __device__ __forceinline__ friend DualFloat operator-(DualFloat a, float s) {
	return {a.v - s, a.d};
    }

    // Division by Scalar: (u / s, du / s)
    __device__ __forceinline__ friend DualFloat operator/(DualFloat a, float s) {
	float inv_s = 1.0f / s; // Compiler will likely use RCP
	return {a.v * inv_s, a.d * inv_s};
    }

};

__device__ __forceinline__ DualFloat __powf(DualFloat u, float p) {
    // High-performance hardware intrinsic pow
    float val = __powf(u.v, p);

    // d/dx(u^p) = p * u^(p-1) * du
    // If u.v is zero, derivative is technically singular; eps_reg handles this.
    float deriv = p * __powf(u.v, p - 1.0f) * u.d;

    return {val, deriv};
}

__device__ __forceinline__ float sigmoid(const float z, const float c) {
   float scaled_z = fminf(fmaxf(c*z,-20.0f),20.0f);
   return 1.0f/(1.0f + expf(-scaled_z));
}

// Derivative of sigmoid w.r.t. z: d(sigmoid)/dz = c * sigmoid * (1 - sigmoid)
__device__ __forceinline__ float sigmoid_deriv(const float z, const float c) {
   float s = sigmoid(z, c);
   return c * s * (1.0f - s);
}


/*==================================================
  ============ Flotation (single source) ===========
  ==================================================*/
// Ice/water density ratio. Every grounded/floating quantity in the model
// derives from the flotation excess below, so this is the only place the
// ratio is typed.
#define RHO_I_OVER_RHO_W 0.917f

// Thickness floor for ratios in H: the constraint machinery can leave H at
// tiny negative values in the ocean.
#define FLOTATION_H_MIN 1e-3f

// Flotation excess z = rho_i/rho_w * H - depth, in metres of water column.
// depth is the signed head deficit (water level minus bed): positive under
// water, negative on dry land. z > 0 grounded, z < 0 floating, z = 0 at
// flotation; the effective pressure is N = rho_w g z.
__device__ __forceinline__ float flotation_excess(const float H, const float depth)
{
   return RHO_I_OVER_RHO_W*H - depth;
}

// Grounded flag phi = sigmoid(c z): the swish-form blend weight for the
// driving stress. Unbiased: phi = 1/2 exactly at flotation.
__device__ __forceinline__ float get_grounded(const float H, const float depth, const float sigmoid_c)
{
   return sigmoid(flotation_excess(H, depth), sigmoid_c);
}

// Flotation fraction xi = N / (rho_i g H) = z / (rho_i/rho_w H), clipped to
// [0,1]. Used as beta * xi^p in the sliding law. The floored H is used in z
// as well, so a bed at the water line with vanishing thickness reads as
// grounded (xi = 1) rather than as an H/H_MIN fraction.
__device__ __forceinline__ float get_flotation_fraction(const float H, const float depth)
{
   float Hf = fmaxf(H, FLOTATION_H_MIN);
   float z  = flotation_excess(Hf, depth);
   return fminf(fmaxf(z / (RHO_I_OVER_RHO_W*Hf), 0.0f), 1.0f);
}

// Calving flag: a single MONOTONE criterion psi = sigmoid(c r (H - H_calve))
// with the critical thickness blended between the grounded (height-above-
// buoyancy) and shelf (minimum thickness) laws by the gap between ice base
// and bed:
//
//   H_g     = (depth / r + h0) / (1 - q)          grounded: HAB < q H + h0
//   H_s     = min(H_c, H_g)                        shelf: H < H_c, capped by
//                                                  the grounded threshold so
//                                                  H_c acts only on tongues in
//                                                  water deeper than H_c / r
//   gap     = max(depth - r H, 0)                  ice base above the bed
//   G       = r |H_g - H_s|
//   w       = max(1 - gap / G, 0)                  w(0) = 1, w -> 0 detached
//   H_calve = H_s + w (H_g - H_s)
//
// The linear ramp with scale G is the least-grounded-like blend for which
// F = H - H_calve is non-decreasing in H (dH_calve/dH <= 1): thinning never
// reduces calving, which is what lets the implicit solve converge (a phi-
// blended pair of criteria protects a tongue root as it thins and stalls).
// Regimes for H_g > H_s: grounded ice F = H - H_g; floating ice down to
// H_c - h0 has F = -h0 (the margin's sign decides, no H dependence); thinner
// floating ice F = H - H_c. So a positive margin removes floating ice, a
// negative one lets a tongue exist above H_c. H_c = inf: F = H - H_g.
// Without the cap, a shallow margin whose flotation thickness is below H_c
// would lose any ice that goes afloat at once ("floating ice thinner than
// H_c calves" is not a shelf criterion in water shallower than H_c / r),
// and the grounded ice behind it thins and ungrounds in a retreat cascade —
// most of the model's sensitivity to H_c came from there (2026-09-17).
// With the cap the grounded law governs shallow margins and H_c only sets
// the minimum thickness of tongues in deep water. The sink on a cell is
// (1 - psi) H / tau.
__device__ __forceinline__ float calving_F(const float H, const float depth, const float q, const float h0, const float H_c)
{
   float Hg = (depth / RHO_I_OVER_RHO_W + h0) / (1.0f - q);
   float Hs = fminf(H_c, Hg);
   float gap = fmaxf(depth - RHO_I_OVER_RHO_W * H, 0.0f);
   float G = fmaxf(RHO_I_OVER_RHO_W * (Hg - Hs), 1e-3f);
   float w = fmaxf(1.0f - gap / G, 0.0f);      // H_c = inf: Hs = Hg, G -> 0, H_calve = Hg
   float Hcalve = Hs + w * (Hg - Hs);
   return H - Hcalve;
}

__device__ __forceinline__ float get_calving_flag(const float H, const float depth, const float sigmoid_c, const float q, const float h0, const float H_c)
{
   return sigmoid(RHO_I_OVER_RHO_W * calving_F(H, depth, q, h0, H_c), sigmoid_c);
}

// d psi / dH and d psi / d bed (depth = -bed), by central differences of
// the piecewise-linear F, for the calving sink's Jacobian.
__device__ __forceinline__ void get_calving_flag_derivs(const float H, const float depth, const float sigmoid_c, const float q, const float h0, const float H_c, float& dpsi_dH, float& dpsi_dbed)
{
   const float d = 0.25f;
   float F = calving_F(H, depth, q, h0, H_c);
   float psi = sigmoid(RHO_I_OVER_RHO_W * F, sigmoid_c);
   float dpsi_dF = sigmoid_c * RHO_I_OVER_RHO_W * psi * (1.0f - psi);
   float dF_dH = (calving_F(H + d, depth, q, h0, H_c) - calving_F(H - d, depth, q, h0, H_c)) / (2.0f * d);
   float dF_ddepth = (calving_F(H, depth + d, q, h0, H_c) - calving_F(H, depth - d, q, h0, H_c)) / (2.0f * d);
   dpsi_dH = dpsi_dF * dF_dH;
   dpsi_dbed = -dpsi_dF * dF_ddepth;
}

__device__ __forceinline__ float get_vfacet(const float* __restrict__ u, int i, int j, int ny, int nx) {
    //if (i < 0 || i >= ny || j < 0 || j > nx) return 0.0f;
    i = max(min(i,ny - 1),0);
    j = max(min(j,nx),0);
    return u[i * (nx + 1) + j];
}

__device__ __forceinline__ DualFloat get_vfacet(const float* __restrict__ u, const float* __restrict__ du, int i, int j, int ny, int nx) {
    i = max(min(i,ny - 1),0);
    j = max(min(j,nx),0);
    int idx = i * (nx + 1) + j;
    return {u[idx],du[idx]};
}

__device__ __forceinline__ float get_hfacet(const float* __restrict__ v, int i, int j, int ny, int nx) {
    //if (i < 0 || i > ny || j < 0 || j >= nx) return 0.0f;
    i = max(min(i,ny),0);
    j = max(min(j,nx - 1),0);
    return v[i * nx + j];
}

__device__ __forceinline__ DualFloat get_hfacet(const float* __restrict__ v, const float* __restrict__ dv, int i, int j, int ny, int nx) {
    i = max(min(i,ny),0);
    j = max(min(j,nx - 1),0);
    int idx = i * nx + j;
    return {v[idx],dv[idx]};
}

__device__ __forceinline__ float get_cell(const float* __restrict__ arr, int i, int j, int ny, int nx) {
    //if (i < 0 || i >= ny || j < 0 || j >= nx) return 0.0f;
    i = max(min(i,ny - 1),0);
    j = max(min(j,nx - 1),0);
    return arr[i * nx + j];
}

__device__ __forceinline__ DualFloat get_cell(const float* __restrict__ arr, const float* __restrict__ darr, int i, int j, int ny, int nx) {
    i = max(min(i,ny - 1),0);
    j = max(min(j,nx - 1),0);
    int idx = i * nx + j;
    return {arr[idx],darr[idx]};
}

/* =====================================================================
   BED METRIC (single source of truth)

   The drag acts on the bed surface z = bed(x,y), not on its horizontal
   footprint. With the basal velocity tangent to the bed, w_b = u_b . grad(bed),
   the sliding speed and the bed area per unit horizontal area are

       |u_b|^2 = u^T (I + h) u,   h = grad(bed) grad(bed)^T
       J       = sqrt(1 + |grad(bed)|^2)

   Four cell fields carry this: J and the three components of h (the excess
   of the metric tensor over the identity, so a flat bed is J = 1, h = 0 and
   adds exact zeros to the drag). They are written by compute_bed_metric
   (viscosity.cu) on the level that owns the bed and RESTRICTED, not
   recomputed, on coarser levels: the average of J is the true bed area of
   the coarse cell and the average of h stays positive semi-definite, whereas
   the slope of the averaged bed loses the roughness. Consumed only by
   get_tau_bx_jac / get_tau_by_jac (stress.cu). sliding.metric = 0 writes the
   flat values.

   y increases with DECREASING row index (the mass flux and the driving
   stress difference "top" minus "bottom"), so bed_y = (bed[i-1] - bed[i+1]) / 2dx.
   ===================================================================== */
struct BedMetric {
    float J;            // sqrt(1 + bed_x^2 + bed_y^2)
    float xx, xy, yy;   // bed_x^2, bed_x bed_y, bed_y^2
};

__device__ __forceinline__ BedMetric get_bed_metric(
    const float* __restrict__ met_J, const float* __restrict__ met_xx,
    const float* __restrict__ met_xy, const float* __restrict__ met_yy,
    int i, int j, int ny, int nx) {
    i = max(min(i,ny - 1),0);
    j = max(min(j,nx - 1),0);
    int idx = i * nx + j;
    return {met_J[idx],met_xx[idx],met_xy[idx],met_yy[idx]};
}

/* =====================================================================
   ZETA METRIC (single source of truth)

   The velocity profile u = ubar + ud phi(zeta) lives on terrain-following
   surfaces z_zeta = s - zeta H, but strain rates are derivatives at fixed z:

       d/dx |_z = d/dx |_zeta + zeta_x d/dzeta,    zeta_x = (dz_zeta/dx) / H

   Applied to all three velocity components (w_zeta = H div_z(u) by
   incompressibility), with g(zeta) = grad(z_zeta) = (1-zeta) grad(s) + zeta grad(base)
   and the calibrated shear profile psi = sqrt(c_1) phi'(zeta) / H_eff:

       L(zeta)  = grad(ubar) + phi grad(ud) + psi ud (x) g        horizontal gradient
       r(zeta)  = -psi ud + g tr(L)                               u_z + grad_z(w), w/o d w/dx|_zeta
       E^2      = < M(L) > + (1/4) < |r|^2 >

   The only strain dropped relative to Stokes is the along-layer gradient
   d w/dx|_zeta (the bridging term, second derivatives of u). On a uniformly
   tilted slab every d/dx|_zeta vanishes and E^2 is the flat-bed invariant
   times (1 + |grad b|^2)^2 for dip-parallel shear: the exact rotated solution.

   Per cell the extra invariant is a quadratic form N in eight generalized
   strains: a_xx, a_yy, abar (mean of the four corner shears) of ubar; the
   same three (d_xx, d_yy, dbar) of ud; and the cell-centred p = ud:

       N =  a_xx p_x Q0x + a_yy p_y Q0y + tr(a) (p.Y0) + abar (p_x Q0y + p_y Q0x)
          + d_xx p_x Q1x + d_yy p_y Q1y + tr(d) (p.Y1) + dbar (p_x Q1y + p_y Q1x)
          + Pxx p_x^2 + Pxy p_x p_y + Pyy p_y^2
          + (G0 tr(a)^2 + 2 G1 tr(a) tr(d) + G2 tr(d)^2) / 4

   whose 14 coefficients are zeta-moments of g and psi. The geometric part,
   moments of g and sqrt(c_1) phi' WITHOUT the 1/H_eff of psi, is stored
   channel-first in state.zm (compute_zeta_metric, stress.cu: the only place
   the slopes, the clip at rock walls, n and rheology.zeta_metric enter);
   zeta_scale applies 1/H_eff (Q, Y) and 1/H_eff^2 (P) with the thickness
   of the cell and level at hand, the same H_eff as the shear invariant.
   The stored fields follow the flotation-flag lifecycle (finest level,
   frozen under freeze_phi, no slope derivative in the Jacobians) and are
   RESTRICTED on coarser levels: N is linear in them and, for ANY H_eff,
   the set of coefficients that keep E^2 >= 0 is convex and contains every
   fine cell's, so block means stay admissible with the coarse thickness.
   (Baking 1/H into the stored moments instead ties a coarse margin cell to
   the 1/H^2 of its thinnest child and leaves a stale thickness in the
   coefficients between flag updates; that variant went non-finite on the
   900 m Greenland driver at dt = 20.) All zeros (flat geometry, or the
   switch off) removes every term below exactly.

   Every kernel reaches the moments through get_zeta_moments and the two
   functions below; the stresses are 2 eta H dN/d(strain), so the velocity
   block stays the Hessian of one functional. SSA builds do not use them.
   ===================================================================== */
#define ZM_CHANNELS 14
struct ZetaMoments {
    float Q0x, Q0y, Y0x, Y0y;
    float Q1x, Q1y, Y1x, Y1y;
    float Pxx, Pxy, Pyy;
    float G0, G1, G2;
};

// Generalized strains of one cell (see above); also used for their
// directional derivatives, N being quadratic with frozen coefficients.
struct ZetaStrain {
    float axx, ayy, abar;
    float dxx, dyy, dbar;
    float px, py;
};

__device__ __forceinline__ ZetaMoments get_zeta_moments(
    const float* __restrict__ zm, int i, int j, int ny, int nx) {
    i = max(min(i,ny - 1),0);
    j = max(min(j,nx - 1),0);
    int idx = i * nx + j;
    int nc = ny * nx;
    return {zm[idx],        zm[nc + idx],   zm[2*nc + idx],  zm[3*nc + idx],
            zm[4*nc + idx], zm[5*nc + idx], zm[6*nc + idx],  zm[7*nc + idx],
            zm[8*nc + idx], zm[9*nc + idx], zm[10*nc + idx],
            zm[11*nc + idx], zm[12*nc + idx], zm[13*nc + idx]};
}

// Coefficients of N for a cell of inverse effective thickness h1 = 1/H_eff,
// and their derivative with respect to h1 (for the explicit H columns).
__device__ __forceinline__ ZetaMoments zeta_scale(const ZetaMoments& z, float h1) {
    float h2 = h1 * h1;
    return {z.Q0x * h1, z.Q0y * h1, z.Y0x * h1, z.Y0y * h1,
            z.Q1x * h1, z.Q1y * h1, z.Y1x * h1, z.Y1y * h1,
            z.Pxx * h2, z.Pxy * h2, z.Pyy * h2,
            z.G0, z.G1, z.G2};
}

__device__ __forceinline__ ZetaMoments zeta_dscale(const ZetaMoments& z, float h1) {
    float h2 = 2.0f * h1;
    return {z.Q0x, z.Q0y, z.Y0x, z.Y0y,
            z.Q1x, z.Q1y, z.Y1x, z.Y1y,
            z.Pxx * h2, z.Pxy * h2, z.Pyy * h2,
            0.0f, 0.0f, 0.0f};
}

// 1/H_eff of the shear invariant, and its derivative with respect to H
__device__ __forceinline__ float zeta_h1(float H, float H_reg, float& dh1_dH) {
    float h1 = rsqrtf(H * H + H_reg * H_reg + 1e-10f);
    dh1_dH = -H * h1 * h1 * h1;
    return h1;
}

// dN/d(strain): linear in the strains, so the same call gives the Hessian
// applied to a direction. N itself is half of grad . strain.
__device__ __forceinline__ ZetaStrain zeta_metric_grad(const ZetaMoments& z, const ZetaStrain& e) {
    float tra = e.axx + e.ayy;
    float trd = e.dxx + e.dyy;
    float pY0 = e.px * z.Y0x + e.py * z.Y0y;
    float pY1 = e.px * z.Y1x + e.py * z.Y1y;
    float iso_a = pY0 + 0.5f * (z.G0 * tra + z.G1 * trd);
    float iso_d = pY1 + 0.5f * (z.G1 * tra + z.G2 * trd);
    ZetaStrain g;
    g.axx  = e.px * z.Q0x + iso_a;
    g.ayy  = e.py * z.Q0y + iso_a;
    g.abar = e.px * z.Q0y + e.py * z.Q0x;
    g.dxx  = e.px * z.Q1x + iso_d;
    g.dyy  = e.py * z.Q1y + iso_d;
    g.dbar = e.px * z.Q1y + e.py * z.Q1x;
    g.px   = e.axx * z.Q0x + tra * z.Y0x + e.abar * z.Q0y
           + e.dxx * z.Q1x + trd * z.Y1x + e.dbar * z.Q1y
           + 2.0f * z.Pxx * e.px + z.Pxy * e.py;
    g.py   = e.ayy * z.Q0y + tra * z.Y0y + e.abar * z.Q0x
           + e.dyy * z.Q1y + trd * z.Y1y + e.dbar * z.Q1x
           + 2.0f * z.Pyy * e.py + z.Pxy * e.px;
    return g;
}

// field order of the per-cell stress arrays zs_local[8][..][..]
#define ZS_AXX 0
#define ZS_AYY 1
#define ZS_ABAR 2
#define ZS_DXX 3
#define ZS_DYY 4
#define ZS_DBAR 5
#define ZS_PX 6
#define ZS_PY 7
__device__ __forceinline__ void zeta_to_array(const ZetaStrain& g, float* a) {
    a[ZS_AXX] = g.axx; a[ZS_AYY] = g.ayy; a[ZS_ABAR] = g.abar;
    a[ZS_DXX] = g.dxx; a[ZS_DYY] = g.dyy; a[ZS_DBAR] = g.dbar;
    a[ZS_PX] = g.px;   a[ZS_PY] = g.py;
}

__device__ __forceinline__ float zeta_dot(const ZetaStrain& a, const ZetaStrain& b) {
    return a.axx * b.axx + a.ayy * b.ayy + a.abar * b.abar
         + a.dxx * b.dxx + a.dyy * b.dyy + a.dbar * b.dbar
         + a.px * b.px + a.py * b.py;
}

/* =====================================================================
   CONSTRAINT CONVENTION (single source of truth)

   Constrained dofs are Dirichlet velocity facets (u/ud at j in {0,nx},
   v/vd at i in {0,ny}) and active-set thickness cells (mask = 1).
   In SSA mode (the ssa kernel flag / grid.stress_scheme == 'ssa'), EVERY
   ud/vd facet is additionally constrained to zero, which reduces the
   MOLHO momentum balance exactly to the SSA; all of the machinery below
   applies to those dofs unchanged.
   compute_residual defines the convention: constrained dofs have IDENTITY
   residual rows, R_c = x_c - x_bc (r_u = u, r_H = H - thklim), while all
   other rows retain their genuine stencil dependence on constrained dofs.
   Everything else follows verbatim:

   - compute_jvp is the exact derivative: constrained rows return the
     direction component; nothing else is masked.
   - compute_vjp is the exact transpose: the kernel computes the pure
     physics transpose, and the constrained-row structure (project
     multipliers off constrained rows, add the identity part lambda_c) is
     applied ONCE in the Python wrapper (operators.py, _launch_vjp).
   - Parameter gradient kernels project out constrained-row multipliers
     explicitly (dR_c/dp = 0), so they are correct for any lambda.
   - The Vanka patch solves are PRECONDITIONERS and deliberately deviate
     from the true Jacobian at constrained dofs: they use symmetric
     row+column elimination (unit diagonal). Identity-row-only patches
     are exact but unstable when a cell ENTERS the active set - the
     momentum rows then extrapolate the full H -> thklim collapse
     linearly through their d/dH columns, which blows up velocities at
     thin margins. Fixed points are unaffected: the smoother rhs is
     always the exact residual (never zeroed), so the forward smoother
     converges to R = 0 and the adjoint smoother converges lambda_c to
     its true multiplier equation.

   Under this convention lambda at constrained dofs is the constraint
   multiplier (not zero); no consumer may assume it vanishes.
   ===================================================================== */


