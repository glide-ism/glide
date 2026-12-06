// Basal drag speed dependence, S = |u_b|^2 + u_reg, in the directional form
// tau_b = beta xi^p K(S) u_b:
//   K(S) = S^((m-1)/2) (1 + sqrt(S) / u0)^(-b), i.e. |tau_b| = beta xi^p |u|^m (1 + |u| / u0)^(-b)
// with b = sliding.b (u0_exp here). Weertman for |u| << u0; beyond u0 the stress scales as
// |u|^(m-b). b = 0 or u0 = 0 is pure Weertman; b = m is the regularized Coulomb of Joughin
// et al. (2019), capped at beta xi^p u0^m (proportional to N through xi with the dimensional
// form, sliding.N_scale_H > 0); b > m is rate-weakening above |u| = m u0 / (b - m).
// Returns K and dK/dS; every drag evaluation (residual, Vanka, JVP, gradients)
// goes through here.
__device__ __forceinline__ void drag_speed_factor(const float S, const float m, const float u0, const float b, float* K, float* dK)
{
    float Kw = __powf(S, (m - 1.0f) / 2.0f);
    if (u0 > 0.0f && b != 0.0f) {
        float sq = sqrtf(S);
        float R = __powf(u0 / (sq + u0), b);
        *K = Kw * R;
        *dK = (*K) * ((m - 1.0f) / (2.0f * S) - b / (2.0f * sq * (sq + u0)));
    } else {
        *K = Kw;
        *dK = (m - 1.0f) / 2.0f * __powf(S, (m - 1.0f) / 2.0f - 1.0f);
    }
}

struct SigmaVertXZStencil {
    float u_c;
    float eta_l, eta_r;
    float H_l, H_r;
    float B_l, B_r;   // rate factor, for the eta-free spring scale
};

struct SigmaVertXZStencilDual {
    DualFloat u_c;
    DualFloat eta_l, eta_r;
    DualFloat H_l, H_r;
    float B_l, B_r;   // parameter: no perturbation leg

    __device__ __forceinline__
    SigmaVertXZStencil get_primals() const {
        return {u_c.v, eta_l.v,eta_r.v,H_l.v,H_r.v,B_l,B_r};
    }

    __device__ __forceinline__
    SigmaVertXZStencil get_diffs() const {
        return {u_c.d,eta_l.d,eta_r.d,H_l.d,H_r.d,0.0f,0.0f};
    }
};

struct SigmaVertXZJacobian {
    float res;
    float d_u_c;
    float d_eta_l, d_eta_r;
    float d_H_l, d_H_r;
    
    __device__ __forceinline__
    float apply_jvp(const SigmaVertXZStencil& dot) const {
        return d_u_c * dot.u_c +
	       d_eta_l * dot.eta_l +
	       d_eta_r * dot.eta_r +
	       d_H_l * dot.H_l +
	       d_H_r * dot.H_r;
    }
};

__device__ __forceinline__
SigmaVertXZJacobian get_sigma_xz_jac(
    SigmaVertXZStencil s,
    float c_1, float S_1, float H_reg, float n, float eps_reg,
    int i, int j,  // Defined on cells - the i,j for the cell
    int ny, int nx) {

    SigmaVertXZJacobian jac = {0};

    // 2*K_2 = 2*(c_1*S_1/4): the leading 2 matches the J = 2*eta*H*E2
    // convention used by the membrane stresses (cf. get_sigma_xx_jac).
    // eta/H is regularized to eta*H/(H^2 + H_reg^2): this is the exact
    // variational derivative of the H-weighted dissipation with the
    // regularized strain (u_d/H_eff)^2 - i.e. it is FORCED by consistency
    // with the shear invariant's 1/(H^2 + H_reg^2) in populate_viscosity,
    // which the vjp's symmetric lambda-direction blocks rely on. Do not
    // reshape it (e.g. to eta/H_eff): that breaks J = J^T of the viscous
    // block. Its price is that the resistance VANISHES as H -> 0,
    // unpinning ud on thklim columns; the spring below repairs that.
    float factr = -1.0f * c_1 * S_1 / 2.0f;
    float den_l = s.H_l * s.H_l + H_reg * H_reg + 1e-10f;
    float den_r = s.H_r * s.H_r + H_reg * H_reg + 1e-10f;

    // Thin-ice reactive spring: an eta-FREE potential term
    // (1/2)*kappa(H)*ud^2 with kappa = eta_floor*(H_eff - H)/den,
    // H_eff = sqrt(den), eta_floor = B/2 * eps_reg^((1-n)/(2n)) (the
    // viscosity at the strain floor - a parameter, not state, so the
    // Jacobian stays a Hessian). The combined resistance
    // eta*H/den + kappa follows the bounded eta/H_eff profile: it
    // saturates at ~eta_floor/H_reg as H -> 0 (pinning ud on bare
    // columns) and dies like H_reg^2/H^3 for H >> H_reg. Zero when
    // H_reg = 0.
    float glen_exp = (1.0f - n) / (2.0f * n);
    float eta_floor_l = 0.5f * s.B_l * __powf(eps_reg, glen_exp);
    float eta_floor_r = 0.5f * s.B_r * __powf(eps_reg, glen_exp);
    float Heff_l = sqrtf(den_l);
    float Heff_r = sqrtf(den_r);
    float spring_l = eta_floor_l * (Heff_l - s.H_l) / den_l;
    float spring_r = eta_floor_r * (Heff_r - s.H_r) / den_r;
    // d(spring)/dH = eta_floor * (2H^2 - den - H*H_eff)/den^2
    float dspring_l = eta_floor_l * (2.0f*s.H_l*s.H_l - den_l - s.H_l*Heff_l) / (den_l * den_l);
    float dspring_r = eta_floor_r * (2.0f*s.H_r*s.H_r - den_r - s.H_r*Heff_r) / (den_r * den_r);

    float shear = s.eta_l * s.H_l / den_l + s.eta_r * s.H_r / den_r
                + spring_l + spring_r;

    jac.res = factr * shear * s.u_c;
    jac.d_u_c = factr * shear;
    jac.d_eta_l = factr * s.H_l / den_l * s.u_c;
    jac.d_eta_r = factr * s.H_r / den_r * s.u_c;
    jac.d_H_l = factr * (s.eta_l * (H_reg * H_reg - s.H_l * s.H_l) / (den_l * den_l) + dspring_l) * s.u_c;
    jac.d_H_r = factr * (s.eta_r * (H_reg * H_reg - s.H_r * s.H_r) / (den_r * den_r) + dspring_r) * s.u_c;

    return jac;
}

struct SigmaVertYZStencil {
    float v_c;
    float eta_t, eta_b;
    float H_t, H_b;
    float B_t, B_b;   // rate factor, for the eta-free spring scale
};

struct SigmaVertYZStencilDual {
    DualFloat v_c;
    DualFloat eta_t, eta_b;
    DualFloat H_t, H_b;
    float B_t, B_b;   // parameter: no perturbation leg

    __device__ __forceinline__
    SigmaVertYZStencil get_primals() const {
        return {v_c.v, eta_t.v,eta_b.v,H_t.v,H_b.v,B_t,B_b};
    }

    __device__ __forceinline__
    SigmaVertYZStencil get_diffs() const {
        return {v_c.d,eta_t.d,eta_b.d,H_t.d,H_b.d,0.0f,0.0f};
    }
};

struct SigmaVertYZJacobian {
    float res;
    float d_v_c;
    float d_eta_t, d_eta_b;
    float d_H_t, d_H_b;
    
    __device__ __forceinline__
    float apply_jvp(const SigmaVertYZStencil& dot) const {
        return d_v_c * dot.v_c +
	       d_eta_t * dot.eta_t +
	       d_eta_b * dot.eta_b +
	       d_H_t * dot.H_t +
	       d_H_b * dot.H_b;
    }
};

__device__ __forceinline__
SigmaVertYZJacobian get_sigma_yz_jac(
    SigmaVertYZStencil s,
    float c_1, float S_1, float H_reg, float n, float eps_reg,
    int i, int j,  // Defined on cells - the i,j for the cell
    int ny, int nx) {

    SigmaVertYZJacobian jac = {0};

    // 2*K_2, matching the J = 2*eta*H*E2 convention (cf. get_sigma_xx_jac),
    // with eta/H regularized and the thin-ice spring as in get_sigma_xz_jac
    float factr = -1.0f * c_1 * S_1 / 2.0f;
    float den_t = s.H_t * s.H_t + H_reg * H_reg + 1e-10f;
    float den_b = s.H_b * s.H_b + H_reg * H_reg + 1e-10f;

    float glen_exp = (1.0f - n) / (2.0f * n);
    float eta_floor_t = 0.5f * s.B_t * __powf(eps_reg, glen_exp);
    float eta_floor_b = 0.5f * s.B_b * __powf(eps_reg, glen_exp);
    float Heff_t = sqrtf(den_t);
    float Heff_b = sqrtf(den_b);
    float spring_t = eta_floor_t * (Heff_t - s.H_t) / den_t;
    float spring_b = eta_floor_b * (Heff_b - s.H_b) / den_b;
    float dspring_t = eta_floor_t * (2.0f*s.H_t*s.H_t - den_t - s.H_t*Heff_t) / (den_t * den_t);
    float dspring_b = eta_floor_b * (2.0f*s.H_b*s.H_b - den_b - s.H_b*Heff_b) / (den_b * den_b);

    float shear = s.eta_t * s.H_t / den_t + s.eta_b * s.H_b / den_b
                + spring_t + spring_b;

    jac.res = factr * shear * s.v_c;
    jac.d_v_c = factr * shear;
    jac.d_eta_t = factr * s.H_t / den_t * s.v_c;
    jac.d_eta_b = factr * s.H_b / den_b * s.v_c;
    jac.d_H_t = factr * (s.eta_t * (H_reg * H_reg - s.H_t * s.H_t) / (den_t * den_t) + dspring_t) * s.v_c;
    jac.d_H_b = factr * (s.eta_b * (H_reg * H_reg - s.H_b * s.H_b) / (den_b * den_b) + dspring_b) * s.v_c;

    return jac;
}

__device__ __forceinline__
DualFloat get_sigma_xz_dual(
    SigmaVertXZStencilDual s,
    float c_1, float S_1, float H_reg, float n, float eps_reg,
    int i, int j,
    int ny, int nx) {
    SigmaVertXZJacobian jac = get_sigma_xz_jac(s.get_primals(),c_1,S_1,H_reg,n,eps_reg,i,j,ny,nx);
    return {jac.res,jac.apply_jvp(s.get_diffs())};
}

__device__ __forceinline__
DualFloat get_sigma_yz_dual(
    SigmaVertYZStencilDual s,
    float c_1, float S_1, float H_reg, float n, float eps_reg,
    int i, int j,
    int ny, int nx) {
    SigmaVertYZJacobian jac = get_sigma_yz_jac(s.get_primals(),c_1,S_1,H_reg,n,eps_reg,i,j,ny,nx);
    return {jac.res,jac.apply_jvp(s.get_diffs())};
}

// Newton correction for the diagonal of the vertical shear block: the
// shear-softening part of d(eta)/d(u_d), which is local to the facet's two
// adjacent cells (the shear invariant depends only on the cell's own
// facet values). In the shear-dominated limit this scales the frozen-eta
// diagonal by 1/n, curing the systematic Picard overshoot. Membrane
// contributions to d(eta)/d(u) remain deliberately ignored.
// E2 is recovered from eta = B/2 * E2^((1-n)/(2n)).
__device__ __forceinline__
float get_sigma_vert_dvisc(
    float u_c,
    float eta_1, float eta_2,
    float H_1, float H_2,
    float B_1, float B_2,
    float c_1, float S_1,
    float n, float H_reg) {

    float factr = -1.0f * c_1 * S_1 / 2.0f;
    float K_2 = c_1 * S_1 / 4.0f;
    float glen_exp = (1.0f - n) / (2.0f * n);
    float pw = 2.0f * n / (1.0f - n);

    float den_1 = H_1 * H_1 + H_reg * H_reg + 1e-10f;
    float den_2 = H_2 * H_2 + H_reg * H_reg + 1e-10f;

    float e2_1 = __powf(2.0f * eta_1 / B_1, pw);
    float e2_2 = __powf(2.0f * eta_2 / B_2, pw);

    return factr * glen_exp * K_2 * u_c * u_c *
           (eta_1 * H_1 / (den_1 * den_1 * e2_1) +
            eta_2 * H_2 / (den_2 * den_2 * e2_2));
}

/*=======================================================
  ================== Normal Stress ======================
 ========================================================*/
// Stencil items that require differentiation
struct SigmaNormalStencil {
    float u_l, u_r, v_t, v_b;
    float eta_H;
};

struct SigmaNormalStencilDual {
    DualFloat u_l, u_r, v_t, v_b;
    DualFloat eta_H;

    __device__ __forceinline__
    SigmaNormalStencil get_primals() const {
        return {u_l.v,u_r.v,v_t.v,v_b.v,eta_H.v};
    }

    __device__ __forceinline__
    SigmaNormalStencil get_diffs() const {
        return {u_l.d,u_r.d,v_t.d,v_b.d,eta_H.d};
    }
};

// Return type for sigma_xx,
// containing residual and jacobian row
struct SigmaNormalJacobian {
    float res;
    float d_u_l, d_u_r, d_v_t, d_v_b;
    float d_eta_H;

    __device__ __forceinline__
    float apply_jvp(const SigmaNormalStencil& dot) const {
        return d_u_l * dot.u_l +
	       d_u_r * dot.u_r +
	       d_v_t * dot.v_t +
	       d_v_b * dot.v_b +
	       d_eta_H * dot.eta_H;
    }

};

__device__ __forceinline__
SigmaNormalJacobian get_sigma_xx_jac(
    SigmaNormalStencil s,
    float dx_inv,
    int i, int j,  // Defined on cells - the i,j for the cell
    int ny, int nx) {

    SigmaNormalJacobian jac= {0};

    if (j < 0 || j >= nx) {
	return jac;
    }

    float eps_xx = (2.0f*(s.u_r - s.u_l)*dx_inv + (s.v_t - s.v_b)*dx_inv);
    float jac_prefactor = 2.0f * s.eta_H * dx_inv;

    jac.res = 2.0f * s.eta_H * eps_xx;
    jac.d_u_l = -2.0f * jac_prefactor;
    jac.d_u_r =  2.0f * jac_prefactor;
    jac.d_v_t =  jac_prefactor;
    jac.d_v_b = -jac_prefactor;
    jac.d_eta_H = 2.0f * eps_xx;
    return jac;
}

__device__ __forceinline__
DualFloat get_sigma_xx_dual(
    SigmaNormalStencilDual s,
    float dx_inv,
    int i, int j,
    int ny, int nx) {
    SigmaNormalJacobian jac = get_sigma_xx_jac(s.get_primals(),dx_inv,i,j,ny,nx);
    return {jac.res,jac.apply_jvp(s.get_diffs())};
}

__device__ __forceinline__
SigmaNormalJacobian get_sigma_yy_jac(
    SigmaNormalStencil s,
    float dx_inv,
    int i, int j,  // Defined on cells - the i,j for the cell
    int ny, int nx) {

    SigmaNormalJacobian jac= {0};

    // No normal stress on out-of-domain cells
    if (i < 0 || i >= ny) {
	return jac;
    }

    float eps_yy = ((s.u_r - s.u_l)*dx_inv + 2.0f*(s.v_t - s.v_b)*dx_inv);
    float jac_prefactor = 2.0f * s.eta_H * dx_inv;

    jac.res = 2.0f * s.eta_H * eps_yy;
    jac.d_u_l = -jac_prefactor;
    jac.d_u_r =  jac_prefactor;
    jac.d_v_t =  2.0f*jac_prefactor;
    jac.d_v_b = -2.0f*jac_prefactor;
    jac.d_eta_H = 2.0f * eps_yy;
    return jac;
}

__device__ __forceinline__
DualFloat get_sigma_yy_dual(
    SigmaNormalStencilDual s,
    float dx_inv,
    int i, int j,
    int ny, int nx) {
    SigmaNormalJacobian jac = get_sigma_yy_jac(s.get_primals(),dx_inv,i,j,ny,nx);
    return {jac.res,jac.apply_jvp(s.get_diffs())};
}

/*======================================================
  ==================== Shear Stress ====================
  ======================================================*/

// Stencil items that require differentiation
struct SigmaShearStencil {
    float u_t, u_b, v_l, v_r;
    float eta_H;
};

struct SigmaShearStencilDual {
    DualFloat u_t, u_b, v_l, v_r;
    DualFloat eta_H;

    __device__ __forceinline__
    SigmaShearStencil get_primals() const {
        return {u_t.v,u_b.v,v_l.v,v_r.v,eta_H.v};
    }

    __device__ __forceinline__
    SigmaShearStencil get_diffs() const {
        return {u_t.d,u_b.d,v_l.d,v_r.d,eta_H.d};
    }

};

// Return type for sigma_xx,
// containing residual and jacobian row
struct SigmaShearJacobian {
    float res;
    float d_u_t, d_u_b, d_v_l, d_v_r;
    float d_eta_H;

    __device__ __forceinline__
    float apply_jvp(const SigmaShearStencil& dot) const {
        return d_u_t * dot.u_t +
	       d_u_b * dot.u_b +
	       d_v_l * dot.v_l +
	       d_v_r * dot.v_r +
	       d_eta_H * dot.eta_H;
    }

};


__device__ __forceinline__
SigmaShearJacobian get_sigma_xy_jac(
    SigmaShearStencil s,
    float dx_inv,
    int i, int j, // defined on vertices, the i,j for the vertex
    int ny, int nx) {

    SigmaShearJacobian jac = {0};
    // No shear on boundary vertices
    if (i <= 0 || i >= ny || j <= 0 || j >= nx) {
        return jac;
    }

    float eps_xy = 0.5f*((s.u_t - s.u_b)*dx_inv + (s.v_r - s.v_l)*dx_inv);
    float jac_prefactor = s.eta_H * dx_inv;

    jac.res = 2.0f * s.eta_H * eps_xy;
    jac.d_u_t = jac_prefactor;
    jac.d_u_b = -jac_prefactor;
    jac.d_v_l = -jac_prefactor;
    jac.d_v_r = jac_prefactor;
    jac.d_eta_H = 2.0f * eps_xy;
    return jac;

}

__device__ __forceinline__
DualFloat get_sigma_xy_dual(
    SigmaShearStencilDual s,
    float dx_inv,
    int i, int j,
    int ny, int nx) {
    SigmaShearJacobian jac = get_sigma_xy_jac(s.get_primals(),dx_inv,i,j,ny,nx);
    return {jac.res,jac.apply_jvp(s.get_diffs())};
}

/*=========================================================
  ================== Basal Shear Stress v2 ===================
  =========================================================*/

struct TauBxStencil {
    float u_c, u_l, u_r;
    float v_tl, v_tr, v_bl, v_br;
    float H_l, H_r;
    float xi_l, xi_r;
    float dxi_l, dxi_r;        // d xi / dH, a FIELD (restricted on coarse levels), not (1 - xi)/H
    float beta_l, beta_r;
    float m;
    float u_reg;
    float water_drag;
    float p;
    float u0;          // regularized-Coulomb transition speed (m/yr); 0 = Weertman
    float u0_exp;      // exponent b of (1 + |u| / u0)^(-b); 0 = Weertman
    BedMetric g_l, g_r;   // bed metric of the two cells (see BED METRIC, common.cu)
};

struct TauBxStencilDual {
    DualFloat u_c, u_l, u_r;
    DualFloat v_tl, v_tr, v_bl, v_br;
    DualFloat H_l, H_r;
    float xi_l, xi_r;
    float dxi_l, dxi_r;        // d xi / dH, a FIELD (restricted on coarse levels), not (1 - xi)/H
    float beta_l, beta_r;
    float m;
    float u_reg;
    float water_drag;
    float p;
    float u0;          // regularized-Coulomb transition speed (m/yr); 0 = Weertman
    float u0_exp;      // exponent b of (1 + |u| / u0)^(-b); 0 = Weertman
    BedMetric g_l, g_r;   // bed metric of the two cells (see BED METRIC, common.cu)

    __device__ __forceinline__
    TauBxStencil get_primals() const {
        return {u_c.v,u_l.v,u_r.v,v_tl.v,v_tr.v,v_bl.v,v_br.v,H_l.v,H_r.v,xi_l,xi_r,dxi_l,dxi_r,beta_l,beta_r,m,u_reg,water_drag,p,u0,u0_exp,g_l,g_r};
    }

    __device__ __forceinline__
    TauBxStencil get_diffs() const {
        return {u_c.d,u_l.d,u_r.d,v_tl.d,v_tr.d,v_bl.d,v_br.d,H_l.d,H_r.d,0.0f,0.0f,0.0f,0.0f,0.0f,0.0f,0.0f,0.0f,0.0f,0.0f,0.0f,0.0f,{0.0f,0.0f,0.0f,0.0f},{0.0f,0.0f,0.0f,0.0f}};
    }

};

struct TauBxJacobian {
    float res;
    float d_u_c, d_u_l, d_u_r;
    float d_v_tl,d_v_tr,d_v_bl,d_v_br;
    float d_H_l, d_H_r;          // through the flotation fraction xi(H, bed)
    float d_beta_l, d_beta_r;
    float d_bed_l, d_bed_r;      // through xi only (parameter gradient)

    __device__ __forceinline__
    float apply_jvp(const TauBxStencil& dot) const {
        return d_u_c * dot.u_c +
               d_u_l * dot.u_l +
               d_u_r * dot.u_r +
	       d_v_tl * dot.v_tl +
	       d_v_tr * dot.v_tr +
	       d_v_bl * dot.v_bl +
	       d_v_br * dot.v_br +
	       d_H_l * dot.H_l +
	       d_H_r * dot.H_r;
    }
};

__device__ __forceinline__
TauBxJacobian get_tau_bx_jac(
   TauBxStencil s )
{
    TauBxJacobian jac = {0};

    // xi^p with the p -> 0 limit taken as a grounded flag: powf(0,0) is 1,
    // which would restore full drag on floating ice, so pin xi = 0 to 0.
    float xi_l = (s.xi_l > 0.0f) ? powf(s.xi_l,s.p) : 0.0f;
    float xi_r = (s.xi_r > 0.0f) ? powf(s.xi_r,s.p) : 0.0f;

    // The drag is the gradient of ONE discrete dissipation potential,
    //   Phi = sum_cells J beta xi^p Psi(S),   Psi' = K / 2,
    // integrated over the bed (area factor J per unit horizontal area) with
    // the full sliding speed (BED METRIC, common.cu)
    //   S = |u_b|^2 + w_b^2,   w_b = u_b . grad(bed)
    //     = (u_w^2 + u_e^2 + v_n^2 + v_s^2)/2 + ubar tx + vbar ty,
    //   tx = hxx ubar + hxy vbar = w_b bed_x,   ty = hxy ubar + hyy vbar = w_b bed_y,
    // (ubar, vbar the cell-centre means of the facet values). dS/du_facet =
    // u_facet + tx and dS/dv_facet = v_facet + ty, so the traction is
    // J beta xi^p K (I + h) u_b and the velocity block stays symmetric. The y
    // rows (get_tau_by_jac) must use the same S, J, h per cell. A flat bed
    // (J = 1, h = 0) adds exact zeros: the horizontal-only drag.
    float beta_eff_l = s.g_l.J * s.beta_l * xi_l;
    float beta_eff_r = s.g_r.J * s.beta_r * xi_r;

    float ubar_l = 0.5f * (s.u_l + s.u_c);
    float vbar_l = 0.5f * (s.v_tl + s.v_bl);
    float tx_l = s.g_l.xx * ubar_l + s.g_l.xy * vbar_l;
    float ty_l = s.g_l.xy * ubar_l + s.g_l.yy * vbar_l;
    float ubar_r = 0.5f * (s.u_c + s.u_r);
    float vbar_r = 0.5f * (s.v_tr + s.v_br);
    float tx_r = s.g_r.xx * ubar_r + s.g_r.xy * vbar_r;
    float ty_r = s.g_r.xy * ubar_r + s.g_r.yy * vbar_r;

    float unorm_sq_l = 0.5f * (s.u_l * s.u_l + s.u_c * s.u_c + s.v_tl * s.v_tl + s.v_bl * s.v_bl) + (tx_l * ubar_l + ty_l * vbar_l);
    float unorm_sq_r = 0.5f * (s.u_c * s.u_c + s.u_r * s.u_r + s.v_tr * s.v_tr + s.v_br * s.v_br) + (tx_r * ubar_r + ty_r * vbar_r);

    float unorm_sq_pow_l, unorm_sq_deriv_l;
    drag_speed_factor(unorm_sq_l + s.u_reg, s.m, s.u0, s.u0_exp, &unorm_sq_pow_l, &unorm_sq_deriv_l);
    float unorm_sq_pow_r, unorm_sq_deriv_r;
    drag_speed_factor(unorm_sq_r + s.u_reg, s.m, s.u0, s.u0_exp, &unorm_sq_pow_r, &unorm_sq_deriv_r);

    // k = beta_eff K, a = beta_eff dK/dS, g = dS/du_c of each cell
    float k_l = beta_eff_l * unorm_sq_pow_l;
    float k_r = beta_eff_r * unorm_sq_pow_r;
    float a_l = beta_eff_l * unorm_sq_deriv_l;
    float a_r = beta_eff_r * unorm_sq_deriv_r;
    float g_l = s.u_c + tx_l;
    float g_r = s.u_c + tx_r;

    // water_drag is a numerical regularization on the facet velocity, not a
    // bed traction: no metric
    float coeff = 0.5f * (k_l + k_r) + s.water_drag;

    jac.res = - coeff * s.u_c - 0.5f * (k_l * tx_l + k_r * tx_r);
    jac.d_u_c = -0.5f * (a_l * g_l * g_l + a_r * g_r * g_r) - coeff - 0.25f * (k_l * s.g_l.xx + k_r * s.g_r.xx);
    jac.d_u_l = -0.5f * a_l * g_l * (s.u_l + tx_l) - 0.25f * k_l * s.g_l.xx;
    jac.d_u_r = -0.5f * a_r * g_r * (s.u_r + tx_r) - 0.25f * k_r * s.g_r.xx;
    jac.d_v_tl = -0.5f * a_l * g_l * (s.v_tl + ty_l) - 0.25f * k_l * s.g_l.xy;
    jac.d_v_bl = -0.5f * a_l * g_l * (s.v_bl + ty_l) - 0.25f * k_l * s.g_l.xy;
    jac.d_v_tr = -0.5f * a_r * g_r * (s.v_tr + ty_r) - 0.25f * k_r * s.g_r.xy;
    jac.d_v_br = -0.5f * a_r * g_r * (s.v_br + ty_r) - 0.25f * k_r * s.g_r.xy;
    jac.d_beta_l = -0.5f * s.g_l.J * xi_l * unorm_sq_pow_l * g_l;
    jac.d_beta_r = -0.5f * s.g_r.J * xi_r * unorm_sq_pow_r * g_r;

    // Effective pressure: on grounded marine ice xi = 1 - depth/(r H) with
    // depth = -bed, so d xi/dH = (1 - xi)/H and d xi/d bed = 1/(r H); both
    // vanish where xi is clipped (0 or 1). Chain through xi^p.
    float Hl = fmaxf(s.H_l, FLOTATION_H_MIN);
    float Hr = fmaxf(s.H_r, FLOTATION_H_MIN);
    float dxip_l = (s.xi_l > 0.0f && s.xi_l < 1.0f) ? s.p * powf(s.xi_l, s.p - 1.0f) : 0.0f;
    float dxip_r = (s.xi_r > 0.0f && s.xi_r < 1.0f) ? s.p * powf(s.xi_r, s.p - 1.0f) : 0.0f;
    // d xi/dH comes from the dxi_dH field (= (1 - xi)/H where the cell computed
    // its own xi; the restricted average on coarse adjoint levels, where that
    // formula is invalid for a cell mixing floating and grounded children)
    float dbeff_dH_l   = s.g_l.J * s.beta_l * dxip_l * s.dxi_l;
    float dbeff_dH_r   = s.g_r.J * s.beta_r * dxip_r * s.dxi_r;
    float dbeff_dbed_l = s.g_l.J * s.beta_l * dxip_l / (RHO_I_OVER_RHO_W * Hl);
    float dbeff_dbed_r = s.g_r.J * s.beta_r * dxip_r / (RHO_I_OVER_RHO_W * Hr);
    //jac.d_H_l   = -0.5f * dbeff_dH_l   * unorm_sq_pow_l * g_l;
    //jac.d_H_r   = -0.5f * dbeff_dH_r   * unorm_sq_pow_r * g_r;
    //jac.d_bed_l = -0.5f * dbeff_dbed_l * unorm_sq_pow_l * g_l;
    //jac.d_bed_r = -0.5f * dbeff_dbed_r * unorm_sq_pow_r * g_r;
    // (d_bed is through xi only: the bed metric is a frozen parameter of the
    // adjoint, so the bed gradient has no slope pathway)
    return jac;
}

__device__ __forceinline__
DualFloat get_tau_bx_dual(TauBxStencilDual s) {
    TauBxJacobian jac = get_tau_bx_jac(s.get_primals());
    return {jac.res,jac.apply_jvp(s.get_diffs())};
}

struct TauByStencil {
    float v_c, v_t, v_b;
    float u_tl, u_tr, u_bl, u_br;
    float H_t, H_b;
    float xi_t, xi_b;
    float dxi_t, dxi_b;        // d xi / dH, a FIELD (restricted on coarse levels), not (1 - xi)/H
    float beta_t, beta_b;
    float m;
    float u_reg;
    float water_drag;
    float p;
    float u0;          // regularized-Coulomb transition speed (m/yr); 0 = Weertman
    float u0_exp;      // exponent b of (1 + |u| / u0)^(-b); 0 = Weertman
    BedMetric g_t, g_b;   // bed metric of the two cells (see BED METRIC, common.cu)
};

struct TauByStencilDual {
    DualFloat v_c, v_t, v_b;
    DualFloat u_tl, u_tr, u_bl, u_br;
    DualFloat H_t, H_b;
    float xi_t, xi_b;
    float dxi_t, dxi_b;        // d xi / dH, a FIELD (restricted on coarse levels), not (1 - xi)/H
    float beta_t, beta_b;
    float m;
    float u_reg;
    float water_drag;
    float p;
    float u0;          // regularized-Coulomb transition speed (m/yr); 0 = Weertman
    float u0_exp;      // exponent b of (1 + |u| / u0)^(-b); 0 = Weertman
    BedMetric g_t, g_b;   // bed metric of the two cells (see BED METRIC, common.cu)

    __device__ __forceinline__
    TauByStencil get_primals() const {
        return {v_c.v, v_t.v, v_b.v ,u_tl.v,u_tr.v,u_bl.v,u_br.v,H_t.v,H_b.v,xi_t,xi_b,dxi_t,dxi_b,beta_t,beta_b,m,u_reg,water_drag,p,u0,u0_exp,g_t,g_b};
    }

    __device__ __forceinline__
    TauByStencil get_diffs() const {
        return {v_c.d, v_t.d, v_b.d, u_tl.d,u_tr.d,u_bl.d,u_br.d,H_t.d,H_b.d,0.0f,0.0f,0.0f,0.0f,0.0f,0.0f,0.0f,0.0f,0.0f,0.0f,0.0f,0.0f,{0.0f,0.0f,0.0f,0.0f},{0.0f,0.0f,0.0f,0.0f}};
    }

};

struct TauByJacobian {
    float res;
    float d_v_c, d_v_t, d_v_b;
    float d_u_tl,d_u_tr,d_u_bl,d_u_br;
    float d_H_t, d_H_b;          // through the flotation fraction xi(H, bed)
    float d_beta_t, d_beta_b;
    float d_bed_t, d_bed_b;      // through xi only (parameter gradient)

    __device__ __forceinline__
    float apply_jvp(const TauByStencil& dot) const {
        return d_v_c * dot.v_c +
               d_v_t * dot.v_t +
               d_v_b * dot.v_b +
	       d_u_tl * dot.u_tl +
	       d_u_tr * dot.u_tr +
	       d_u_bl * dot.u_bl +
	       d_u_br * dot.u_br +
	       d_H_t * dot.H_t +
	       d_H_b * dot.H_b;
    }
};

__device__ __forceinline__
TauByJacobian get_tau_by_jac(
   TauByStencil s )
{
    TauByJacobian jac = {0};

    // xi^p with the p -> 0 limit taken as a grounded flag: powf(0,0) is 1,
    // which would restore full drag on floating ice, so pin xi = 0 to 0.
    float xi_t = (s.xi_t > 0.0f) ? powf(s.xi_t,s.p) : 0.0f;
    float xi_b = (s.xi_b > 0.0f) ? powf(s.xi_b,s.p) : 0.0f;

    // Same per-cell potential, S, J and h as get_tau_bx_jac (see there).
    float beta_eff_t = s.g_t.J * s.beta_t * xi_t;
    float beta_eff_b = s.g_b.J * s.beta_b * xi_b;

    float ubar_t = 0.5f * (s.u_tl + s.u_tr);
    float vbar_t = 0.5f * (s.v_t + s.v_c);
    float tx_t = s.g_t.xx * ubar_t + s.g_t.xy * vbar_t;
    float ty_t = s.g_t.xy * ubar_t + s.g_t.yy * vbar_t;
    float ubar_b = 0.5f * (s.u_bl + s.u_br);
    float vbar_b = 0.5f * (s.v_c + s.v_b);
    float tx_b = s.g_b.xx * ubar_b + s.g_b.xy * vbar_b;
    float ty_b = s.g_b.xy * ubar_b + s.g_b.yy * vbar_b;

    float unorm_sq_t = 0.5f * (s.v_t * s.v_t + s.v_c * s.v_c + s.u_tl * s.u_tl + s.u_tr * s.u_tr) + (tx_t * ubar_t + ty_t * vbar_t);
    float unorm_sq_b = 0.5f * (s.v_c * s.v_c + s.v_b * s.v_b + s.u_bl * s.u_bl + s.u_br * s.u_br) + (tx_b * ubar_b + ty_b * vbar_b);

    float unorm_sq_pow_t, unorm_sq_deriv_t;
    drag_speed_factor(unorm_sq_t + s.u_reg, s.m, s.u0, s.u0_exp, &unorm_sq_pow_t, &unorm_sq_deriv_t);
    float unorm_sq_pow_b, unorm_sq_deriv_b;
    drag_speed_factor(unorm_sq_b + s.u_reg, s.m, s.u0, s.u0_exp, &unorm_sq_pow_b, &unorm_sq_deriv_b);

    // k = beta_eff K, a = beta_eff dK/dS, g = dS/dv_c of each cell
    float k_t = beta_eff_t * unorm_sq_pow_t;
    float k_b = beta_eff_b * unorm_sq_pow_b;
    float a_t = beta_eff_t * unorm_sq_deriv_t;
    float a_b = beta_eff_b * unorm_sq_deriv_b;
    float g_t = s.v_c + ty_t;
    float g_b = s.v_c + ty_b;

    float coeff = 0.5f * (k_t + k_b) + s.water_drag;

    jac.res = - coeff * s.v_c - 0.5f * (k_t * ty_t + k_b * ty_b);
    jac.d_v_c = -0.5f * (a_t * g_t * g_t + a_b * g_b * g_b) - coeff - 0.25f * (k_t * s.g_t.yy + k_b * s.g_b.yy);
    jac.d_v_t = -0.5f * a_t * g_t * (s.v_t + ty_t) - 0.25f * k_t * s.g_t.yy;
    jac.d_v_b = -0.5f * a_b * g_b * (s.v_b + ty_b) - 0.25f * k_b * s.g_b.yy;
    jac.d_u_tl = -0.5f * a_t * g_t * (s.u_tl + tx_t) - 0.25f * k_t * s.g_t.xy;
    jac.d_u_tr = -0.5f * a_t * g_t * (s.u_tr + tx_t) - 0.25f * k_t * s.g_t.xy;
    jac.d_u_bl = -0.5f * a_b * g_b * (s.u_bl + tx_b) - 0.25f * k_b * s.g_b.xy;
    jac.d_u_br = -0.5f * a_b * g_b * (s.u_br + tx_b) - 0.25f * k_b * s.g_b.xy;
    jac.d_beta_t = -0.5f * s.g_t.J * xi_t * unorm_sq_pow_t * g_t;
    jac.d_beta_b = -0.5f * s.g_b.J * xi_b * unorm_sq_pow_b * g_b;

    // Effective pressure terms, see get_tau_bx_jac.
    float Ht = fmaxf(s.H_t, FLOTATION_H_MIN);
    float Hb = fmaxf(s.H_b, FLOTATION_H_MIN);
    float dxip_t = (s.xi_t > 0.0f && s.xi_t < 1.0f) ? s.p * powf(s.xi_t, s.p - 1.0f) : 0.0f;
    float dxip_b = (s.xi_b > 0.0f && s.xi_b < 1.0f) ? s.p * powf(s.xi_b, s.p - 1.0f) : 0.0f;
    float dbeff_dH_t   = s.g_t.J * s.beta_t * dxip_t * s.dxi_t;
    float dbeff_dH_b   = s.g_b.J * s.beta_b * dxip_b * s.dxi_b;
    float dbeff_dbed_t = s.g_t.J * s.beta_t * dxip_t / (RHO_I_OVER_RHO_W * Ht);
    float dbeff_dbed_b = s.g_b.J * s.beta_b * dxip_b / (RHO_I_OVER_RHO_W * Hb);
    //jac.d_H_t   = -0.5f * dbeff_dH_t   * unorm_sq_pow_t * g_t;
    //jac.d_H_b   = -0.5f * dbeff_dH_b   * unorm_sq_pow_b * g_b;
    //jac.d_bed_t = -0.5f * dbeff_dbed_t * unorm_sq_pow_t * g_t;
    //jac.d_bed_b = -0.5f * dbeff_dbed_b * unorm_sq_pow_b * g_b;
    return jac;
}

__device__ __forceinline__
DualFloat get_tau_by_dual(TauByStencilDual s) {
    TauByJacobian jac = get_tau_by_jac(s.get_primals());
    return {jac.res,jac.apply_jvp(s.get_diffs())};
}

/*=========================================================
  ==================== Driving Stress =====================
  =========================================================*/

// Rock cannot push ice (2026-09-26). Where one cell's BASE stands above the
// other cell's SURFACE the two columns do not face each other: the step is a
// fjord wall or a terrace, and the rock between the lower surface and the
// upper base touches no ice, so its reaction cannot act on the lower column.
// H_avg (S_r - S_l) applied that relief to the whole facet (Umiammakku,
// 1 km: 385 m x 528 m / 1 km = 203 against a trunk's 40; the wall facet ran
// at 36 km/yr at A 5e-17 and the dt = 25 spin-up stalled at |r_H| ~ 25).
// The part of a base that stands above the other surface, e = base - S_other,
// is therefore removed from that cell's surface before the step is formed,
//     S_eff = S - clip(e),
// so that only the ice standing ON a terrace drives the facet
// (res -> H_avg H_upper / dx for a wall). clip is ONE-SIDED and C1:
// exactly 0 for e <= 0, e^2 / (2 d) up to e = d, e - d / 2 beyond, with
// d = TAU_D_CLIP_SCALE (m). Overlapping columns, floating ice and calving
// fronts (bases <= 0 <= surfaces) are therefore untouched to the last bit;
// a two-sided smoothing (softmin) is NOT admissible here, its tail of a few
// metres is as large as the freeboard of thin floating ice and multiplied
// the front stress of every apron cell. Independent of the active set.
#define TAU_D_CLIP_SCALE 20.0f

// clip(e) and its derivative
__device__ __forceinline__ float tau_d_clip(const float e, const float d, float& de)
{
    if (e <= 0.0f) { de = 0.0f; return 0.0f; }
    if (e <  d)    { de = e / d; return 0.5f * e * e / d; }
    de = 1.0f;
    return e - 0.5f * d;
}

struct TauDxStencil {
    float H_l, H_r;
    float bed_l, bed_r;
    float phi_l, phi_r;
    float sigmoid_c;
};

struct TauDxStencilDual {
    DualFloat H_l, H_r;
    float bed_l, bed_r;
    float phi_l, phi_r;
    float sigmoid_c;

    __device__ __forceinline__
    TauDxStencil get_primals() const {
        return {H_l.v,H_r.v,bed_l,bed_r,phi_l,phi_r,sigmoid_c};
    }

    __device__ __forceinline__
    TauDxStencil get_diffs() const {
        return {H_l.d,H_r.d,0.0f,0.0f,0.0f,0.0f,0.0f};
    }

};

struct TauDxJacobian {
    float res;
    float d_H_l, d_H_r;
    float d_bed_l, d_bed_r;

    __device__ __forceinline__
    float apply_jvp(const TauDxStencil& dot) const {
        return d_H_l * dot.H_l +
	       d_H_r * dot.H_r;
    }

};

__device__ __forceinline__
TauDxJacobian get_tau_dx_jac(
    TauDxStencil s,
    float dx_inv,
    int i, int j,  // Defined on facets
    int ny, int nx) {

    TauDxJacobian jac = {0};

    // No driving stress on boundaries
    if (j <= 0 || j >= nx) {
        return jac;
    }

    float H_avg = 0.5f*(s.H_l + s.H_r);
    float grounded_l = s.phi_l;
    float grounded_r = s.phi_r;

    float base_l = grounded_l * s.bed_l - (1.0f - grounded_l)*RHO_I_OVER_RHO_W*s.H_l;
    float base_r = grounded_r * s.bed_r - (1.0f - grounded_r)*RHO_I_OVER_RHO_W*s.H_r;

    float dbase_dH_l = -(1.0f - grounded_l)*RHO_I_OVER_RHO_W;
    float dbase_dH_r = -(1.0f - grounded_r)*RHO_I_OVER_RHO_W;

    float S_l = base_l + s.H_l;
    float S_r = base_r + s.H_r;

    // the part of each base above the other cell's surface does not count
    // (see the header of this section); c = d clip / d e
    float c_l, c_r;
    float Se_l = S_l - tau_d_clip(base_l - S_r, TAU_D_CLIP_SCALE, c_l);
    float Se_r = S_r - tau_d_clip(base_r - S_l, TAU_D_CLIP_SCALE, c_r);
    float dS = Se_r - Se_l;

    float dSer_dH_l   =  c_r * (1.0f + dbase_dH_l);
    float dSer_dH_r   =  1.0f + (1.0f - c_r) * dbase_dH_r;
    float dSer_dbed_l =  c_r * grounded_l;
    float dSer_dbed_r =  (1.0f - c_r) * grounded_r;
    float dSel_dH_l   =  1.0f + (1.0f - c_l) * dbase_dH_l;
    float dSel_dH_r   =  c_l * (1.0f + dbase_dH_r);
    float dSel_dbed_l =  (1.0f - c_l) * grounded_l;
    float dSel_dbed_r =  c_l * grounded_r;

    jac.res = H_avg * dS * dx_inv;

    jac.d_H_l = 0.5f*dS*dx_inv + H_avg*(dSer_dH_l - dSel_dH_l)*dx_inv;
    jac.d_H_r = 0.5f*dS*dx_inv + H_avg*(dSer_dH_r - dSel_dH_r)*dx_inv;
    jac.d_bed_l = H_avg*(dSer_dbed_l - dSel_dbed_l)*dx_inv;
    jac.d_bed_r = H_avg*(dSer_dbed_r - dSel_dbed_r)*dx_inv;
    return jac;
}

__device__ __forceinline__
DualFloat get_tau_dx_dual(
    TauDxStencilDual s,
    float dx_inv,
    int i, int j,
    int ny, int nx) {
    TauDxJacobian jac = get_tau_dx_jac(s.get_primals(),dx_inv,i,j,ny,nx);
    return {jac.res,jac.apply_jvp(s.get_diffs())};
}

struct TauDyStencil {
    float H_t, H_b;
    float bed_t, bed_b;
    float phi_t, phi_b;
    float sigmoid_c;
};

struct TauDyStencilDual {
    DualFloat H_t, H_b;
    float bed_t, bed_b;
    float phi_t, phi_b;
    float sigmoid_c;

    __device__ __forceinline__
    TauDyStencil get_primals() const {
        return {H_t.v,H_b.v,bed_t,bed_b,phi_t,phi_b,sigmoid_c};
    }

    __device__ __forceinline__
    TauDyStencil get_diffs() const {
        return {H_t.d,H_b.d,0.0f,0.0f,0.0f,0.0f,0.0f};
    }

};

struct TauDyJacobian {
    float res;
    float d_H_t, d_H_b;
    float d_bed_t, d_bed_b;

    __device__ __forceinline__
    float apply_jvp(const TauDyStencil& dot) const {
        return d_H_t * dot.H_t +
	       d_H_b * dot.H_b;
    }
};

__device__ __forceinline__
TauDyJacobian get_tau_dy_jac(
    TauDyStencil s,
    float dx_inv,
    int i, int j,
    int ny, int nx) {

    TauDyJacobian jac = {0};
    if (i <= 0 || i >= ny) {
        return jac;
    }

    float H_avg = 0.5f*(s.H_t + s.H_b);
    float grounded_t = s.phi_t;
    float grounded_b = s.phi_b;

    float base_t = grounded_t * s.bed_t - (1.0f - grounded_t)*RHO_I_OVER_RHO_W*s.H_t;
    float base_b = grounded_b * s.bed_b - (1.0f - grounded_b)*RHO_I_OVER_RHO_W*s.H_b;

    float dbase_dH_t = -(1.0f - grounded_t)*RHO_I_OVER_RHO_W;
    float dbase_dH_b = -(1.0f - grounded_b)*RHO_I_OVER_RHO_W;

    float S_t = base_t + s.H_t;
    float S_b = base_b + s.H_b;

    // the part of each base above the other cell's surface does not count
    // (see get_tau_dx_jac)
    float c_t, c_b;
    float Se_t = S_t - tau_d_clip(base_t - S_b, TAU_D_CLIP_SCALE, c_t);
    float Se_b = S_b - tau_d_clip(base_b - S_t, TAU_D_CLIP_SCALE, c_b);
    float dS = Se_t - Se_b;

    float dSet_dH_t   =  1.0f + (1.0f - c_t) * dbase_dH_t;
    float dSet_dH_b   =  c_t * (1.0f + dbase_dH_b);
    float dSet_dbed_t =  (1.0f - c_t) * grounded_t;
    float dSet_dbed_b =  c_t * grounded_b;
    float dSeb_dH_t   =  c_b * (1.0f + dbase_dH_t);
    float dSeb_dH_b   =  1.0f + (1.0f - c_b) * dbase_dH_b;
    float dSeb_dbed_t =  c_b * grounded_t;
    float dSeb_dbed_b =  (1.0f - c_b) * grounded_b;

    jac.res = H_avg * dS * dx_inv;

    jac.d_H_t = 0.5f*dS*dx_inv + H_avg*(dSet_dH_t - dSeb_dH_t)*dx_inv;
    jac.d_H_b = 0.5f*dS*dx_inv + H_avg*(dSet_dH_b - dSeb_dH_b)*dx_inv;
    jac.d_bed_t = H_avg*(dSet_dbed_t - dSeb_dbed_t)*dx_inv;
    jac.d_bed_b = H_avg*(dSet_dbed_b - dSeb_dbed_b)*dx_inv;
    return jac;

}

__device__ __forceinline__
DualFloat get_tau_dy_dual(
    TauDyStencilDual s,
    float dx_inv,
    int i, int j,
    int ny, int nx) {
    TauDyJacobian jac = get_tau_dy_jac(s.get_primals(),dx_inv,i,j,ny,nx);
    return {jac.res,jac.apply_jvp(s.get_diffs())};
}


/*=========================================================
  ============== Zeta metric: coefficient fields ===========
  =========================================================*/
// Moments of the zeta-coordinate geometry for one cell (ZETA METRIC,
// common.cu). The slopes of the surface and of the ice base are centred
// differences over the two neighbours (one-sided at the domain edge), each
// neighbour column first shifted by the driving stress's clip so that rock
// standing above this cell's surface (or a column lying entirely below this
// cell's base) does not count: next to a wall the base slope is then
// bounded by ~H / dx, the distance over which the bed really meets the
// surface, instead of the relief of the wall.
__device__ __forceinline__ void zeta_column(
    const float* __restrict__ H, const float* __restrict__ bed, const float* __restrict__ phi,
    int i, int j, int ny, int nx, float s_c, float base_c, float& s_n, float& base_n)
{
    float H_n = get_cell(H,i,j,ny,nx);
    float g_n = get_cell(phi,i,j,ny,nx);
    base_n = g_n * get_cell(bed,i,j,ny,nx) - (1.0f - g_n) * RHO_I_OVER_RHO_W * H_n;
    s_n = base_n + H_n;
    float de;
    float shift = tau_d_clip(base_c - s_n, TAU_D_CLIP_SCALE, de)
                - tau_d_clip(base_n - s_c, TAU_D_CLIP_SCALE, de);
    base_n += shift;
    s_n += shift;
}

extern "C" __global__
void compute_zeta_metric(
    float* __restrict__ zm,
    const float* __restrict__ H,
    const float* __restrict__ bed,
    const float* __restrict__ phi,
    float n,
    float zeta_on,
    float dx,
    int ny, int nx,
    int stride, int halo
    )
{
    int j = blockIdx.x * stride + (threadIdx.x - halo);
    int i = blockIdx.y * stride + (threadIdx.y - halo);

    if (i < 0 || i >= ny || j < 0 || j >= nx) return;

    // interior threads only (see compute_grounded)
    bool is_active = (threadIdx.x >= halo && threadIdx.x < blockDim.x - halo) &&
                     (threadIdx.y >= halo && threadIdx.y < blockDim.y - halo);
    if (!is_active) return;

    int idx = i * nx + j;
    int nc = ny * nx;

    float acc[ZM_CHANNELS];
    for (int k = 0; k < ZM_CHANNELS; k++) acc[k] = 0.0f;

    if (zeta_on > 0.5f) {
        float H_c = get_cell(H,i,j,ny,nx);
        float g_c = get_cell(phi,i,j,ny,nx);
        float base_c = g_c * get_cell(bed,i,j,ny,nx) - (1.0f - g_c) * RHO_I_OVER_RHO_W * H_c;
        float s_c = base_c + H_c;

        int jl = max(j - 1, 0), jr = min(j + 1, nx - 1);
        int it = max(i - 1, 0), ib = min(i + 1, ny - 1);
        float s_l, b_l, s_r, b_r, s_t, b_t, s_b, b_b;
        zeta_column(H,bed,phi,i,jl,ny,nx,s_c,base_c,s_l,b_l);
        zeta_column(H,bed,phi,i,jr,ny,nx,s_c,base_c,s_r,b_r);
        zeta_column(H,bed,phi,it,j,ny,nx,s_c,base_c,s_t,b_t);
        zeta_column(H,bed,phi,ib,j,ny,nx,s_c,base_c,s_b,b_b);

        // y increases with decreasing row index (BED METRIC, common.cu)
        float inv_x = (jr > jl) ? 1.0f / ((float)(jr - jl) * dx) : 0.0f;
        float inv_y = (ib > it) ? 1.0f / ((float)(ib - it) * dx) : 0.0f;
        float gsx = (s_r - s_l) * inv_x, gsy = (s_t - s_b) * inv_y;
        float gbx = (b_r - b_l) * inv_x, gby = (b_t - b_b) * inv_y;

        float c_1 = __powf(1.0f / (n + 2.0f),2.0f * n / (n + 1.0f)) * (2.0f * n + 1.0f);
        // sqrt(c_1) phi'(zeta) = psi0 zeta^n; the 1/H_eff of psi is applied by
        // zeta_scale with the thickness in use (ZETA METRIC, common.cu)
        float psi0 = -sqrtf(c_1) * (n + 2.0f);

        // 8-point Gauss-Legendre on zeta in [0,1]: exact to degree 15, the
        // integrands are of degree 2n + 4 (10 for n = 3)
        const float xq[8] = {0.01985507f, 0.10166676f, 0.23723380f, 0.40828268f,
                             0.59171732f, 0.76276620f, 0.89833324f, 0.98014493f};
        const float wq[8] = {0.05061427f, 0.11119052f, 0.15685332f, 0.18134189f,
                             0.18134189f, 0.15685332f, 0.11119052f, 0.05061427f};

        float Q0x = 0, Q0y = 0, Q1x = 0, Q1y = 0;
        float QQxx = 0, QQxy = 0, QQyy = 0;
        float G0 = 0, G1 = 0, G2 = 0;
        float GQ0x = 0, GQ0y = 0, GQ1x = 0, GQ1y = 0;
        float GQQxx = 0, GQQxy = 0, GQQyy = 0;
        for (int k = 0; k < 8; k++) {
            float zt = xq[k], w = wq[k];
            float ztn = __powf(zt, n);
            float ph = (1.0f - (n + 2.0f) * ztn * zt) / (n + 1.0f);
            float ps = psi0 * ztn;
            float gx = (1.0f - zt) * gsx + zt * gbx;
            float gy = (1.0f - zt) * gsy + zt * gby;
            float qx = ps * gx, qy = ps * gy;
            float gg = gx * gx + gy * gy;
            Q0x += w * qx;            Q0y += w * qy;
            Q1x += w * ph * qx;       Q1y += w * ph * qy;
            QQxx += w * qx * qx;      QQxy += w * qx * qy;      QQyy += w * qy * qy;
            G0 += w * gg;             G1 += w * ph * gg;        G2 += w * ph * ph * gg;
            GQ0x += w * gg * qx;      GQ0y += w * gg * qy;
            GQ1x += w * ph * gg * qx; GQ1y += w * ph * gg * qy;
            GQQxx += w * gg * qx * qx; GQQxy += w * gg * qx * qy; GQQyy += w * gg * qy * qy;
        }
        // combine into the coefficients of N (ZETA METRIC, common.cu)
        acc[0] = Q0x;                      acc[1] = Q0y;
        acc[2] = 0.5f * (Q0x + GQ0x);      acc[3] = 0.5f * (Q0y + GQ0y);
        acc[4] = Q1x;                      acc[5] = Q1y;
        acc[6] = 0.5f * (Q1x + GQ1x);      acc[7] = 0.5f * (Q1y + GQ1y);
        acc[8]  = 0.5f * QQxx + 0.25f * QQyy + 0.25f * GQQxx;
        acc[9]  = 0.5f * QQxy + 0.5f * GQQxy;
        acc[10] = 0.5f * QQyy + 0.25f * QQxx + 0.25f * GQQyy;
        acc[11] = G0;  acc[12] = G1;  acc[13] = G2;
    }
    for (int k = 0; k < ZM_CHANNELS; k++) zm[k * nc + idx] = acc[k];
}
