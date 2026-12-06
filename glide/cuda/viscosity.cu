extern "C" __global__
void compute_grounded(
    float* __restrict__ grounded,
    const float* __restrict__ H,
    const float* __restrict__ depth,
    float sigmoid_c,
    float relaxation_parameter,
    int ny, int nx,
    int stride, int halo
    )
{
    int j = blockIdx.x * stride + (threadIdx.x - halo);
    int i = blockIdx.y * stride + (threadIdx.y - halo);    

    if (i < 0 || i >= ny || j<0 || j >= nx) return;

    // Tiles overlap by the halo, so halo threads must not write: with
    // relaxation_parameter > 0 the update reads the old value in place and a
    // cell written by two blocks would be relaxed once or twice in launch
    // order (non-deterministic). Same interior test as vanka / residuals.
    bool is_active = (threadIdx.x >= halo && threadIdx.x < blockDim.x - halo) &&
                     (threadIdx.y >= halo && threadIdx.y < blockDim.y - halo);
    if (!is_active) return;

    float H_c = get_cell(H,i,j,ny,nx);
    float depth_c = get_cell(depth,i,j,ny,nx);
    float grounded_old = grounded[i * nx + j];
    grounded[i * nx + j] = (1.0f - relaxation_parameter) * get_grounded(H_c,depth_c,sigmoid_c) + relaxation_parameter * grounded_old;
}

extern "C" __global__
void compute_flotation_fraction(
    float* __restrict__ xi,
    float* __restrict__ dxi_dH,
    const float* __restrict__ H,
    const float* __restrict__ depth,
    float water_fraction,
    float N_floor_H,
    float N_scale_H,
    float sigmoid_c,
    float relaxation_parameter,
    int ny, int nx,
    int stride, int halo
    )
{
    int j = blockIdx.x * stride + (threadIdx.x - halo);
    int i = blockIdx.y * stride + (threadIdx.y - halo);    

    if (i < 0 || i >= ny || j<0 || j >= nx) return;

    // interior threads only (see compute_grounded)
    bool is_active = (threadIdx.x >= halo && threadIdx.x < blockDim.x - halo) &&
                     (threadIdx.y >= halo && threadIdx.y < blockDim.y - halo);
    if (!is_active) return;

    float H_c = get_cell(H,i,j,ny,nx);
    float depth_c = get_cell(depth,i,j,ny,nx);
    float xi_old = xi[i * nx + j];

    // xi_f = N / (rho_i g H): the flotation fraction (0 afloat, 1 on dry land)
    float xi_f = get_flotation_fraction(H_c, depth_c);
    float dxi_f = (xi_f > 0.0f && xi_f < 1.0f)
        ? (1.0f - xi_f) / fmaxf(H_c, FLOTATION_H_MIN) : 0.0f;
    // Water pressure p_w = max(p_ocean, f p_i) (sliding.water_fraction), so
    // N / p_i = min(xi_f, 1 - f): the ocean sets N only within 1 - f of
    // flotation. f = 0 never clamps. A uniform f on land only rescales beta.
    if (xi_f > 1.0f - water_fraction) {
        xi_f = 1.0f - water_fraction;
        dxi_f = 0.0f;
    }
    // The drag's effective-pressure factor (sliding.N_scale_H, sliding.N_floor_H):
    //   N_scale_H = 0  normalized, xi = N / (rho_i g H)   (thickness-insensitive on land)
    //   N_scale_H > 0  dimensional with a floor, xi = N* / (rho_i g N_scale_H),
    //                  N* = xi_f rho_i g (H + N_floor_H): N itself on thick ice, bounded
    //                  below by rho_i g N_floor_H on thin grounded ice, 0 at flotation;
    //                  N_scale_H is a pure unit scale (degenerate with beta).
    float xi_new = xi_f, dxi_new = dxi_f;
    if (N_scale_H > 0.0f) {
        float s = (fmaxf(H_c, 0.0f) + N_floor_H) / N_scale_H;
        xi_new = xi_f * s;
        dxi_new = dxi_f * s + xi_f / N_scale_H;
    }

    xi[i * nx + j] = (1.0f - relaxation_parameter) * xi_new + relaxation_parameter * xi_old;

    // d xi / dH of the UNRELAXED fraction: xi = 1 - depth/(r H) on grounded
    // marine ice gives (1 - xi)/H; zero where xi is clipped (0 or 1). Stored
    // as a field because the formula holds for a uniformly grounded cell
    // only: a coarse cell averaging floating and grounded children has a
    // fractional xi near 0 for which (1 - xi)/H ~ 1/H is both wrong and
    // maximal, and with a large beta that makes the coarse adjoint smoother
    // unstable. The multigrid restricts this field alongside xi instead.
    dxi_dH[i * nx + j] = dxi_new;
}

// Bed metric of the sliding law (see BED METRIC in common.cu): the area
// factor J and h = grad(bed) grad(bed)^T at the cell centre, from the centred
// difference of the bed. The only place sliding.metric is read: off writes
// the flat-bed values, which reproduce the horizontal-only drag exactly.
extern "C" __global__
void compute_bed_metric(
    float* __restrict__ met_J,
    float* __restrict__ met_xx,
    float* __restrict__ met_xy,
    float* __restrict__ met_yy,
    const float* __restrict__ bed,
    float metric_on,
    float dx,
    int ny, int nx,
    int stride, int halo
    )
{
    int j = blockIdx.x * stride + (threadIdx.x - halo);
    int i = blockIdx.y * stride + (threadIdx.y - halo);

    if (i < 0 || i >= ny || j<0 || j >= nx) return;

    bool is_active = (threadIdx.x >= halo && threadIdx.x < blockDim.x - halo) &&
                     (threadIdx.y >= halo && threadIdx.y < blockDim.y - halo);
    if (!is_active) return;

    float bx = 0.0f, by = 0.0f;
    if (metric_on > 0.5f) {
        // get_cell clamps, so the difference is one-sided on the domain edge:
        // divide by the distance actually spanned
        // (a one-cell-wide grid spans nothing and has no slope)
        int span_x = min(j + 1, nx - 1) - max(j - 1, 0);
        int span_y = min(i + 1, ny - 1) - max(i - 1, 0);
        if (span_x > 0) bx = (get_cell(bed,i,j+1,ny,nx) - get_cell(bed,i,j-1,ny,nx)) / (dx * (float)span_x);
        // y increases with decreasing row index
        if (span_y > 0) by = (get_cell(bed,i-1,j,ny,nx) - get_cell(bed,i+1,j,ny,nx)) / (dx * (float)span_y);
    }

    int idx = i * nx + j;
    met_J[idx]  = sqrtf(1.0f + bx*bx + by*by);
    met_xx[idx] = bx*bx;
    met_xy[idx] = bx*by;
    met_yy[idx] = by*by;
}

extern "C" __global__
void compute_calving_flag(
    float* __restrict__ psi,
    float* __restrict__ dpsi_dH,
    float* __restrict__ dpsi_dbed,
    const float* __restrict__ H,
    const float* __restrict__ depth,
    float sigmoid_c,
    const float* __restrict__ q,
    const float* __restrict__ h0,
    float H_float_min,
    float relaxation_parameter,
    int ny, int nx,
    int stride, int halo
    )
{
    int j = blockIdx.x * stride + (threadIdx.x - halo);
    int i = blockIdx.y * stride + (threadIdx.y - halo);

    if (i < 0 || i >= ny || j<0 || j >= nx) return;

    // interior threads only (see compute_grounded)
    bool is_active = (threadIdx.x >= halo && threadIdx.x < blockDim.x - halo) &&
                     (threadIdx.y >= halo && threadIdx.y < blockDim.y - halo);
    if (!is_active) return;

    float H_c = get_cell(H,i,j,ny,nx);
    float depth_c = get_cell(depth,i,j,ny,nx);
    float q_c = get_cell(q,i,j,ny,nx);
    float h0_c = get_cell(h0,i,j,ny,nx);
    float psi_old = psi[i * nx + j];
    psi[i * nx + j] = (1.0f - relaxation_parameter) * get_calving_flag(H_c,depth_c,sigmoid_c,q_c,h0_c,H_float_min) + relaxation_parameter * psi_old;
    float dH, db;
    get_calving_flag_derivs(H_c,depth_c,sigmoid_c,q_c,h0_c,H_float_min,dH,db);
    dpsi_dH[i * nx + j] = dH;
    dpsi_dbed[i * nx + j] = db;
}


/*==================================================
  ================ VISCOSITY =======================
  ==================================================*/
template <int H, int W>
__device__ void populate_viscosity(
    DualFloat (&eta_local)[H][W],
    int bi, int bj,
    int i, int j,
    const float* __restrict__ u,
    const float* __restrict__ v,
    const float* __restrict__ d_u,
    const float* __restrict__ d_v,
    const float* __restrict__ B,
    float n, float eps_reg, float dx,
    int ny, int nx){

    float dx_inv = 1.0f/dx;
    float glen_exp = (1.0f - n)/(2.0f * n);

    // Cell viscosity
    DualFloat u_l = get_vfacet(u, d_u, i, j, ny, nx);
    DualFloat u_r = get_vfacet(u, d_u, i, j + 1, ny, nx);
    DualFloat v_t = get_hfacet(v, d_v, i, j, ny, nx);
    DualFloat v_b = get_hfacet(v, d_v, i + 1, j, ny, nx);

    DualFloat dudx = (u_r - u_l)*dx_inv;
    DualFloat dvdy = (v_t - v_b)*dx_inv;

    float tl_mask = i > 0 && j > 0;
    DualFloat u_tl = get_vfacet(u, d_u, i - 1, j, ny, nx);
    DualFloat v_lt = get_hfacet(v, d_v, i, j - 1, ny, nx);
    DualFloat eps_xy_tl = 0.5f*((u_tl - u_l)*dx_inv + (v_t - v_lt)*dx_inv)*tl_mask;

    float tr_mask = i > 0 && j < (nx - 1);
    DualFloat u_tr = get_vfacet(u, d_u, i - 1, j + 1, ny, nx);
    DualFloat v_rt = get_hfacet(v, d_v, i, j + 1, ny, nx);
    DualFloat eps_xy_tr = 0.5f*((u_tr - u_r)*dx_inv + (v_rt - v_t)*dx_inv)*tr_mask;

    float bl_mask = i < (ny - 1) && j > 0;
    DualFloat u_bl = get_vfacet(u, d_u, i + 1, j, ny, nx);
    DualFloat v_lb = get_hfacet(v, d_v, i + 1, j - 1, ny, nx);
    DualFloat eps_xy_bl = 0.5f*((u_l - u_bl)*dx_inv + (v_b - v_lb)*dx_inv)*bl_mask;

    float br_mask = i < (ny - 1) && j < (nx - 1);
    DualFloat u_br = get_vfacet(u, d_u, i + 1, j + 1, ny, nx);
    DualFloat v_rb = get_hfacet(v, d_v, i + 1, j + 1, ny, nx);
    DualFloat eps_xy_br = 0.5f*((u_r - u_br)*dx_inv + (v_rb - v_b)*dx_inv)*br_mask;

    DualFloat eps_xy2_bar = 0.25f*(eps_xy_tl*eps_xy_tl + eps_xy_tr*eps_xy_tr + eps_xy_bl*eps_xy_bl + eps_xy_br*eps_xy_br);

    DualFloat eps_II_c = dudx*dudx + dvdy*dvdy + dudx*dvdy + eps_xy2_bar + eps_reg;

    DualFloat eta = 0.5f*get_cell(B,i,j,ny,nx)*__powf(eps_II_c,glen_exp);

    eta_local[bi][bj] = eta;


}

template <int H, int W>
__device__ void populate_viscosity(
    float (&eta_local)[H][W],
    int bi, int bj,
    int i, int j,
    const float* __restrict__ u,
    const float* __restrict__ v,
    const float* __restrict__ B,
    float n, float eps_reg, float dx,
    int ny, int nx){

    float dx_inv = 1.0f/dx;
    float glen_exp = (1.0f - n)/(2.0f * n);

    // Cell viscosity
    float u_l = get_vfacet(u, i, j, ny, nx);
    float u_r = get_vfacet(u, i, j + 1, ny, nx);
    float v_t = get_hfacet(v, i, j, ny, nx);
    float v_b = get_hfacet(v, i + 1, j, ny, nx);

    float dudx = (u_r - u_l)*dx_inv;
    float dvdy = (v_t - v_b)*dx_inv;

    float tl_mask = i > 0 && j > 0;
    float u_tl = get_vfacet(u, i - 1, j, ny, nx);
    float v_lt = get_hfacet(v, i, j - 1, ny, nx);
    float eps_xy_tl = 0.5f*((u_tl - u_l)*dx_inv + (v_t - v_lt)*dx_inv)*tl_mask;

    float tr_mask = i > 0 && j < (nx - 1);
    float u_tr = get_vfacet(u, i - 1, j + 1, ny, nx);
    float v_rt = get_hfacet(v, i, j + 1, ny, nx);
    float eps_xy_tr = 0.5f*((u_tr - u_r)*dx_inv + (v_rt - v_t)*dx_inv)*tr_mask;

    float bl_mask = i < (ny - 1) && j > 0;
    float u_bl = get_vfacet(u, i + 1, j, ny, nx);
    float v_lb = get_hfacet(v, i + 1, j - 1, ny, nx);
    float eps_xy_bl = 0.5f*((u_l - u_bl)*dx_inv + (v_b - v_lb)*dx_inv)*bl_mask;

    float br_mask = i < (ny - 1) && j < (nx - 1);
    float u_br = get_vfacet(u, i + 1, j + 1, ny, nx);
    float v_rb = get_hfacet(v, i + 1, j + 1, ny, nx);
    float eps_xy_br = 0.5f*((u_r - u_br)*dx_inv + (v_rb - v_b)*dx_inv)*br_mask;

    float eps_xy2_bar = 0.25f*(eps_xy_tl*eps_xy_tl + eps_xy_tr*eps_xy_tr + eps_xy_bl*eps_xy_bl + eps_xy_br*eps_xy_br);

    float eps_II_c = dudx*dudx + dvdy*dvdy + dudx*dvdy + eps_xy2_bar + eps_reg;

    eta_local[bi][bj] = 0.5f*get_cell(B,i,j,ny,nx)*__powf(eps_II_c,glen_exp);


}

// Two-field (MOLHO) viscosity: the depth-averaged squared invariant picks up
// the deformational membrane terms (weighted by K_1 = int phi^2 dsigma) and
// the vertical shear term (weighted by K_2 = c_1*S_1/4, which contains the
// plug/no-slip limit renormalization).
template <int TH, int TW>
__device__ void populate_viscosity(
    float (&eta_local)[TH][TW],
    int bi, int bj,
    int i, int j,
    const float* __restrict__ u,
    const float* __restrict__ v,
    const float* __restrict__ ud,
    const float* __restrict__ vd,
    const float* __restrict__ H,
    const float* __restrict__ B,
    const float* __restrict__ zm,
    float (&zs_local)[8][TH][TW],
    float n, float eps_reg, float H_reg, float dx,
    int ny, int nx){

    float dx_inv = 1.0f/dx;
    float glen_exp = (1.0f - n)/(2.0f * n);

    float K_1 = 1.0f / (2.0f * n + 3.0f);
    float S_1 = (n + 2.0f) * (n + 2.0f) / (2.0f * n + 1.0f);
    float c_1 = __powf(1.0f / (n + 2.0f),2.0f * n / (n + 1.0f)) * (2.0f * n + 1.0f);
    float K_2 = c_1 * S_1 / 4.0f;

    // Mean-velocity membrane terms
    float u_l = get_vfacet(u, i, j, ny, nx);
    float u_r = get_vfacet(u, i, j + 1, ny, nx);
    float v_t = get_hfacet(v, i, j, ny, nx);
    float v_b = get_hfacet(v, i + 1, j, ny, nx);

    float dudx = (u_r - u_l)*dx_inv;
    float dvdy = (v_t - v_b)*dx_inv;

    float tl_mask = i > 0 && j > 0;
    float u_tl = get_vfacet(u, i - 1, j, ny, nx);
    float v_lt = get_hfacet(v, i, j - 1, ny, nx);
    float eps_xy_tl = 0.5f*((u_tl - u_l)*dx_inv + (v_t - v_lt)*dx_inv)*tl_mask;

    float tr_mask = i > 0 && j < (nx - 1);
    float u_tr = get_vfacet(u, i - 1, j + 1, ny, nx);
    float v_rt = get_hfacet(v, i, j + 1, ny, nx);
    float eps_xy_tr = 0.5f*((u_tr - u_r)*dx_inv + (v_rt - v_t)*dx_inv)*tr_mask;

    float bl_mask = i < (ny - 1) && j > 0;
    float u_bl = get_vfacet(u, i + 1, j, ny, nx);
    float v_lb = get_hfacet(v, i + 1, j - 1, ny, nx);
    float eps_xy_bl = 0.5f*((u_l - u_bl)*dx_inv + (v_b - v_lb)*dx_inv)*bl_mask;

    float br_mask = i < (ny - 1) && j < (nx - 1);
    float u_br = get_vfacet(u, i + 1, j + 1, ny, nx);
    float v_rb = get_hfacet(v, i + 1, j + 1, ny, nx);
    float eps_xy_br = 0.5f*((u_r - u_br)*dx_inv + (v_rb - v_b)*dx_inv)*br_mask;

    float eps_xy2_bar = 0.25f*(eps_xy_tl*eps_xy_tl + eps_xy_tr*eps_xy_tr + eps_xy_bl*eps_xy_bl + eps_xy_br*eps_xy_br);

    float eps_II_c = dudx*dudx + dvdy*dvdy + dudx*dvdy + eps_xy2_bar;

#if GLIDE_MOLHO
    // Deformational membrane terms, same gathers on (ud,vd)
    float ud_l = get_vfacet(ud, i, j, ny, nx);
    float ud_r = get_vfacet(ud, i, j + 1, ny, nx);
    float vd_t = get_hfacet(vd, i, j, ny, nx);
    float vd_b = get_hfacet(vd, i + 1, j, ny, nx);

    float duddx = (ud_r - ud_l)*dx_inv;
    float dvddy = (vd_t - vd_b)*dx_inv;

    float ud_tl = get_vfacet(ud, i - 1, j, ny, nx);
    float vd_lt = get_hfacet(vd, i, j - 1, ny, nx);
    float epsd_xy_tl = 0.5f*((ud_tl - ud_l)*dx_inv + (vd_t - vd_lt)*dx_inv)*tl_mask;

    float ud_tr = get_vfacet(ud, i - 1, j + 1, ny, nx);
    float vd_rt = get_hfacet(vd, i, j + 1, ny, nx);
    float epsd_xy_tr = 0.5f*((ud_tr - ud_r)*dx_inv + (vd_rt - vd_t)*dx_inv)*tr_mask;

    float ud_bl = get_vfacet(ud, i + 1, j, ny, nx);
    float vd_lb = get_hfacet(vd, i + 1, j - 1, ny, nx);
    float epsd_xy_bl = 0.5f*((ud_l - ud_bl)*dx_inv + (vd_b - vd_lb)*dx_inv)*bl_mask;

    float ud_br = get_vfacet(ud, i + 1, j + 1, ny, nx);
    float vd_rb = get_hfacet(vd, i + 1, j + 1, ny, nx);
    float epsd_xy_br = 0.5f*((ud_r - ud_br)*dx_inv + (vd_rb - vd_b)*dx_inv)*br_mask;

    float epsd_xy2_bar = 0.25f*(epsd_xy_tl*epsd_xy_tl + epsd_xy_tr*epsd_xy_tr + epsd_xy_bl*epsd_xy_bl + epsd_xy_br*epsd_xy_br);

    float epsd_II_c = duddx*duddx + dvddy*dvddy + duddx*dvddy + epsd_xy2_bar;

    // Vertical shear: interpolate squared facet values, cell's own H only.
    // 1/H^2 is regularized to 1/(H^2 + H_reg^2), consistent with the
    // eta*H/(H^2 + H_reg^2) form of the shear residual.
    float H_c = get_cell(H,i,j,ny,nx);
    float shear2_c = 0.5f*(ud_l*ud_l + ud_r*ud_r + vd_t*vd_t + vd_b*vd_b)/(H_c*H_c + H_reg*H_reg + 1e-10f);

    // Zeta metric (common.cu): extra invariant N = grad . strain / 2, and
    // the stresses 2 eta H dN/d(strain) for the residual rows. The floor at
    // zero only guards roundoff: the sum is non-negative by construction.
    float zdh1;
    ZetaMoments zmc = zeta_scale(get_zeta_moments(zm,i,j,ny,nx), zeta_h1(H_c, H_reg, zdh1));
    ZetaStrain ze = {dudx, dvdy, 0.25f*(eps_xy_tl + eps_xy_tr + eps_xy_bl + eps_xy_br),
                     duddx, dvddy, 0.25f*(epsd_xy_tl + epsd_xy_tr + epsd_xy_bl + epsd_xy_br),
                     0.5f*(ud_l + ud_r), 0.5f*(vd_t + vd_b)};
    ZetaStrain zg = zeta_metric_grad(zmc, ze);

    float eps_II_bar = fmaxf(eps_II_c + K_1 * epsd_II_c + K_2 * shear2_c + 0.5f*zeta_dot(zg,ze), 0.0f) + eps_reg;
    float eta = 0.5f*get_cell(B,i,j,ny,nx)*__powf(eps_II_bar,glen_exp);
    eta_local[bi][bj] = eta;

    float zga[8];
    zeta_to_array(zg, zga);
    float zw = (i >= 0 && i < ny && j >= 0 && j < nx) ? 2.0f * eta * H_c : 0.0f;
    for (int k = 0; k < 8; k++) zs_local[k][bi][bj] = zw * zga[k];
#else
    // SSA build: ud = vd = 0 identically, deformational terms vanish
    float eps_II_bar = eps_II_c + eps_reg;
    eta_local[bi][bj] = 0.5f*get_cell(B,i,j,ny,nx)*__powf(eps_II_bar,glen_exp);
#endif


}

// Two-field (MOLHO) dual viscosity for the JVP: directional derivative in
// all five state directions (d_u, d_v, d_ud, d_vd, d_H), including the H
// dependence of the shear invariant through 1/(H^2 + H_reg^2).
template <int TH, int TW>
__device__ void populate_viscosity(
    DualFloat (&eta_local)[TH][TW],
    int bi, int bj,
    int i, int j,
    const float* __restrict__ u,
    const float* __restrict__ v,
    const float* __restrict__ ud,
    const float* __restrict__ vd,
    const float* __restrict__ H,
    const float* __restrict__ d_u,
    const float* __restrict__ d_v,
    const float* __restrict__ d_ud,
    const float* __restrict__ d_vd,
    const float* __restrict__ d_H,
    const float* __restrict__ B,
    const float* __restrict__ zm,
    DualFloat (&zs_local)[8][TH][TW],
    float n, float eps_reg, float H_reg, float dx,
    int ny, int nx){

    float dx_inv = 1.0f/dx;
    float glen_exp = (1.0f - n)/(2.0f * n);

    float K_1 = 1.0f / (2.0f * n + 3.0f);
    float S_1 = (n + 2.0f) * (n + 2.0f) / (2.0f * n + 1.0f);
    float c_1 = __powf(1.0f / (n + 2.0f),2.0f * n / (n + 1.0f)) * (2.0f * n + 1.0f);
    float K_2 = c_1 * S_1 / 4.0f;

    // Mean-velocity membrane terms
    DualFloat u_l = get_vfacet(u, d_u, i, j, ny, nx);
    DualFloat u_r = get_vfacet(u, d_u, i, j + 1, ny, nx);
    DualFloat v_t = get_hfacet(v, d_v, i, j, ny, nx);
    DualFloat v_b = get_hfacet(v, d_v, i + 1, j, ny, nx);

    DualFloat dudx = (u_r - u_l)*dx_inv;
    DualFloat dvdy = (v_t - v_b)*dx_inv;

    float tl_mask = i > 0 && j > 0;
    DualFloat u_tl = get_vfacet(u, d_u, i - 1, j, ny, nx);
    DualFloat v_lt = get_hfacet(v, d_v, i, j - 1, ny, nx);
    DualFloat eps_xy_tl = 0.5f*((u_tl - u_l)*dx_inv + (v_t - v_lt)*dx_inv)*tl_mask;

    float tr_mask = i > 0 && j < (nx - 1);
    DualFloat u_tr = get_vfacet(u, d_u, i - 1, j + 1, ny, nx);
    DualFloat v_rt = get_hfacet(v, d_v, i, j + 1, ny, nx);
    DualFloat eps_xy_tr = 0.5f*((u_tr - u_r)*dx_inv + (v_rt - v_t)*dx_inv)*tr_mask;

    float bl_mask = i < (ny - 1) && j > 0;
    DualFloat u_bl = get_vfacet(u, d_u, i + 1, j, ny, nx);
    DualFloat v_lb = get_hfacet(v, d_v, i + 1, j - 1, ny, nx);
    DualFloat eps_xy_bl = 0.5f*((u_l - u_bl)*dx_inv + (v_b - v_lb)*dx_inv)*bl_mask;

    float br_mask = i < (ny - 1) && j < (nx - 1);
    DualFloat u_br = get_vfacet(u, d_u, i + 1, j + 1, ny, nx);
    DualFloat v_rb = get_hfacet(v, d_v, i + 1, j + 1, ny, nx);
    DualFloat eps_xy_br = 0.5f*((u_r - u_br)*dx_inv + (v_rb - v_b)*dx_inv)*br_mask;

    DualFloat eps_xy2_bar = 0.25f*(eps_xy_tl*eps_xy_tl + eps_xy_tr*eps_xy_tr + eps_xy_bl*eps_xy_bl + eps_xy_br*eps_xy_br);

    DualFloat eps_II_c = dudx*dudx + dvdy*dvdy + dudx*dvdy + eps_xy2_bar;

#if GLIDE_MOLHO
    // Deformational membrane terms
    DualFloat ud_l = get_vfacet(ud, d_ud, i, j, ny, nx);
    DualFloat ud_r = get_vfacet(ud, d_ud, i, j + 1, ny, nx);
    DualFloat vd_t = get_hfacet(vd, d_vd, i, j, ny, nx);
    DualFloat vd_b = get_hfacet(vd, d_vd, i + 1, j, ny, nx);

    DualFloat duddx = (ud_r - ud_l)*dx_inv;
    DualFloat dvddy = (vd_t - vd_b)*dx_inv;

    DualFloat ud_tl = get_vfacet(ud, d_ud, i - 1, j, ny, nx);
    DualFloat vd_lt = get_hfacet(vd, d_vd, i, j - 1, ny, nx);
    DualFloat epsd_xy_tl = 0.5f*((ud_tl - ud_l)*dx_inv + (vd_t - vd_lt)*dx_inv)*tl_mask;

    DualFloat ud_tr = get_vfacet(ud, d_ud, i - 1, j + 1, ny, nx);
    DualFloat vd_rt = get_hfacet(vd, d_vd, i, j + 1, ny, nx);
    DualFloat epsd_xy_tr = 0.5f*((ud_tr - ud_r)*dx_inv + (vd_rt - vd_t)*dx_inv)*tr_mask;

    DualFloat ud_bl = get_vfacet(ud, d_ud, i + 1, j, ny, nx);
    DualFloat vd_lb = get_hfacet(vd, d_vd, i + 1, j - 1, ny, nx);
    DualFloat epsd_xy_bl = 0.5f*((ud_l - ud_bl)*dx_inv + (vd_b - vd_lb)*dx_inv)*bl_mask;

    DualFloat ud_br = get_vfacet(ud, d_ud, i + 1, j + 1, ny, nx);
    DualFloat vd_rb = get_hfacet(vd, d_vd, i + 1, j + 1, ny, nx);
    DualFloat epsd_xy_br = 0.5f*((ud_r - ud_br)*dx_inv + (vd_rb - vd_b)*dx_inv)*br_mask;

    DualFloat epsd_xy2_bar = 0.25f*(epsd_xy_tl*epsd_xy_tl + epsd_xy_tr*epsd_xy_tr + epsd_xy_bl*epsd_xy_bl + epsd_xy_br*epsd_xy_br);

    DualFloat epsd_II_c = duddx*duddx + dvddy*dvddy + duddx*dvddy + epsd_xy2_bar;

    // Vertical shear, including the H leg through 1/(H^2 + H_reg^2)
    DualFloat H_c = get_cell(H,d_H,i,j,ny,nx);
    DualFloat den = H_c*H_c + (H_reg*H_reg + 1e-10f);
    DualFloat inv_den = {1.0f/den.v, -den.d/(den.v*den.v)};
    DualFloat shear2_c = 0.5f*(ud_l*ud_l + ud_r*ud_r + vd_t*vd_t + vd_b*vd_b)*inv_den;

    // Zeta metric (common.cu): the coefficients are frozen, so N is quadratic
    // and its gradient linear in the strains - the direction leg is the same
    // linear map applied to the strain perturbation.
    float zdh1;
    float zh1 = zeta_h1(H_c.v, H_reg, zdh1);
    ZetaMoments zraw = get_zeta_moments(zm,i,j,ny,nx);
    ZetaMoments zmc = zeta_scale(zraw, zh1);
    ZetaStrain ze = {dudx.v, dvdy.v, 0.25f*(eps_xy_tl.v + eps_xy_tr.v + eps_xy_bl.v + eps_xy_br.v),
                     duddx.v, dvddy.v, 0.25f*(epsd_xy_tl.v + epsd_xy_tr.v + epsd_xy_bl.v + epsd_xy_br.v),
                     0.5f*(ud_l.v + ud_r.v), 0.5f*(vd_t.v + vd_b.v)};
    ZetaStrain zd = {dudx.d, dvdy.d, 0.25f*(eps_xy_tl.d + eps_xy_tr.d + eps_xy_bl.d + eps_xy_br.d),
                     duddx.d, dvddy.d, 0.25f*(epsd_xy_tl.d + epsd_xy_tr.d + epsd_xy_bl.d + epsd_xy_br.d),
                     0.5f*(ud_l.d + ud_r.d), 0.5f*(vd_t.d + vd_b.d)};
    ZetaStrain zg = zeta_metric_grad(zmc, ze);
    ZetaStrain zgd = zeta_metric_grad(zmc, zd);
    // H leg: the coefficients carry 1/H_eff (Q, Y) and 1/H_eff^2 (P)
    float zh1_d = zdh1 * H_c.d;
    ZetaStrain zgh = zeta_metric_grad(zeta_dscale(zraw, zh1), ze);
    DualFloat zN = {0.5f*zeta_dot(zg,ze), zeta_dot(zg,zd) + 0.5f * zh1_d * zeta_dot(zgh,ze)};

    DualFloat eps_II_pos = eps_II_c + K_1*epsd_II_c + K_2*shear2_c + zN;
    if (eps_II_pos.v < 0.0f) eps_II_pos = {0.0f, 0.0f};     // roundoff guard, as in the primal
    DualFloat eps_II_bar = eps_II_pos + eps_reg;
    DualFloat eta = 0.5f*get_cell(B,i,j,ny,nx)*__powf(eps_II_bar,glen_exp);
    eta_local[bi][bj] = eta;

    float zga[8], zgda[8];
    float zgha[8];
    zeta_to_array(zg, zga);
    zeta_to_array(zgd, zgda);
    zeta_to_array(zgh, zgha);
    for (int k = 0; k < 8; k++) zgda[k] += zh1_d * zgha[k];
    DualFloat zw = 2.0f * (eta * H_c);
    if (!(i >= 0 && i < ny && j >= 0 && j < nx)) zw = {0.0f, 0.0f};
    for (int k = 0; k < 8; k++) zs_local[k][bi][bj] = {zw.v * zga[k], zw.d * zga[k] + zw.v * zgda[k]};
#else
    // SSA build: ud = vd = 0 identically (and their perturbation legs feed
    // identity rows only), deformational terms vanish
    DualFloat eps_II_bar = eps_II_c + eps_reg;
    eta_local[bi][bj] = 0.5f*get_cell(B,i,j,ny,nx)*__powf(eps_II_bar,glen_exp);
#endif
}

// Two-field (MOLHO) viscosity for the VJP: eta.d is the directional
// derivative in the lambda direction over the FOUR VELOCITY FIELDS ONLY
// (the H direction is deliberately excluded — the velocity stress block is
// handled by the self-adjointness trick, while the eta(H) chain is
// transposed explicitly). d(eta)/d(H_c) is emitted separately into
// deta_dH_local for those explicit H-column scatters.
template <int TH, int TW>
__device__ void populate_viscosity_vjp(
    DualFloat (&eta_local)[TH][TW],
    float (&deta_dH_local)[TH][TW],
    int bi, int bj,
    int i, int j,
    const float* __restrict__ u,
    const float* __restrict__ v,
    const float* __restrict__ ud,
    const float* __restrict__ vd,
    const float* __restrict__ H,
    const float* __restrict__ lam_u,
    const float* __restrict__ lam_v,
    const float* __restrict__ lam_ud,
    const float* __restrict__ lam_vd,
    const float* __restrict__ B,
    const float* __restrict__ zm,
    DualFloat (&zs_local)[8][TH][TW],
    float (&zgl_local)[TH][TW],
    float (&zhl_local)[TH][TW],
    float n, float eps_reg, float H_reg, float dx,
    int ny, int nx){

    float dx_inv = 1.0f/dx;
    float glen_exp = (1.0f - n)/(2.0f * n);

    float K_1 = 1.0f / (2.0f * n + 3.0f);
    float S_1 = (n + 2.0f) * (n + 2.0f) / (2.0f * n + 1.0f);
    float c_1 = __powf(1.0f / (n + 2.0f),2.0f * n / (n + 1.0f)) * (2.0f * n + 1.0f);
    float K_2 = c_1 * S_1 / 4.0f;

    // Mean-velocity membrane terms (direction = lambda_u, lambda_v)
    DualFloat u_l = get_vfacet(u, lam_u, i, j, ny, nx);
    DualFloat u_r = get_vfacet(u, lam_u, i, j + 1, ny, nx);
    DualFloat v_t = get_hfacet(v, lam_v, i, j, ny, nx);
    DualFloat v_b = get_hfacet(v, lam_v, i + 1, j, ny, nx);

    DualFloat dudx = (u_r - u_l)*dx_inv;
    DualFloat dvdy = (v_t - v_b)*dx_inv;

    float tl_mask = i > 0 && j > 0;
    DualFloat u_tl = get_vfacet(u, lam_u, i - 1, j, ny, nx);
    DualFloat v_lt = get_hfacet(v, lam_v, i, j - 1, ny, nx);
    DualFloat eps_xy_tl = 0.5f*((u_tl - u_l)*dx_inv + (v_t - v_lt)*dx_inv)*tl_mask;

    float tr_mask = i > 0 && j < (nx - 1);
    DualFloat u_tr = get_vfacet(u, lam_u, i - 1, j + 1, ny, nx);
    DualFloat v_rt = get_hfacet(v, lam_v, i, j + 1, ny, nx);
    DualFloat eps_xy_tr = 0.5f*((u_tr - u_r)*dx_inv + (v_rt - v_t)*dx_inv)*tr_mask;

    float bl_mask = i < (ny - 1) && j > 0;
    DualFloat u_bl = get_vfacet(u, lam_u, i + 1, j, ny, nx);
    DualFloat v_lb = get_hfacet(v, lam_v, i + 1, j - 1, ny, nx);
    DualFloat eps_xy_bl = 0.5f*((u_l - u_bl)*dx_inv + (v_b - v_lb)*dx_inv)*bl_mask;

    float br_mask = i < (ny - 1) && j < (nx - 1);
    DualFloat u_br = get_vfacet(u, lam_u, i + 1, j + 1, ny, nx);
    DualFloat v_rb = get_hfacet(v, lam_v, i + 1, j + 1, ny, nx);
    DualFloat eps_xy_br = 0.5f*((u_r - u_br)*dx_inv + (v_rb - v_b)*dx_inv)*br_mask;

    DualFloat eps_xy2_bar = 0.25f*(eps_xy_tl*eps_xy_tl + eps_xy_tr*eps_xy_tr + eps_xy_bl*eps_xy_bl + eps_xy_br*eps_xy_br);

    DualFloat eps_II_c = dudx*dudx + dvdy*dvdy + dudx*dvdy + eps_xy2_bar;

#if GLIDE_MOLHO
    // Deformational membrane terms (direction = lambda_ud, lambda_vd)
    DualFloat ud_l = get_vfacet(ud, lam_ud, i, j, ny, nx);
    DualFloat ud_r = get_vfacet(ud, lam_ud, i, j + 1, ny, nx);
    DualFloat vd_t = get_hfacet(vd, lam_vd, i, j, ny, nx);
    DualFloat vd_b = get_hfacet(vd, lam_vd, i + 1, j, ny, nx);

    DualFloat duddx = (ud_r - ud_l)*dx_inv;
    DualFloat dvddy = (vd_t - vd_b)*dx_inv;

    DualFloat ud_tl = get_vfacet(ud, lam_ud, i - 1, j, ny, nx);
    DualFloat vd_lt = get_hfacet(vd, lam_vd, i, j - 1, ny, nx);
    DualFloat epsd_xy_tl = 0.5f*((ud_tl - ud_l)*dx_inv + (vd_t - vd_lt)*dx_inv)*tl_mask;

    DualFloat ud_tr = get_vfacet(ud, lam_ud, i - 1, j + 1, ny, nx);
    DualFloat vd_rt = get_hfacet(vd, lam_vd, i, j + 1, ny, nx);
    DualFloat epsd_xy_tr = 0.5f*((ud_tr - ud_r)*dx_inv + (vd_rt - vd_t)*dx_inv)*tr_mask;

    DualFloat ud_bl = get_vfacet(ud, lam_ud, i + 1, j, ny, nx);
    DualFloat vd_lb = get_hfacet(vd, lam_vd, i + 1, j - 1, ny, nx);
    DualFloat epsd_xy_bl = 0.5f*((ud_l - ud_bl)*dx_inv + (vd_b - vd_lb)*dx_inv)*bl_mask;

    DualFloat ud_br = get_vfacet(ud, lam_ud, i + 1, j + 1, ny, nx);
    DualFloat vd_rb = get_hfacet(vd, lam_vd, i + 1, j + 1, ny, nx);
    DualFloat epsd_xy_br = 0.5f*((ud_r - ud_br)*dx_inv + (vd_rb - vd_b)*dx_inv)*br_mask;

    DualFloat epsd_xy2_bar = 0.25f*(epsd_xy_tl*epsd_xy_tl + epsd_xy_tr*epsd_xy_tr + epsd_xy_bl*epsd_xy_bl + epsd_xy_br*epsd_xy_br);

    DualFloat epsd_II_c = duddx*duddx + dvddy*dvddy + duddx*dvddy + epsd_xy2_bar;

    // Vertical shear: H is primal-only here (no H direction)
    float H_c = get_cell(H,i,j,ny,nx);
    float den = H_c*H_c + H_reg*H_reg + 1e-10f;
    DualFloat shear2_c = 0.5f*(ud_l*ud_l + ud_r*ud_r + vd_t*vd_t + vd_b*vd_b)/den;

    // Zeta metric (common.cu), lambda direction with H frozen. zs.d is the
    // velocity-block leg of the stresses; zgl = dN/d(strain) . strain(lambda)
    // carries the explicit H and eta columns (compute_vjp).
    float zdh1;
    float zh1 = zeta_h1(H_c, H_reg, zdh1);
    ZetaMoments zraw = get_zeta_moments(zm,i,j,ny,nx);
    ZetaMoments zmc = zeta_scale(zraw, zh1);
    ZetaStrain ze = {dudx.v, dvdy.v, 0.25f*(eps_xy_tl.v + eps_xy_tr.v + eps_xy_bl.v + eps_xy_br.v),
                     duddx.v, dvddy.v, 0.25f*(epsd_xy_tl.v + epsd_xy_tr.v + epsd_xy_bl.v + epsd_xy_br.v),
                     0.5f*(ud_l.v + ud_r.v), 0.5f*(vd_t.v + vd_b.v)};
    ZetaStrain zd = {dudx.d, dvdy.d, 0.25f*(eps_xy_tl.d + eps_xy_tr.d + eps_xy_bl.d + eps_xy_br.d),
                     duddx.d, dvddy.d, 0.25f*(epsd_xy_tl.d + epsd_xy_tr.d + epsd_xy_bl.d + epsd_xy_br.d),
                     0.5f*(ud_l.d + ud_r.d), 0.5f*(vd_t.d + vd_b.d)};
    ZetaStrain zg = zeta_metric_grad(zmc, ze);
    ZetaStrain zgd = zeta_metric_grad(zmc, zd);
    DualFloat zN = {0.5f*zeta_dot(zg,ze), zeta_dot(zg,zd)};

    DualFloat eps_II_pos = eps_II_c + K_1*epsd_II_c + K_2*shear2_c + zN;
    if (eps_II_pos.v < 0.0f) eps_II_pos = {0.0f, 0.0f};     // roundoff guard, as in the primal
    DualFloat eps_II_bar = eps_II_pos + eps_reg;

    DualFloat eta = 0.5f*get_cell(B,i,j,ny,nx)*__powf(eps_II_bar,glen_exp);
    eta_local[bi][bj] = eta;

    float zga[8], zgda[8];
    zeta_to_array(zg, zga);
    zeta_to_array(zgd, zgda);
    bool z_in = (i >= 0 && i < ny && j >= 0 && j < nx);
    DualFloat zw = z_in ? 2.0f * H_c * eta : DualFloat{0.0f, 0.0f};
    for (int k = 0; k < 8; k++) zs_local[k][bi][bj] = {zw.v * zga[k], zw.d * zga[k] + zw.v * zgda[k]};
    zgl_local[bi][bj] = z_in ? zN.d : 0.0f;
    // explicit H dependence through 1/H_eff of the coefficients: d(dN/d strain)/dH . strain(lambda)
    // (times H, as it multiplies 2 eta H), and dN/dH for the eta(H) chain below
    ZetaStrain zgh = zeta_metric_grad(zeta_dscale(zraw, zh1), ze);
    zhl_local[bi][bj] = z_in ? H_c * zdh1 * zeta_dot(zgh, zd) : 0.0f;
    float zdN_dH = 0.5f * zdh1 * zeta_dot(zgh, ze);

    // d(eta_c)/d(H_c) = glen_exp * eta / E2 * dE2/dH,
    // dE2/dH = -K_2 * shear2 * 2H/(H^2 + H_reg^2)
    deta_dH_local[bi][bj] = (eps_II_pos.v > 0.0f || zN.v == 0.0f)
        ? glen_exp * eta.v / eps_II_bar.v * (-K_2 * shear2_c.v * 2.0f * H_c / den + zdN_dH)
        : 0.0f;
#else
    // SSA build: deformational terms vanish (ud = vd = 0, and their
    // multipliers are projected off by the wrapper), and eta has no H
    // dependence without the shear invariant
    DualFloat eps_II_bar = eps_II_c + eps_reg;
    eta_local[bi][bj] = 0.5f*get_cell(B,i,j,ny,nx)*__powf(eps_II_bar,glen_exp);
    deta_dH_local[bi][bj] = 0.0f;
#endif
}


// Residual-row contributions of the zeta-metric stresses zs = 2 eta H dN/d(strain)
// (ZETA METRIC, common.cu). R = -sum_cells zs . d(strain)/d(dof): the normal
// parts difference across the facet like sigma_xx / sigma_yy, the mean-shear
// parts go through the two vertices of the facet (a quarter of each of the
// four cells around an interior vertex; none on boundary vertices, as for
// sigma_xy), and p = cell mean of ud gives half of each adjacent cell.
// T is float (residual, patch) or DualFloat (jvp; vjp in the lambda direction).
template <typename T, int TH, int TW>
__device__ __forceinline__ T zeta_vertex(const T (&zs)[8][TH][TW], int k, int bi, int bj, int vi, int vj, int ny, int nx) {
    // vertex (vi,vj) is the top-left corner of block cell (bi,bj)
    float m = (vi > 0 && vi < ny && vj > 0 && vj < nx) ? 0.125f : 0.0f;
    return m * (zs[k][bi-1][bj-1] + zs[k][bi-1][bj] + zs[k][bi][bj-1] + zs[k][bi][bj]);
}

template <typename T, int TH, int TW>
__device__ __forceinline__ void zeta_rows_u(const T (&zs)[8][TH][TW], int bi, int bj, int i, int j,
                                            int ny, int nx, float dx_inv, T& r_u, T& r_ud) {
    r_u  = (zs[ZS_AXX][bi][bj] - zs[ZS_AXX][bi][bj-1]) * dx_inv
         + (zeta_vertex(zs,ZS_ABAR,bi,bj,i,j,ny,nx) - zeta_vertex(zs,ZS_ABAR,bi+1,bj,i+1,j,ny,nx)) * dx_inv;
    r_ud = (zs[ZS_DXX][bi][bj] - zs[ZS_DXX][bi][bj-1]) * dx_inv
         + (zeta_vertex(zs,ZS_DBAR,bi,bj,i,j,ny,nx) - zeta_vertex(zs,ZS_DBAR,bi+1,bj,i+1,j,ny,nx)) * dx_inv
         - 0.5f * (zs[ZS_PX][bi][bj] + zs[ZS_PX][bi][bj-1]);
}

template <typename T, int TH, int TW>
__device__ __forceinline__ void zeta_rows_v(const T (&zs)[8][TH][TW], int bi, int bj, int i, int j,
                                            int ny, int nx, float dx_inv, T& r_v, T& r_vd) {
    r_v  = (zs[ZS_AYY][bi-1][bj] - zs[ZS_AYY][bi][bj]) * dx_inv
         + (zeta_vertex(zs,ZS_ABAR,bi,bj+1,i,j+1,ny,nx) - zeta_vertex(zs,ZS_ABAR,bi,bj,i,j,ny,nx)) * dx_inv;
    r_vd = (zs[ZS_DYY][bi-1][bj] - zs[ZS_DYY][bi][bj]) * dx_inv
         + (zeta_vertex(zs,ZS_DBAR,bi,bj+1,i,j+1,ny,nx) - zeta_vertex(zs,ZS_DBAR,bi,bj,i,j,ny,nx)) * dx_inv
         - 0.5f * (zs[ZS_PY][bi-1][bj] + zs[ZS_PY][bi][bj]);
}



/*==================================================
  ========== Viscosity-Thickness Product ===========
  ==================================================*/

struct EtaHCellStencil {
    float eta;
    float H;
};

struct EtaHCellStencilDual{
    DualFloat eta;
    DualFloat H;

    __device__ __forceinline__
    EtaHCellStencil get_primals() const {
        return {eta.v,H.v};
    }

    __device__ __forceinline__
    EtaHCellStencil get_diffs() const {
        return {eta.d,H.d};
    }
};

struct EtaHCellJacobian {
    float res;
    float d_eta;
    float d_H;

    __device__ __forceinline__
    float apply_jvp(const EtaHCellStencil& dot) const {
        return d_eta * dot.eta + d_H * dot.H;

    }
};

__device__ __forceinline__
EtaHCellJacobian get_eta_H_cell_jac(EtaHCellStencil s) {
    EtaHCellJacobian jac;
    jac.res = s.H * s.eta;
    jac.d_eta = s.H;
    jac.d_H = s.eta;

    return jac;
}

__device__ __forceinline__
DualFloat get_eta_H_cell_dual(EtaHCellStencilDual s) {
    EtaHCellJacobian jac = get_eta_H_cell_jac(s.get_primals());
    return {jac.res,jac.apply_jvp(s.get_diffs())};
}

struct EtaHVertexStencil {
    float eta_tl, eta_tr, eta_bl, eta_br;
    float H_tl, H_tr, H_bl, H_br;
};

struct EtaHVertexStencilDual {
    DualFloat eta_tl, eta_tr, eta_bl, eta_br;
    DualFloat H_tl, H_tr, H_bl, H_br;

    __device__ __forceinline__
    EtaHVertexStencil get_primals() const {
        return {eta_tl.v,eta_tr.v,eta_bl.v,eta_br.v,H_tl.v,H_tr.v,H_bl.v,H_br.v};
    }

    __device__ __forceinline__
    EtaHVertexStencil get_diffs() const {
        return {eta_tl.d,eta_tr.d,eta_bl.d,eta_br.d,H_tl.d,H_tr.d,H_bl.d,H_br.d};
    }
};

struct EtaHVertexJacobian {
    float res;
    float d_eta_tl, d_eta_tr, d_eta_bl, d_eta_br;
    float d_H_tl, d_H_tr, d_H_bl, d_H_br;

    __device__ __forceinline__
    float apply_jvp(const EtaHVertexStencil& dot) const {
        return d_eta_tl * dot.eta_tl + d_H_tl * dot.H_tl +
               d_eta_tr * dot.eta_tr + d_H_tr * dot.H_tr +
               d_eta_bl * dot.eta_bl + d_H_bl * dot.H_bl +
               d_eta_br * dot.eta_br + d_H_br * dot.H_br;

    }
};

__device__ __forceinline__
EtaHVertexJacobian get_eta_H_vertex_jac(EtaHVertexStencil s) {
    EtaHVertexJacobian jac;
    jac.res = 0.25f*(s.eta_tl * s.H_tl + s.eta_tr * s.H_tr + s.eta_bl * s.H_bl + s.eta_br * s.H_br);

    jac.d_eta_tl = 0.25f*s.H_tl;
    jac.d_eta_tr = 0.25f*s.H_tr;
    jac.d_eta_bl = 0.25f*s.H_bl;
    jac.d_eta_br = 0.25f*s.H_br;

    jac.d_H_tl = 0.25f*s.eta_tl;
    jac.d_H_tr = 0.25f*s.eta_tr;
    jac.d_H_bl = 0.25f*s.eta_bl;
    jac.d_H_br = 0.25f*s.eta_br;

    return jac;
}

__device__ __forceinline__
DualFloat get_eta_H_vertex_dual(EtaHVertexStencilDual s) {
    EtaHVertexJacobian jac = get_eta_H_vertex_jac(s.get_primals());
    return {jac.res,jac.apply_jvp(s.get_diffs())};
}


