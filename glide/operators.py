import cupy as cp
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable


def calving_rate(calving, freeze=False):
    """Kernel-side calving rate (a^-1): the inverse of calving.timescale.

    Single conversion point between the user-facing decay timescale and
    the multiplicative rate the kernels apply as (1 - psi) * rate * H.
    freeze (coarse levels under freeze_coarse_calving) and an infinite
    timescale both give 0.
    """
    if freeze:
        return cp.float32(0.0)
    tau = float(calving.timescale.value)
    if not tau > 0.0:
        raise ValueError(f"calving.timescale must be positive (inf disables calving), got {tau}")
    return cp.float32(1.0/tau)   # 1/inf == 0: calving off



class ForwardOperators:
    def __init__(self,grid,
            use_fast_math=True):

        self.grid = grid

        cuda_dir = Path(__file__).parent / "cuda"

        # Concatenate ice kernel files in dependency order
        cuda_files = ['common.cu', 'viscosity.cu', 'stress.cu', 'flux.cu',
                          'residuals.cu', 'vanka.cu', 'grad.cu']
        cuda_source = '\n'.join((cuda_dir / f).read_text() for f in cuda_files)
        
        if use_fast_math:
            options=("--use_fast_math",)
        else:
            options=()
        # Compile-time stress scheme specialization: the SSA build removes
        # all deformational physics and solves 5x5 patches (see common.cu)
        options += ("-DGLIDE_MOLHO=%d" % (0 if grid.ssa else 1),)

        self.kernels = cp.RawModule(code=cuda_source, options=options)

        self.r_u = cp.zeros((grid.ny,grid.nx+1),dtype=cp.float32)
        self.r_v = cp.zeros((grid.ny+1,grid.nx),dtype=cp.float32)
        self.r_ud = cp.zeros((grid.ny,grid.nx+1),dtype=cp.float32)
        self.r_vd = cp.zeros((grid.ny+1,grid.nx),dtype=cp.float32)
        self.r_H = cp.zeros((grid.ny,grid.nx),dtype=cp.float32)
        
        self.f_u = cp.zeros((grid.ny,grid.nx+1),dtype=cp.float32)
        self.f_v = cp.zeros((grid.ny+1,grid.nx),dtype=cp.float32)
        self.f_ud = cp.zeros((grid.ny,grid.nx+1),dtype=cp.float32)
        self.f_vd = cp.zeros((grid.ny+1,grid.nx),dtype=cp.float32)
        self.f_H = cp.zeros((grid.ny,grid.nx),dtype=cp.float32)
        
        self.F_u = cp.zeros((grid.ny,grid.nx+1),dtype=cp.float32)
        self.F_v = cp.zeros((grid.ny+1,grid.nx),dtype=cp.float32)
        self.F_ud = cp.zeros((grid.ny,grid.nx+1),dtype=cp.float32)
        self.F_vd = cp.zeros((grid.ny+1,grid.nx),dtype=cp.float32)
        self.F_H = cp.zeros((grid.ny,grid.nx),dtype=cp.float32)

        self.delta_u = cp.zeros((grid.ny,grid.nx+1),dtype=cp.float32)
        self.delta_v = cp.zeros((grid.ny+1,grid.nx),dtype=cp.float32)
        self.delta_ud = cp.zeros((grid.ny,grid.nx+1),dtype=cp.float32)
        self.delta_vd = cp.zeros((grid.ny+1,grid.nx),dtype=cp.float32)
        self.delta_H = cp.zeros((grid.ny,grid.nx),dtype=cp.float32)

        self._var_u = None
        self._var_v = None
        self._var_ud = None
        self._var_vd = None
        self._var_H = None

        self._jvp_u = None
        self._jvp_v = None
        self._jvp_ud = None
        self._jvp_vd = None
        self._jvp_H = None

        self.gamma = cp.zeros((grid.ny,grid.nx),dtype=cp.float32)
        self.gamma.fill(grid.geometry.thklim.value)

        self.vanka_config = VankaConfig()

    @property
    def _kernel_config(self):
        block_size = (16, 16)
        stride = 14
        halo = 1
        grid_size = (self.grid.nx // stride + 1, self.grid.ny // stride + 1)
        return grid_size, block_size, stride, halo

    def compute_residual(self, dt, 
            use_mask=True, 
            operator_only=False, 
            freeze_calving=False, 
            freeze_phi=False,
            return_norms=False):

        kernel = self.kernels.get_function('compute_residual')
        grid_size, block_size, stride, halo = self._kernel_config
  
        grid = self.grid
        state = grid.state
        geometry = grid.geometry        
        rheology = grid.rheology
        sliding = grid.sliding
        calving = grid.calving
        forcing = grid.forcing

        rate = calving_rate(calving, freeze_calving)

        if not freeze_phi:
            self.compute_phi()
            self.compute_xi()
            self.compute_psi()
            self.compute_metric()
            self.compute_zeta_metric()

        if operator_only:
            out_u = self.F_u
            out_v = self.F_v
            out_ud = self.F_ud
            out_vd = self.F_vd
            out_H = self.F_H
            use_forcing = False
        else:
            out_u = self.r_u
            out_v = self.r_v
            out_ud = self.r_ud
            out_vd = self.r_vd
            out_H = self.r_H
            use_forcing = True

        kernel(grid_size, block_size,
               (out_u, out_v, out_ud, out_vd, out_H,
                state.u.data, state.v.data, state.ud.data, state.vd.data, state.H.data, 
                state.phi.data, state.psi.data, state.dpsi_dH.data, state.xi.data, state.dxi_dH.data, state.met_J.data, state.met_xx.data, state.met_xy.data, state.met_yy.data, state.zm, state.mask.data,
                self.f_u, self.f_v, self.f_ud, self.f_vd, self.f_H,
                geometry.bed.data, 
                rheology.B.data, 
                sliding.beta.data,
                self.gamma,
                use_forcing,use_mask,bool(grid.ssa),
                rheology.n.value, rheology.eps_reg.value, rheology.H_reg.value,
                geometry.sigmoid_c.value,
                sliding.m.value, sliding.u_reg.value, 
                sliding.water_drag.value, sliding.p.value, sliding.u0.value, sliding.b.value,
                rate,
                grid.dx, dt,
                grid.ny, grid.nx, stride, halo)) 

        if return_norms:
            return cp.linalg.norm(out_u),cp.linalg.norm(out_v),cp.linalg.norm(out_ud),cp.linalg.norm(out_vd),cp.linalg.norm(out_H)

    def compute_jvp(self, dt, 
            use_mask=True, 
            freeze_calving=False, 
            freeze_phi=False,
            return_norms=False):

        kernel = self.kernels.get_function('compute_jvp')
        grid_size, block_size, stride, halo = self._kernel_config
  
        grid = self.grid
        state = grid.state
        geometry = grid.geometry        
        rheology = grid.rheology
        sliding = grid.sliding
        calving = grid.calving
        forcing = grid.forcing

        rate = calving_rate(calving, freeze_calving)

        if not freeze_phi:
            self.compute_phi()
            self.compute_xi()
            self.compute_psi()
            self.compute_metric()
            self.compute_zeta_metric()

        kernel(grid_size, block_size,
               (self.jvp_u, self.jvp_v, self.jvp_ud, self.jvp_vd, self.jvp_H,
                state.u.data, state.v.data, state.ud.data, state.vd.data, state.H.data,
                self.var_u, self.var_v, self.var_ud, self.var_vd, self.var_H,
                state.phi.data, state.psi.data, state.dpsi_dH.data, state.xi.data, state.dxi_dH.data, state.met_J.data, state.met_xx.data, state.met_xy.data, state.met_yy.data, state.zm, state.mask.data,
                self.f_u, self.f_v, self.f_ud, self.f_vd, self.f_H,
                geometry.bed.data,
                rheology.B.data,
                sliding.beta.data,
                self.gamma,
                use_mask, bool(grid.ssa),
                rheology.n.value, rheology.eps_reg.value, rheology.H_reg.value,
                geometry.sigmoid_c.value,
                sliding.m.value, sliding.u_reg.value,
                sliding.water_drag.value, sliding.p.value, sliding.u0.value, sliding.b.value,
                rate,
                grid.dx, dt,
                grid.ny, grid.nx, stride, halo))

        if return_norms:
            return (cp.linalg.norm(self.jvp_u), cp.linalg.norm(self.jvp_v),
                    cp.linalg.norm(self.jvp_ud), cp.linalg.norm(self.jvp_vd),
                    cp.linalg.norm(self.jvp_H))

    def compute_phi(self, relaxation=cp.float32(0.0)):
        kernel = self.kernels.get_function('compute_grounded')
        grid_size, block_size, stride, halo = self._kernel_config
            
        grid = self.grid
        kernel(grid_size, block_size,
                   (grid.state.phi.data,
                    grid.state.H.data, grid.geometry.depth.data, 
                    grid.geometry.sigmoid_c.value,
                    relaxation,
                    grid.ny, grid.nx, 
                    stride, halo))

    def compute_xi(self, relaxation=cp.float32(0.0)):
        kernel = self.kernels.get_function('compute_flotation_fraction')
        grid_size, block_size, stride, halo = self._kernel_config
            
        grid = self.grid
        kernel(grid_size, block_size,
                   (grid.state.xi.data,
                    grid.state.dxi_dH.data,
                    grid.state.H.data, grid.geometry.depth.data,
                    grid.sliding.water_fraction.value, grid.sliding.N_floor_H.value, grid.sliding.N_scale_H.value,
                    grid.geometry.sigmoid_c.value,
                    relaxation,
                    grid.ny, grid.nx, 
                    stride, halo))

    def compute_metric(self):
        """Bed metric of the sliding law (BED METRIC in cuda/common.cu) from
        this level's bed. Same lifecycle as the flotation flags: computed on
        the level that owns the bed, restricted to the coarser ones."""
        kernel = self.kernels.get_function('compute_bed_metric')
        grid_size, block_size, stride, halo = self._kernel_config

        grid = self.grid
        kernel(grid_size, block_size,
                   (grid.state.met_J.data, grid.state.met_xx.data,
                    grid.state.met_xy.data, grid.state.met_yy.data,
                    grid.geometry.bed.data,
                    grid.sliding.metric.value,
                    cp.float32(grid.dx),
                    grid.ny, grid.nx,
                    stride, halo))

    def compute_zeta_metric(self):
        """Zeta-metric coefficients (ZETA METRIC in cuda/common.cu) from this
        level's H, bed and grounded flag. Flag lifecycle: computed where the
        flags are, restricted to the coarser levels. Call after compute_phi."""
        grid = self.grid
        if grid.ssa:
            return
        kernel = self.kernels.get_function('compute_zeta_metric')
        grid_size, block_size, stride, halo = self._kernel_config
        kernel(grid_size, block_size,
                   (grid.state.zm,
                    grid.state.H.data, grid.geometry.bed.data, grid.state.phi.data,
                    grid.rheology.n.value,
                    grid.rheology.zeta_metric.value,
                    cp.float32(grid.dx),
                    grid.ny, grid.nx,
                    stride, halo))

    def compute_psi(self, relaxation=cp.float32(0.0)):
        kernel = self.kernels.get_function('compute_calving_flag')
        grid_size, block_size, stride, halo = self._kernel_config

        grid = self.grid
        kernel(grid_size, block_size,
                   (grid.state.psi.data,
                    grid.state.dpsi_dH.data,
                    grid.state.dpsi_dbed.data,
                    grid.state.H.data, grid.geometry.depth.data,
                    grid.geometry.sigmoid_c.value,
                    grid.calving.q.data,
                    grid.calving.h0.data,
                    grid.calving.H_c.value,
                    relaxation,
                    grid.ny, grid.nx,
                    stride, halo))

    def vanka_smooth(self, dt,
            freeze_calving=False,
            freeze_phi=False):

        kernel = self.kernels.get_function('vanka_smooth')
        grid_size, block_size, stride, halo = self._kernel_config

        grid = self.grid
        state = grid.state
        geometry = grid.geometry        
        rheology = grid.rheology
        sliding = grid.sliding
        calving = grid.calving
        forcing = grid.forcing

        rate = calving_rate(calving, freeze_calving)

        if not freeze_phi:
            self.compute_phi(relaxation=self.vanka_config.relax_phi)
            self.compute_xi(relaxation=self.vanka_config.relax_phi)
            self.compute_psi(relaxation=self.vanka_config.relax_phi)
            self.compute_metric()
            self.compute_zeta_metric()

        self.delta_u.fill(0.0)
        self.delta_v.fill(0.0)
        self.delta_H.fill(0.0)
        if not grid.ssa:
            # the SSA kernel build never scatters deformational deltas
            self.delta_ud.fill(0.0)
            self.delta_vd.fill(0.0)
        kernel(grid_size, block_size,
               (self.delta_u, self.delta_v, self.delta_ud, self.delta_vd, self.delta_H,
                state.mask.data,
                state.u.data, state.v.data, state.ud.data, state.vd.data, state.H.data, 
                state.phi.data, state.psi.data, state.dpsi_dH.data, state.xi.data, state.dxi_dH.data, state.met_J.data, state.met_xx.data, state.met_xy.data, state.met_yy.data, state.zm,
                self.f_u, self.f_v, self.f_ud, self.f_vd, self.f_H,
                geometry.bed.data, rheology.B.data, sliding.beta.data,
                self.gamma,
                rheology.n.value, rheology.eps_reg.value, rheology.H_reg.value,
                geometry.sigmoid_c.value,
                sliding.m.value, sliding.u_reg.value,
                sliding.water_drag.value,
                sliding.p.value, sliding.u0.value, sliding.b.value,
                rate,
                grid.dx, dt,
                grid.ny, grid.nx, stride, halo,
                cp.int32(self.vanka_config.newton_config.steps),
                cp.float32(self.vanka_config.newton_config.relaxation),
                cp.float32(self.vanka_config.newton_config.step_tolerance),
                cp.float32(self.vanka_config.newton_config.momentum_damping),
                cp.float32(self.vanka_config.newton_config.mc_damping),
                bool(grid.ssa))
        )

    def vanka_sweep(self, dt, n_iter, 
            freeze_calving=False,
            freeze_phi=False):
        for i in range(n_iter):
            self.vanka_smooth(dt,freeze_calving=freeze_calving,freeze_phi=freeze_phi)
            self.grid.state.u.data[:] += self.vanka_config.omega * self.delta_u
            self.grid.state.v.data[:] += self.vanka_config.omega * self.delta_v
            if not self.grid.ssa:
                self.grid.state.ud.data[:] += self.vanka_config.omega * self.delta_ud
                self.grid.state.vd.data[:] += self.vanka_config.omega * self.delta_vd
            self.grid.state.H.data[:] += self.vanka_config.omega * self.delta_H
            self.vanka_config.hook_func(i)

    def vanka_dump(self,dt):
        kernel = self.kernels.get_function('vanka_dump')
        grid_size, block_size, stride, halo = self._kernel_config
        grid = self.grid

        J = cp.zeros((self.grid.ny*self.grid.nx,81),dtype=cp.float32)
        r = cp.zeros((self.grid.ny*self.grid.nx,9),dtype=cp.float32)
        kernel(grid_size, block_size,
               (J,r,
                grid.state.u.data, grid.state.v.data, grid.state.ud.data, grid.state.vd.data, grid.state.H.data, grid.state.phi.data, grid.state.psi.data, grid.state.dpsi_dH.data, grid.state.xi.data, grid.state.dxi_dH.data, grid.state.met_J.data, grid.state.met_xx.data, grid.state.met_xy.data, grid.state.met_yy.data, grid.state.zm,
                self.f_u, self.f_v, self.f_ud, self.f_vd, self.f_H,
                grid.geometry.bed.data, grid.rheology.B.data, grid.sliding.beta.data, self.gamma,
                grid.rheology.n.value, grid.rheology.eps_reg.value, grid.rheology.H_reg.value, grid.geometry.sigmoid_c.value,
                grid.sliding.m.value, grid.sliding.u_reg.value, grid.sliding.water_drag.value, grid.sliding.p.value, grid.sliding.u0.value, grid.sliding.b.value,
                calving_rate(grid.calving),
                grid.dx, dt,
                grid.ny, grid.nx, stride, halo,
                bool(grid.ssa))
        )

        return J,r
            
    def set_rhs(self,dt):
        self.f_H[:,:] = self.grid.state.H_prev.data/dt + self.grid.forcing.smb.data

    @property
    def var_u(self):
        if self._var_u is None:
            self._var_u = cp.zeros((self.grid.ny,self.grid.nx+1),dtype=cp.float32)
        return self._var_u
    
    @property
    def var_v(self):
        if self._var_v is None:
            self._var_v = cp.zeros((self.grid.ny+1,self.grid.nx),dtype=cp.float32)
        return self._var_v

    @property
    def var_ud(self):
        if self._var_ud is None:
            self._var_ud = cp.zeros((self.grid.ny,self.grid.nx+1),dtype=cp.float32)
        return self._var_ud
    
    @property
    def var_vd(self):
        if self._var_vd is None:
            self._var_vd = cp.zeros((self.grid.ny+1,self.grid.nx),dtype=cp.float32)
        return self._var_vd

    
    @property
    def var_H(self):
        if self._var_H is None:
            self._var_H = cp.zeros((self.grid.ny,self.grid.nx),dtype=cp.float32)
        return self._var_H

    @property
    def jvp_u(self):
        if self._jvp_u is None:
            self._jvp_u = cp.zeros((self.grid.ny,self.grid.nx+1),dtype=cp.float32)
        return self._jvp_u
    
    @property
    def jvp_v(self):
        if self._jvp_v is None:
            self._jvp_v = cp.zeros((self.grid.ny+1,self.grid.nx),dtype=cp.float32)
        return self._jvp_v

    @property
    def jvp_ud(self):
        if self._jvp_ud is None:
            self._jvp_ud = cp.zeros((self.grid.ny,self.grid.nx+1),dtype=cp.float32)
        return self._jvp_ud
    
    @property
    def jvp_vd(self):
        if self._jvp_vd is None:
            self._jvp_vd = cp.zeros((self.grid.ny+1,self.grid.nx),dtype=cp.float32)
        return self._jvp_vd
    
    @property
    def jvp_H(self):
        if self._jvp_H is None:
            self._jvp_H = cp.zeros((self.grid.ny,self.grid.nx),dtype=cp.float32)
        return self._jvp_H

@dataclass
class NewtonConfig:
    steps: int = 30
    relaxation: cp.float32 = cp.float32(0.5)
    # Dimensionless patch Newton exit: iterate until the remaining
    # correction falls below this fraction of the patch state (measured in
    # the equilibrated metric). Converged patches exit on their first
    # iteration; loosening speeds sweeps at the cost of smoothing depth
    # (1e-5 works but converges noticeably less smoothly than 1e-6).
    step_tolerance: cp.float32 = cp.float32(1e-6)
    # Both dampings are ABSOLUTE diagonal shifts acting as pseudo-transient
    # continuation: momentum_damping on the velocity rows (in the model's head
    # units), mc_damping on the transport row (units of 1/time; an
    # effective pseudo-timestep of 1/mc_damping that dominates when dt is
    # large). A relative/multiplicative velocity damping was tried and
    # abandoned: the patches that need protection are those whose diagonals
    # are small relative to their off-diagonal coupling, and damping
    # proportional to the diagonal gives exactly those patches the least
    # absolute protection (destabilizes Greenland-scale problems).
    # The stable operating point couples momentum_damping to the Schwarz
    # relaxation omega: at omega = 0.5, momentum_damping < 1 risks patch
    # Newton divergence (NaNs) at hard-to-predict moments in difficult
    # configurations (thin ice, low water drag, large dt). Halving omega to
    # 0.25 admits a 10x smaller damping, which converges faster overall and
    # removes the slow-shelf transient (over-damped floating ice taking
    # several timesteps to spin up).
    momentum_damping: cp.float32 = cp.float32(0.1)
    mc_damping: cp.float32 = cp.float32(1.0)
    # Optional separate damping for the deformational (ud/vd) rows of the
    # ADJOINT patch: the shear block's H^(n+1)-scaled local response is what
    # stiffens at steep margins, so it can carry stronger control without
    # slowing the depth-averaged modes. None (default): follow
    # momentum_damping (including the divergence-recovery escalation).
    # Currently consumed by the adjoint smoother only.
    shear_damping: cp.float32 = None

@dataclass
class VankaConfig:
    omega: cp.float32 = cp.float32(0.25)
    newton_config: NewtonConfig = field(default_factory = lambda: NewtonConfig())
    relax_phi: cp.float32 = cp.float32(0.0)
    hook_interval: int = 1
    hook_func: Callable[[int],None] = field(default_factory = lambda: lambda i:None)


class AdjointOperators:
    def __init__(self,grid,
            use_fast_math=True):

        self.grid = grid

        cuda_dir = Path(__file__).parent / "cuda"

        # Concatenate ice kernel files in dependency order
        cuda_files = ['common.cu', 'viscosity.cu', 'stress.cu', 'flux.cu',
                          'residuals.cu', 'vanka.cu', 'grad.cu']
        cuda_source = '\n'.join((cuda_dir / f).read_text() for f in cuda_files)
        
        if use_fast_math:
            options=("--use_fast_math",)
        else:
            options=()
        # Compile-time stress scheme specialization: the SSA build removes
        # all deformational physics and solves 5x5 patches (see common.cu)
        options += ("-DGLIDE_MOLHO=%d" % (0 if grid.ssa else 1),)

        self.kernels = cp.RawModule(code=cuda_source, options=options)

        self.r_u = cp.zeros((grid.ny,grid.nx+1),dtype=cp.float32)
        self.r_v = cp.zeros((grid.ny+1,grid.nx),dtype=cp.float32)
        self.r_ud = cp.zeros((grid.ny,grid.nx+1),dtype=cp.float32)
        self.r_vd = cp.zeros((grid.ny+1,grid.nx),dtype=cp.float32)
        self.r_H = cp.zeros((grid.ny,grid.nx),dtype=cp.float32)
        
        self.f_u = cp.zeros((grid.ny,grid.nx+1),dtype=cp.float32)
        self.f_v = cp.zeros((grid.ny+1,grid.nx),dtype=cp.float32)
        self.f_ud = cp.zeros((grid.ny,grid.nx+1),dtype=cp.float32)
        self.f_vd = cp.zeros((grid.ny+1,grid.nx),dtype=cp.float32)
        self.f_H = cp.zeros((grid.ny,grid.nx),dtype=cp.float32)
        
        self.vjp_u = cp.zeros((grid.ny,grid.nx+1),dtype=cp.float32)
        self.vjp_v = cp.zeros((grid.ny+1,grid.nx),dtype=cp.float32)
        self.vjp_ud = cp.zeros((grid.ny,grid.nx+1),dtype=cp.float32)
        self.vjp_vd = cp.zeros((grid.ny+1,grid.nx),dtype=cp.float32)
        self.vjp_H = cp.zeros((grid.ny,grid.nx),dtype=cp.float32)
        
        self.delta_lambda_u = cp.zeros((grid.ny,grid.nx+1),dtype=cp.float32)
        self.delta_lambda_v = cp.zeros((grid.ny+1,grid.nx),dtype=cp.float32)
        self.delta_lambda_ud = cp.zeros((grid.ny,grid.nx+1),dtype=cp.float32)
        self.delta_lambda_vd = cp.zeros((grid.ny+1,grid.nx),dtype=cp.float32)
        self.delta_lambda_H = cp.zeros((grid.ny,grid.nx),dtype=cp.float32)

        # Row-projected multipliers for the vjp launch (see the constraint
        # convention in cuda/common.cu)
        self.lam_free_u = cp.zeros((grid.ny,grid.nx+1),dtype=cp.float32)
        self.lam_free_v = cp.zeros((grid.ny+1,grid.nx),dtype=cp.float32)
        self.lam_free_ud = cp.zeros((grid.ny,grid.nx+1),dtype=cp.float32)
        self.lam_free_vd = cp.zeros((grid.ny+1,grid.nx),dtype=cp.float32)
        self.lam_free_H = cp.zeros((grid.ny,grid.nx),dtype=cp.float32)

        self.gamma = cp.zeros((grid.ny,grid.nx),dtype=cp.float32)
        self.gamma.fill(grid.geometry.thklim.value)

        # The adjoint solve is LINEAR: it does not need the heavy damping
        # that protects the forward patch Newton iteration from divergence,
        # and momentum_damping ~ 1 on the depth-averaged rows severely
        # degrades its convergence rate (0.01 is field-tested on Greenland
        # and Antarctica). The deformational (shear) rows are the opposite
        # case: their H^(n+1)-scaled local response destabilizes the
        # transposed smoother at steep margins at light damping, while
        # strong damping costs nothing measurable on healthy problems
        # (identical 8-cycle reduction on the Greenland benchmark for
        # shear_damping anywhere in [0.01, 3]) - so they default to the
        # same strong PTC as the transport row.
        self.vanka_config = VankaConfig(
                newton_config=NewtonConfig(momentum_damping=cp.float32(0.01),
                                           shear_damping=cp.float32(1.0)))

    @property
    def _kernel_config(self):
        block_size = (16, 16)
        stride = 14
        halo = 1
        grid_size = (self.grid.nx // stride + 1, self.grid.ny // stride + 1)
        return grid_size, block_size, stride, halo

    def _launch_vjp(self, out_u, out_v, out_ud, out_vd, out_H, dt,
            use_mask=True,
            use_forcing=False,
            freeze_calving=False):
        """Apply the exact transpose J^T lambda (minus f when use_forcing).

        The kernel computes the pure physics transpose. The constrained-row
        structure of the Jacobian - identity rows at Dirichlet facets and on
        the active set (see the constraint convention in cuda/common.cu) - is
        applied here, once: multipliers are projected off constrained rows
        before launch (their rows have no off-diagonal entries), and the
        identity parts lambda_c are added to the outputs afterwards.
        Constrained COLUMNS are genuine and handled by the kernel.
        """
        kernel = self.kernels.get_function('compute_vjp')
        grid_size, block_size, stride, halo = self._kernel_config

        grid = self.grid
        state = grid.state
        adjoint = grid.adjoint
        geometry = grid.geometry
        rheology = grid.rheology
        sliding = grid.sliding
        calving = grid.calving

        rate = calving_rate(calving, freeze_calving)

        # Row projection
        self.lam_free_u[:,:] = adjoint.lambda_u.data
        self.lam_free_u[:,0] = 0.0
        self.lam_free_u[:,-1] = 0.0
        self.lam_free_v[:,:] = adjoint.lambda_v.data
        self.lam_free_v[0,:] = 0.0
        self.lam_free_v[-1,:] = 0.0
        if grid.ssa:
            # SSA mode: every ud/vd row is an identity row, so all of their
            # multipliers are projected off the physics transpose
            self.lam_free_ud.fill(0.0)
            self.lam_free_vd.fill(0.0)
        else:
            self.lam_free_ud[:,:] = adjoint.lambda_ud.data
            self.lam_free_ud[:,0] = 0.0
            self.lam_free_ud[:,-1] = 0.0
            self.lam_free_vd[:,:] = adjoint.lambda_vd.data
            self.lam_free_vd[0,:] = 0.0
            self.lam_free_vd[-1,:] = 0.0
        if use_mask:
            self.lam_free_H[:,:] = (1.0 - state.mask.data)*adjoint.lambda_H.data
        else:
            self.lam_free_H[:,:] = adjoint.lambda_H.data

        out_u.fill(0)
        out_v.fill(0)
        out_ud.fill(0)
        out_vd.fill(0)
        out_H.fill(0)
        kernel(grid_size, block_size,
               (out_u, out_v, out_ud, out_vd, out_H,
                state.u.data, state.v.data, state.ud.data, state.vd.data, state.H.data,
                self.lam_free_u, self.lam_free_v,
                self.lam_free_ud, self.lam_free_vd, self.lam_free_H,
                state.phi.data, state.psi.data, state.dpsi_dH.data, state.xi.data, state.dxi_dH.data, state.met_J.data, state.met_xx.data, state.met_xy.data, state.met_yy.data, state.zm, state.mask.data,
                self.f_u, self.f_v, self.f_ud, self.f_vd, self.f_H,
                geometry.bed.data,
                rheology.B.data,
                sliding.beta.data,
                self.gamma,
                use_forcing, use_mask,
                rheology.n.value, rheology.eps_reg.value, rheology.H_reg.value,
                geometry.sigmoid_c.value,
                sliding.m.value, sliding.u_reg.value,
                sliding.water_drag.value, sliding.p.value, sliding.u0.value, sliding.b.value,
                rate,
                grid.dx, dt,
                grid.ny, grid.nx, stride, halo))

        # Identity rows: (J^T lambda)_c = lambda_c + interior contributions
        # (the latter already accumulated by the kernel)
        out_u[:,0] += adjoint.lambda_u.data[:,0]
        out_u[:,-1] += adjoint.lambda_u.data[:,-1]
        out_v[0,:] += adjoint.lambda_v.data[0,:]
        out_v[-1,:] += adjoint.lambda_v.data[-1,:]
        if grid.ssa:
            out_ud += adjoint.lambda_ud.data
            out_vd += adjoint.lambda_vd.data
        else:
            out_ud[:,0] += adjoint.lambda_ud.data[:,0]
            out_ud[:,-1] += adjoint.lambda_ud.data[:,-1]
            out_vd[0,:] += adjoint.lambda_vd.data[0,:]
            out_vd[-1,:] += adjoint.lambda_vd.data[-1,:]
        if use_mask:
            out_H += state.mask.data*adjoint.lambda_H.data

    def compute_residual(self, dt,
            use_mask=True,
            freeze_calving=False,
            return_norms=False):

        self._launch_vjp(self.r_u, self.r_v, self.r_ud, self.r_vd, self.r_H,
                dt, use_mask=use_mask, use_forcing=True,
                freeze_calving=freeze_calving)

        if return_norms:
            return (cp.linalg.norm(self.r_u),cp.linalg.norm(self.r_v),
                    cp.linalg.norm(self.r_ud),cp.linalg.norm(self.r_vd),
                    cp.linalg.norm(self.r_H))

    def compute_vjp(self, dt,
            use_mask=True,
            freeze_calving=False):

        self._launch_vjp(self.vjp_u, self.vjp_v, self.vjp_ud, self.vjp_vd,
                self.vjp_H, dt, use_mask=use_mask, use_forcing=False,
                freeze_calving=freeze_calving)


    def vanka_smooth(self, dt,
            freeze_calving=False):

        kernel = self.kernels.get_function('vanka_smooth_adjoint')
        grid_size, block_size, stride, halo = self._kernel_config

        grid = self.grid
        state = grid.state
        geometry = grid.geometry        
        rheology = grid.rheology
        sliding = grid.sliding
        calving = grid.calving
        forcing = grid.forcing

        rate = calving_rate(calving, freeze_calving)

        self.delta_lambda_u.fill(0.0)
        self.delta_lambda_v.fill(0.0)
        self.delta_lambda_ud.fill(0.0)
        self.delta_lambda_vd.fill(0.0)
        self.delta_lambda_H.fill(0.0)
        kernel(grid_size, block_size,
               (self.delta_lambda_u, self.delta_lambda_v,
                self.delta_lambda_ud, self.delta_lambda_vd, self.delta_lambda_H,
                state.u.data, state.v.data, state.ud.data, state.vd.data, state.H.data,
                state.phi.data, state.psi.data, state.dpsi_dH.data, state.xi.data, state.dxi_dH.data, state.met_J.data, state.met_xx.data, state.met_xy.data, state.met_yy.data, state.zm, state.mask.data,
                self.r_u, self.r_v, self.r_ud, self.r_vd, self.r_H,
                geometry.bed.data, rheology.B.data, sliding.beta.data,
                self.gamma,
                rheology.n.value, rheology.eps_reg.value, rheology.H_reg.value,
                geometry.sigmoid_c.value,
                sliding.m.value, sliding.u_reg.value,
                sliding.water_drag.value,
                sliding.p.value, sliding.u0.value, sliding.b.value,
                rate,
                grid.dx, dt,
                grid.ny, grid.nx, stride, halo,
                cp.float32(self.vanka_config.newton_config.momentum_damping),
                cp.float32(self.vanka_config.newton_config.momentum_damping
                           if self.vanka_config.newton_config.shear_damping is None
                           else self.vanka_config.newton_config.shear_damping),
                cp.float32(self.vanka_config.newton_config.mc_damping),
                bool(grid.ssa))
        )

    def vanka_sweep(self, dt, n_iter,
            freeze_calving=False):
        for i in range(n_iter):
            self.compute_residual(dt,freeze_calving=freeze_calving)
            self.vanka_smooth(dt,freeze_calving=freeze_calving)
            self.grid.adjoint.lambda_u.data[:] -= self.vanka_config.omega * self.delta_lambda_u
            self.grid.adjoint.lambda_v.data[:] -= self.vanka_config.omega * self.delta_lambda_v
            self.grid.adjoint.lambda_ud.data[:] -= self.vanka_config.omega * self.delta_lambda_ud
            self.grid.adjoint.lambda_vd.data[:] -= self.vanka_config.omega * self.delta_lambda_vd
            self.grid.adjoint.lambda_H.data[:] -= self.vanka_config.omega * self.delta_lambda_H

    def compute_gradient_beta(self):
        kernel = self.kernels.get_function('compute_gradient_beta')
        grid_size, block_size, stride, halo = self._kernel_config

        grid = self.grid
        state = grid.state
        adjoint = grid.adjoint
        geometry = grid.geometry        
        rheology = grid.rheology
        sliding = grid.sliding
        calving = grid.calving
        forcing = grid.forcing

        if grid.ssa:
            # SSA mode: all ud/vd rows are identity rows with no beta
            # dependence; project their multipliers out of the drag
            # transpose by passing zeroed arrays
            self.lam_free_ud.fill(0.0)
            self.lam_free_vd.fill(0.0)
            lambda_ud = self.lam_free_ud
            lambda_vd = self.lam_free_vd
        else:
            lambda_ud = adjoint.lambda_ud.data
            lambda_vd = adjoint.lambda_vd.data

        sliding.beta.grad.fill(0)
        kernel(grid_size, block_size,
               (sliding.beta.grad,
                state.u.data, state.v.data, state.ud.data, state.vd.data, state.H.data,
                adjoint.lambda_u.data, adjoint.lambda_v.data,
                lambda_ud, lambda_vd, adjoint.lambda_H.data,
                state.phi.data, state.psi.data, state.dpsi_dH.data, state.xi.data, state.dxi_dH.data, state.met_J.data, state.met_xx.data, state.met_xy.data, state.met_yy.data, state.mask.data,
                geometry.bed.data, 
                rheology.B.data, 
                sliding.beta.data,
                self.gamma,
                rheology.n.value, rheology.eps_reg.value, 
                geometry.sigmoid_c.value,
                sliding.m.value, sliding.u_reg.value, 
                sliding.water_drag.value, sliding.p.value, sliding.u0.value, sliding.b.value,
                calving_rate(calving),
                grid.dx, cp.float32(0.0),
                grid.ny, grid.nx, stride, halo)) 

    def compute_gradient_bed(self):
        kernel = self.kernels.get_function('compute_gradient_bed')
        grid_size, block_size, stride, halo = self._kernel_config

        grid = self.grid
        state = grid.state
        adjoint = grid.adjoint
        geometry = grid.geometry        
        rheology = grid.rheology
        sliding = grid.sliding
        calving = grid.calving
        forcing = grid.forcing

        geometry.bed.grad.fill(0)
        kernel(grid_size, block_size,
               (geometry.bed.grad,
                state.u.data, state.v.data, state.ud.data, state.vd.data, state.H.data,
                adjoint.lambda_u.data, adjoint.lambda_v.data,
                adjoint.lambda_ud.data, adjoint.lambda_vd.data, adjoint.lambda_H.data,
                state.phi.data, state.psi.data, state.dpsi_dH.data, state.dpsi_dbed.data, state.xi.data, state.dxi_dH.data, state.met_J.data, state.met_xx.data, state.met_xy.data, state.met_yy.data, state.mask.data,
                geometry.bed.data, 
                rheology.B.data, 
                sliding.beta.data,
                self.gamma,
                rheology.n.value, rheology.eps_reg.value, 
                geometry.sigmoid_c.value,
                sliding.m.value, sliding.u_reg.value, 
                sliding.water_drag.value, sliding.p.value, sliding.u0.value, sliding.b.value,
                calving_rate(calving),
                grid.dx, cp.float32(0.0),
                grid.ny, grid.nx, stride, halo)) 


    def compute_gradient_H_prev(self, dt):
        # Active-set rows are identity rows with no H_prev dependence; project
        # out their multipliers (see the constraint convention in cuda/common.cu)
        free = 1.0 - self.grid.state.mask.data
        self.grid.state.H_prev.grad[:,:] = -free*self.grid.adjoint.lambda_H.data[:,:]/dt

    def compute_gradient_smb(self):
        free = 1.0 - self.grid.state.mask.data
        self.grid.forcing.smb.grad[:,:] = -free*self.grid.adjoint.lambda_H.data[:,:]
  
    



