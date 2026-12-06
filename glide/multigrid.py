import cupy as cp
import numpy as np
from dataclasses import dataclass, fields, is_dataclass
from pathlib import Path
from .grid import Grid
from .operators import VankaConfig,NewtonConfig
from .field import LocalOption,BroadcastOption

class Multigrid:
    def __init__(self,n_levels: int,finest_grid=None,
            ny=None,nx=None,dx=None,
            x0=cp.float32(0.0),y0=cp.float32(0.0),crs=None,
            use_fast_math=True,stress_scheme='molho'):

        cuda_dir = Path(__file__).parent / "cuda"

        # Concatenate ice kernel files in dependency order
        cuda_files = ['common.cu', 'transfer.cu']
        cuda_source = '\n'.join((cuda_dir / f).read_text() for f in cuda_files)
        
        if use_fast_math:
            options=("--use_fast_math",)
        else:
            options=()

        self.kernels = cp.RawModule(code=cuda_source, options=options)

        if finest_grid is not None:
            print("Instantiating multigrid from existing grid")
            self.finest_grid = finest_grid
        else:
            print("Instantiating multigrid from new grid")
            self.finest_grid = Grid(ny,nx,dx,x0=x0,y0=y0,crs=crs,
                    stress_scheme=stress_scheme)

        self.n_levels = n_levels

        if n_levels is not None:
            self.create_grid_hierarchy(n_levels,restrict_fields=True)

        self.state = MGStateManager(self)
        self.geometry = MGGeometryManager(self)
        self.rheology = MGRheologyManager(self)
        self.sliding = MGSlidingManager(self)
        self.calving = MGCalvingManager(self)
        self.forcing = MGForcingManager(self)

        self._adjoint = None

    @property
    def adjoint(self):
        if self._adjoint is None:
            self._adjoint = MGAdjointManager(self)
        return self._adjoint

    def create_grid_hierarchy(self,n_levels,restrict_fields=True):
        self.levels = [self.finest_grid]
        for i in range(1,n_levels):
            coarse_grid = self.create_coarse_grid(self.levels[-1],
                restrict_fields=restrict_fields)
            self.levels.append(coarse_grid)
        return self.levels

    def create_coarse_grid(self,parent_grid,restrict_fields=True):
        child_grid = Grid(
            parent_grid.ny // 2, parent_grid.nx // 2,
            parent_grid.dx * 2,
            x0=parent_grid.x0 + parent_grid.dx/2,
            y0=parent_grid.y0 - parent_grid.dx/2,
            crs=parent_grid.crs,
            parent=parent_grid,
            stress_scheme=parent_grid.stress_scheme
        )
        parent_grid.child = child_grid
        if restrict_fields == True:
            self.restrict_state(parent_grid,child_grid)
            self.restrict_geometry(parent_grid,child_grid)
            self.restrict_rheology(parent_grid,child_grid)
            self.restrict_sliding(parent_grid,child_grid)
            self.restrict_calving(parent_grid,child_grid)
            self.restrict_forcing(parent_grid,child_grid)
        return child_grid

    def restrict_state(self,fine_grid,coarse_grid):
        self.restrict_vfacet(fine_grid.state.u.data,coarse_grid.state.u.data)
        self.restrict_hfacet(fine_grid.state.v.data,coarse_grid.state.v.data)
        if not fine_grid.ssa:
            # SSA mode: ud/vd are identically zero on every level
            self.restrict_vfacet(fine_grid.state.ud.data,coarse_grid.state.ud.data)
            self.restrict_hfacet(fine_grid.state.vd.data,coarse_grid.state.vd.data)
        self.restrict_cell(fine_grid.state.H.data,coarse_grid.state.H.data)
        self.restrict_cell(fine_grid.state.H_prev.data,coarse_grid.state.H_prev.data)
        self.restrict_cell(fine_grid.state.phi.data,coarse_grid.state.phi.data)
        self.restrict_cell(fine_grid.state.psi.data,coarse_grid.state.psi.data)
        self.restrict_cell(fine_grid.state.dpsi_dH.data,coarse_grid.state.dpsi_dH.data)
        self.restrict_cell(fine_grid.state.dpsi_dbed.data,coarse_grid.state.dpsi_dbed.data)
        self.restrict_cell(fine_grid.state.xi.data,coarse_grid.state.xi.data)
        self.restrict_cell(fine_grid.state.dxi_dH.data,coarse_grid.state.dxi_dH.data)
        # bed metric of the sliding law: restricted, like the flags (averaged J is
        # the coarse cell's true bed area; the slope of the averaged bed is not)
        for name in ('met_J', 'met_xx', 'met_xy', 'met_yy'):
            self.restrict_cell(getattr(fine_grid.state,name).data,getattr(coarse_grid.state,name).data)
        self.restrict_zeta(fine_grid,coarse_grid)
        self.restrict_cell(fine_grid.state.mask.data,coarse_grid.state.mask.data,method='max')

    def restrict_zeta(self,fine_grid,coarse_grid):
        """Zeta-metric coefficients: block means, channel by channel. The extra
        invariant is linear in them and the admissible set is convex, so the
        coarse cell's invariant stays non-negative (ZETA METRIC, cuda/common.cu)."""
        for k in range(fine_grid.state.zm.shape[0]):
            self.restrict_cell(fine_grid.state.zm[k],coarse_grid.state.zm[k])

    def restrict_zeta_down(self,start_level):
        for l in range(start_level,len(self.levels) - 1):
            self.restrict_zeta(self.levels[l],self.levels[l + 1])

    def restrict_geometry(self,fine_grid,coarse_grid):
        self.restrict_cell(fine_grid.geometry.bed.data,coarse_grid.geometry.bed.data)
        self.restrict_cell(fine_grid.geometry.depth.data,coarse_grid.geometry.depth.data)
        coarse_grid.geometry.thklim.set(fine_grid.geometry.thklim.value)
        coarse_grid.geometry.sigmoid_c.set(fine_grid.geometry.sigmoid_c.value)

    def restrict_rheology(self,fine_grid,coarse_grid):
        self.restrict_cell(fine_grid.rheology.B.data,coarse_grid.rheology.B.data)
        coarse_grid.rheology.n.set(fine_grid.rheology.n.value)
        coarse_grid.rheology.eps_reg.set(fine_grid.rheology.eps_reg.value)
        coarse_grid.rheology.H_reg.set(fine_grid.rheology.H_reg.value)
        coarse_grid.rheology.zeta_metric.set(fine_grid.rheology.zeta_metric.value)
    
    def restrict_sliding(self,fine_grid,coarse_grid):
        self.restrict_cell(fine_grid.sliding.beta.data,coarse_grid.sliding.beta.data)
        coarse_grid.sliding.m.set(fine_grid.sliding.m.value)
        coarse_grid.sliding.u_reg.set(fine_grid.sliding.u_reg.value)
        coarse_grid.sliding.water_drag.set(fine_grid.sliding.water_drag.value)
        coarse_grid.sliding.p.set(fine_grid.sliding.p.value)
        coarse_grid.sliding.u0.set(fine_grid.sliding.u0.value)
        coarse_grid.sliding.b.set(fine_grid.sliding.b.value)
        coarse_grid.sliding.water_fraction.set(fine_grid.sliding.water_fraction.value)
        coarse_grid.sliding.metric.set(fine_grid.sliding.metric.value)
        coarse_grid.sliding.N_scale_H.set(fine_grid.sliding.N_scale_H.value)
        coarse_grid.sliding.N_floor_H.set(fine_grid.sliding.N_floor_H.value)

    def restrict_calving(self,fine_grid,coarse_grid):
        coarse_grid.calving.timescale.set(fine_grid.calving.timescale.value)
        self.restrict_cell(fine_grid.calving.q.data,coarse_grid.calving.q.data)
        self.restrict_cell(fine_grid.calving.h0.data,coarse_grid.calving.h0.data)
        coarse_grid.calving.H_c.set(fine_grid.calving.H_c.value)
    
    def restrict_forcing(self,fine_grid,coarse_grid):
        self.restrict_cell(fine_grid.forcing.smb.data,coarse_grid.forcing.smb.data)

    def restrict_residual(self,fine_grid,coarse_grid):
        self.restrict_vfacet(fine_grid.forward_operators.r_u,coarse_grid.forward_operators.r_u)
        self.restrict_hfacet(fine_grid.forward_operators.r_v,coarse_grid.forward_operators.r_v)
        if not fine_grid.ssa:
            self.restrict_vfacet(fine_grid.forward_operators.r_ud,coarse_grid.forward_operators.r_ud)
            self.restrict_hfacet(fine_grid.forward_operators.r_vd,coarse_grid.forward_operators.r_vd)
        self.restrict_cell(fine_grid.forward_operators.r_H,coarse_grid.forward_operators.r_H)
   
    def restrict_vfacet(self,fine_field,coarse_field=None):
        """Restrict u-velocity (vertical face) field to coarse grid."""
        kernel = self.kernels.get_function('restrict_vfacet')
        ny, nx_plus_1 = fine_field.shape
        nx = nx_plus_1 - 1
        ny_coarse = ny // 2
        nx_coarse = nx // 2

        if coarse_field is None:
            coarse_field = cp.empty((ny_coarse, nx_coarse + 1), dtype=cp.float32)

        total_work = ny_coarse * (nx_coarse + 1)
        block_size = 256
        grid_size = (total_work + block_size - 1) // block_size

        kernel((grid_size,), (block_size,),
               (fine_field, coarse_field, ny_coarse, nx_coarse))

        return coarse_field

    def restrict_hfacet(self,fine_field,coarse_field=None):
        """Restrict u-velocity (vertical face) field to coarse grid."""
        kernel = self.kernels.get_function('restrict_hfacet')
        ny_plus_1, nx = fine_field.shape
        ny = ny_plus_1 - 1
        ny_coarse = ny // 2
        nx_coarse = nx // 2

        if coarse_field is None:
            coarse_field = cp.empty((ny_coarse + 1, nx_coarse), dtype=cp.float32)

        total_work = (ny_coarse + 1) * nx_coarse
        block_size = 256
        grid_size = (total_work + block_size - 1) // block_size

        kernel((grid_size,), (block_size,),
               (fine_field, coarse_field, ny_coarse, nx_coarse))

        return coarse_field

    def restrict_cell(self,fine_field,coarse_field=None,method='avg'):
        """Restrict u-velocity (vertical face) field to coarse grid."""
        if method == 'avg':
            kernel = self.kernels.get_function('restrict_cell_avg')
        elif method == 'max':
            kernel = self.kernels.get_function('restrict_cell_max')
        elif method == 'min':
            kernel = self.kernels.get_function('restrict_cell_min')
        elif method == 'var':
            kernel = self.kernels.get_function('restrict_cell_var')
        else:
            raise TypeError('Valid restriction methods: [avg,max,min]')

        ny, nx = fine_field.shape
        ny_coarse = ny // 2
        nx_coarse = nx // 2

        if coarse_field is None:
            coarse_field = cp.empty((ny_coarse, nx_coarse), dtype=cp.float32)

        total_work = ny_coarse * nx_coarse
        block_size = 256
        grid_size = (total_work + block_size - 1) // block_size

        kernel((grid_size,), (block_size,),
               (fine_field, coarse_field, ny_coarse, nx_coarse))

        return coarse_field

    def prolongate_vfacet(self,coarse_field, fine_field=None, method='injection'):
        """Prolongate u-velocity (vertical face) field to fine grid."""
        if method == 'injection':
            kernel = self.kernels.get_function('prolongate_vfacet_injection')
        elif method == 'bilinear':
            kernel = self.kernels.get_function('prolongate_vfacet_bilinear')
        else:
            raise TypeError('Valid prolongation methods: [injection, bilinear]')

        ny, nx_plus_1 = coarse_field.shape
        nx = nx_plus_1 - 1
        ny_fine = ny * 2
        nx_fine = nx * 2

        if fine_field is None:
            fine_field = cp.empty((ny_fine, nx_fine + 1), dtype=cp.float32)

        total_work = ny_fine * (nx_fine + 1)
        block_size = 256
        grid_size = (total_work + block_size - 1) // block_size

        kernel((grid_size,), (block_size,),
               (coarse_field, fine_field, ny_fine, nx_fine))
        return fine_field

    def prolongate_hfacet(self,coarse_field, fine_field=None, method='injection'):
        """Prolongate v-velocity (horizontal face) field to fine grid."""
        if method == 'injection':
            kernel = self.kernels.get_function('prolongate_hfacet_injection')
        elif method == 'bilinear':
            kernel = self.kernels.get_function('prolongate_hfacet_bilinear')
        else:
            raise TypeError('Valid prolongation methods: [injection, bilinear]')

        ny_plus_1, nx = coarse_field.shape
        ny = ny_plus_1 - 1
        ny_fine = ny * 2
        nx_fine = nx * 2

        if fine_field is None:
            fine_field = cp.empty((ny_fine + 1, nx_fine), dtype=cp.float32)

        total_work = (ny_fine + 1) * nx_fine
        block_size = 256
        grid_size = (total_work + block_size - 1) // block_size

        kernel((grid_size,), (block_size,),
               (coarse_field, fine_field, ny_fine, nx_fine))
        return fine_field

    def prolongate_cell(self,coarse_field, fine_field=None, method='injection'):
        """Prolongate cell-centered field to fine grid."""
        if method == 'injection':
            kernel = self.kernels.get_function('prolongate_cell_injection')
        elif method == 'bilinear':
            kernel = self.kernels.get_function('prolongate_cell_bilinear')
        else:
            raise TypeError('Valid prolongation methods: [injection, bilinear]')

        ny, nx = coarse_field.shape
        ny_fine = ny * 2
        nx_fine = nx * 2

        if fine_field is None:
            fine_field = cp.empty((ny_fine, nx_fine), dtype=cp.float32)

        total_work = ny_fine * nx_fine
        block_size = 256
        grid_size = (total_work + block_size - 1) // block_size

        kernel((grid_size,), (block_size,),
               (coarse_field, fine_field, ny_fine, nx_fine))
        return fine_field   

    def __getitem__(self,key):
        return self.levels[key]

class HierarchyFieldManager:
    def __init__(self, levels, getter, restrict,name=None):
        self._levels = levels
        self._getter = getter
        self._restrict = restrict
        self._name = name

    def set(self, value, start_level=0):
        finest = self._getter(self._levels[start_level])
        finest.set(value)
        self.restrict_down(start_level)

    def restrict_down(self, start_level):
        for l in range(start_level,len(self._levels) - 1):
            fine = self._getter(self._levels[l])
            coarse = self._getter(self._levels[l + 1])
            self._restrict(fine, coarse)

    def set_level(self, level, value):
        self._getter(self._levels[level].grid).set(value)

class MGStateManager:
    def __init__(self, mg):
        self.mg = mg
        self.u = HierarchyFieldManager(
            mg.levels,
            getter=lambda g: g.state.u,
            restrict=lambda f,c: mg.restrict_vfacet(f.data,c.data),
            name="u",
        )

        self.v = HierarchyFieldManager(
            mg.levels,
            getter=lambda g: g.state.v,
            restrict=lambda f,c: mg.restrict_hfacet(f.data,c.data),
            name="v",
        )

        self.ud = HierarchyFieldManager(
            mg.levels,
            getter=lambda g: g.state.ud,
            restrict=lambda f,c: mg.restrict_vfacet(f.data,c.data),
            name="ud",
        )

        self.vd = HierarchyFieldManager(
            mg.levels,
            getter=lambda g: g.state.vd,
            restrict=lambda f,c: mg.restrict_hfacet(f.data,c.data),
            name="vd",
        )

        self.H = HierarchyFieldManager(
            mg.levels,
            getter=lambda g: g.state.H,
            restrict=lambda f,c: mg.restrict_cell(f.data,c.data,method='avg'),
            name="H",
        )
        
        self.H_prev = HierarchyFieldManager(
            mg.levels,
            getter=lambda g: g.state.H_prev,
            restrict=lambda f,c: mg.restrict_cell(f.data,c.data,method='avg'),
            name="H_prev",
        )

        self.phi = HierarchyFieldManager(
            mg.levels,
            getter=lambda g: g.state.phi,
            restrict=lambda f,c: mg.restrict_cell(f.data,c.data,method='avg'),
            name="phi",
        )
        self.dpsi_dH = HierarchyFieldManager(
            mg.levels,
            getter=lambda g: g.state.dpsi_dH,
            restrict=lambda f,c: mg.restrict_cell(f.data,c.data,method='avg'),
            name="dpsi_dH",
        )
        self.dpsi_dbed = HierarchyFieldManager(
            mg.levels,
            getter=lambda g: g.state.dpsi_dbed,
            restrict=lambda f,c: mg.restrict_cell(f.data,c.data,method='avg'),
            name="dpsi_dbed",
        )
        self.psi = HierarchyFieldManager(
            mg.levels,
            getter=lambda g: g.state.psi,
            restrict=lambda f,c: mg.restrict_cell(f.data,c.data,method='avg'),
            name="psi",
        )
        self.xi = HierarchyFieldManager(
            mg.levels,
            getter=lambda g: g.state.xi,
            restrict=lambda f,c: mg.restrict_cell(f.data,c.data,method='avg'),
            name="xi",
        )
        self.dxi_dH = HierarchyFieldManager(
            mg.levels,
            getter=lambda g: g.state.dxi_dH,
            restrict=lambda f,c: mg.restrict_cell(f.data,c.data,method='avg'),
            name="dxi_dH",
        )
        for met_name in ('met_J', 'met_xx', 'met_xy', 'met_yy'):
            setattr(self, met_name, HierarchyFieldManager(
                mg.levels,
                getter=lambda g, n=met_name: getattr(g.state, n),
                restrict=lambda f,c: mg.restrict_cell(f.data,c.data,method='avg'),
                name=met_name,
            ))

        self.mask = HierarchyFieldManager(
            mg.levels,
            getter=lambda g: g.state.mask,
            restrict=lambda f,c: mg.restrict_cell(f.data,c.data,method='max'),
            name="mask",
        )

    def __repr__(self):
        return f'Top-level ({self.mg.n_levels} levels): \n'+self.mg.levels[0].state.__repr__()

class MGAdjointManager:
    def __init__(self, mg):
        self.mg = mg
        self.lambda_u = HierarchyFieldManager(
            mg.levels,
            getter=lambda g: g.adjoint.lambda_u,
            restrict=lambda f,c: mg.restrict_vfacet(f.data,c.data),
            name="lambda_u",
        )

        self.lambda_v = HierarchyFieldManager(
            mg.levels,
            getter=lambda g: g.adjoint.lambda_v,
            restrict=lambda f,c: mg.restrict_hfacet(f.data,c.data),
            name="lambda_v",
        )

        self.lambda_ud = HierarchyFieldManager(
            mg.levels,
            getter=lambda g: g.adjoint.lambda_ud,
            restrict=lambda f,c: mg.restrict_vfacet(f.data,c.data),
            name="lambda_ud",
        )

        self.lambda_vd = HierarchyFieldManager(
            mg.levels,
            getter=lambda g: g.adjoint.lambda_vd,
            restrict=lambda f,c: mg.restrict_hfacet(f.data,c.data),
            name="lambda_vd",
        )

        self.lambda_H = HierarchyFieldManager(
            mg.levels,
            getter=lambda g: g.adjoint.lambda_H,
            restrict=lambda f,c: mg.restrict_cell(f.data,c.data,method='avg'),
            name="lambda_H",
        )
        
    def __repr__(self):
        return f'Top-level ({self.mg.n_levels} levels): \n'+self.mg.levels[0].adjoint.__repr__()

class MGGeometryManager:
    def __init__(self, mg):
        self.mg = mg
        self.bed = HierarchyFieldManager(
            mg.levels,
            getter=lambda g: g.geometry.bed,
            restrict=lambda f,c: mg.restrict_cell(f.data,c.data,method='avg'),
            name="bed",
        )

        self.depth = HierarchyFieldManager(
            mg.levels,
            getter=lambda g: g.geometry.depth,
            restrict=lambda f,c: mg.restrict_cell(f.data,c.data,method='avg'),
            name="depth",
        )


        self.sigmoid_c = HierarchyFieldManager(
            mg.levels,
            getter=lambda g: g.geometry.sigmoid_c,
            restrict=lambda f,c: c.set(f.value),
            name="sigmoid_c",
        )
        
        self.thklim = HierarchyFieldManager(
            mg.levels,
            getter=lambda g: g.geometry.thklim,
            restrict=lambda f,c: c.set(f.value),
            name="thklim",
        )
    def __repr__(self):
        return f'Top-level ({self.mg.n_levels} levels): \n'+self.mg.levels[0].geometry.__repr__()

class MGRheologyManager:
    def __init__(self, mg):
        self.mg = mg
        self.B = HierarchyFieldManager(
            mg.levels,
            getter=lambda g: g.rheology.B,
            restrict=lambda f,c: mg.restrict_cell(f.data,c.data,method='avg'),
            name="B",
        )

        self.n = HierarchyFieldManager(
            mg.levels,
            getter=lambda g: g.rheology.n,
            restrict=lambda f,c: c.set(f.value),
            name="n",
        )

        self.eps_reg = HierarchyFieldManager(
            mg.levels,
            getter=lambda g: g.rheology.eps_reg,
            restrict=lambda f,c: c.set(f.value),
            name="eps_reg",
        )

        self.H_reg = HierarchyFieldManager(
            mg.levels,
            getter=lambda g: g.rheology.H_reg,
            restrict=lambda f,c: c.set(f.value),
            name="H_reg",
        )
        self.zeta_metric = HierarchyFieldManager(
            mg.levels,
            getter=lambda g: g.rheology.zeta_metric,
            restrict=lambda f,c: c.set(f.value),
            name="zeta_metric",
        )
    def __repr__(self):
        return f'Top-level ({self.mg.n_levels} levels): \n'+self.mg.levels[0].rheology.__repr__()

class MGSlidingManager:
    def __init__(self, mg):
        self.mg = mg
        self.beta = HierarchyFieldManager(
            mg.levels,
            getter=lambda g: g.sliding.beta,
            restrict=lambda f,c: mg.restrict_cell(f.data,c.data,method='avg'),
            name="beta",
        )

        self.m = HierarchyFieldManager(
            mg.levels,
            getter=lambda g: g.sliding.m,
            restrict=lambda f,c: c.set(f.value),
            name="m",
        )
        
        self.u_reg = HierarchyFieldManager(
            mg.levels,
            getter=lambda g: g.sliding.u_reg,
            restrict=lambda f,c: c.set(f.value),
            name="u_reg",
        )
        
        self.water_drag = HierarchyFieldManager(
            mg.levels,
            getter=lambda g: g.sliding.water_drag,
            restrict=lambda f,c: c.set(f.value),
            name="water_drag",
        )
        
        self.p = HierarchyFieldManager(
            mg.levels,
            getter=lambda g: g.sliding.p,
            restrict=lambda f,c: c.set(f.value),
            name="p",
        )

        self.u0 = HierarchyFieldManager(
            mg.levels,
            getter=lambda g: g.sliding.u0,
            restrict=lambda f,c: c.set(f.value),
            name="u0",
        )

        self.b = HierarchyFieldManager(
            mg.levels,
            getter=lambda g: g.sliding.b,
            restrict=lambda f,c: c.set(f.value),
            name="b",
        )

        self.water_fraction = HierarchyFieldManager(
            mg.levels,
            getter=lambda g: g.sliding.water_fraction,
            restrict=lambda f,c: c.set(f.value),
            name="water_fraction",
        )

        self.metric = HierarchyFieldManager(
            mg.levels,
            getter=lambda g: g.sliding.metric,
            restrict=lambda f,c: c.set(f.value),
            name="metric",
        )

        self.N_scale_H = HierarchyFieldManager(
            mg.levels,
            getter=lambda g: g.sliding.N_scale_H,
            restrict=lambda f,c: c.set(f.value),
            name="N_scale_H",
        )

        self.N_floor_H = HierarchyFieldManager(
            mg.levels,
            getter=lambda g: g.sliding.N_floor_H,
            restrict=lambda f,c: c.set(f.value),
            name="N_floor_H",
        )

    def __repr__(self):
        return f'Top-level ({self.mg.n_levels} levels): \n'+self.mg.levels[0].sliding.__repr__()

class MGCalvingManager:
    def __init__(self, mg):
        self.mg = mg
        self.timescale = HierarchyFieldManager(
            mg.levels,
            getter=lambda g: g.calving.timescale,
            restrict=lambda f,c: c.set(f.value),
            name="timescale",
        )
        
        self.q = HierarchyFieldManager(
            mg.levels,
            getter=lambda g: g.calving.q,
            restrict=lambda f,c: mg.restrict_cell(f.data,c.data,method='avg'),
            name="q",
        )

        self.h0 = HierarchyFieldManager(
            mg.levels,
            getter=lambda g: g.calving.h0,
            restrict=lambda f,c: mg.restrict_cell(f.data,c.data,method='avg'),
            name="h0",
        )

        self.H_c = HierarchyFieldManager(
            mg.levels,
            getter=lambda g: g.calving.H_c,
            restrict=lambda f,c: c.set(f.value),
            name="H_c",
        )

    def __repr__(self):
        return f'Top-level ({self.mg.n_levels} levels): \n'+self.mg.levels[0].calving.__repr__()

class MGForcingManager:
    def __init__(self, mg):
        self.mg = mg
        self.smb = HierarchyFieldManager(
            mg.levels,
            getter=lambda g: g.forcing.smb,
            restrict=lambda f,c: mg.restrict_cell(f.data,c.data,method='avg'),
            name="smb",
        )

    def __repr__(self):
        return f'Top-level ({self.mg.n_levels} levels): \n'+self.mg.levels[0].forcing.__repr__()

class FASCDSolver:
    def __init__(self,multigrid):
        self.multigrid = multigrid
        self.levels = [FASCDLevel(grid, FASCDScratch(grid)) for grid in multigrid.levels]

        self._fas_config = FASCDConfig()
        self.fas_options = FASCDOptions(self._fas_config)
        
        self.vanka_options = VankaOptions(
            self.levels,
            getter=lambda lev: lev.grid.forward_operators.vanka_config,
        )

        self.n_levels = len(self.levels)
        self.dt = None
        self._trace_solve = 0
        self._trace_cycle = 0
        self._trace_mask = None
        self._dumped = []
        self._in_cold_start = False
        # Experiment hooks (not config): correction_hook(l, level) is called on
        # the prolongated coarse correction (level.scratch.z_*) before it is
        # applied; h_prolongation is the prolongation of its H component.
        self.correction_hook = None
        self.h_prolongation = 'injection'
        self._corr_scale = 1.0
        self.last_solve = None

    def trace(self, l, label):
        """Append one diagnostic row to FASCDConfig.trace_file: the level-l
        residual (the solver's norm, freeze_phi) split by cell class --
        'calving' (active ice with psi < 0.5), 'front' (active cells within 2
        cells of a calving cell), 'constrained' (active set, mask >= 0.5),
        'interior' (the rest) -- as the H norm, the momentum norm (u, v, ud,
        vd facets averaged onto cells), the cell count and the largest |r_H|
        with its location; plus the number of active-set flips since the
        previous row. Costs one residual evaluation per row; off by default."""
        path = self._fas_config.trace_file
        if not path:
            return
        from cupyx.scipy.ndimage import binary_dilation
        grid = self.levels[l].grid
        ops = grid.forward_operators
        ops.compute_residual(self.dt, freeze_phi=True)
        mask = grid.state.mask.data >= 0.5
        calving = (~mask) & (grid.state.psi.data < 0.5)
        front = binary_dilation(binary_dilation(calving)) & ~calving & ~mask
        interior = ~(mask | calving | front)
        rH = ops.r_H
        mom = (0.5 * (cp.abs(ops.r_u[:, 1:]) + cp.abs(ops.r_u[:, :-1]))
               + 0.5 * (cp.abs(ops.r_v[1:, :]) + cp.abs(ops.r_v[:-1, :])))
        if not grid.ssa:
            mom += (0.5 * (cp.abs(ops.r_ud[:, 1:]) + cp.abs(ops.r_ud[:, :-1]))
                    + 0.5 * (cp.abs(ops.r_vd[1:, :]) + cp.abs(ops.r_vd[:-1, :])))
        flips = -1 if self._trace_mask is None else int((mask != self._trace_mask).sum())
        self._trace_mask = mask.copy()
        k = int(cp.argmax(cp.abs(rH)))
        i, j = divmod(k, grid.nx)
        cells = [f'{self._trace_solve},{self._trace_cycle},{l},{label},{flips},{i},{j},{float(rH[i, j]):.4g}']
        for m in (calving, front, mask, interior):
            cells.append(f'{int(m.sum())},{float(cp.sqrt((rH[m] ** 2).sum())):.4g},'
                         f'{float(cp.sqrt((mom[m] ** 2).sum())):.4g}')
        new = not Path(path).exists()
        with open(path, 'a') as f:
            if new:
                f.write('solve,cycle,level,point,mask_flips,imax,jmax,rH_max,'
                        + ','.join(f'n_{c},rH_{c},rmom_{c}' for c in
                                   ('calving', 'front', 'constrained', 'interior')) + '\n')
            f.write(','.join(cells) + '\n')

    def solve(self,dt,start_level=0,report_norms=True):
        # Coerce once: kernels take a 4-byte float, and cupy packs a python
        # float as float64, silently misaligning every argument after dt
        dt = cp.float32(dt)
        self.dt = dt
        theta = self._fas_config.coarse_thinning_fraction
        if not 0.0 <= float(theta) <= 1.0:
            raise ValueError(f'coarse_thinning_fraction must lie in [0, 1] (admissibility), got {theta}')

        start_level_ = self.multigrid.levels[start_level]
        cold_dt = self._fas_config.cold_start_dt
        if (cold_dt and float(dt) > float(cold_dt) and not self._in_cold_start
                and not bool(cp.any(start_level_.state.u.data)) and not bool(cp.any(start_level_.state.v.data))):
            keep = {n: getattr(start_level_.state, n).data.copy()
                    for n in ('H', 'H_prev', 'mask', 'phi', 'psi', 'xi', 'dxi_dH')
                    if getattr(start_level_.state, n, None) is not None}
            # the real step keeps the COLD residual as the reference of its
            # relative tolerance (the warm start's is larger, which would
            # loosen the absolute accuracy of the step)
            start_level_.forward_operators.set_rhs(dt)
            r_cold = start_level_.forward_operators.compute_residual(dt, return_norms=True)
            r0_reference = cp.sqrt(sum(x ** 2 for x in r_cold))
            if self._fas_config.report_norms:
                print(f"  cold start: initializing the velocities with a dt = {float(cold_dt):g} solve")
            self._in_cold_start = True
            try:
                self.solve(cp.float32(cold_dt), start_level=start_level, report_norms=report_norms)
            finally:
                self._in_cold_start = False
            for n, a in keep.items():
                getattr(start_level_.state, n).data[:] = a
            self.dt = dt
        else:
            r0_reference = None
        dump_dir = self._fas_config.dump_dir
        if dump_dir and self._fas_config.dump_max > 0:
            from .dump import snapshot
            snap = snapshot(start_level_)
        else:
            snap = None
        start_level_.forward_operators.set_rhs(dt)

        ru_init,rv_init,rud_init,rvd_init,rH_init = start_level_.forward_operators.compute_residual(dt,return_norms=True)
        initial_residual_norm = cp.sqrt(ru_init**2 + rv_init**2 + rud_init**2 + rvd_init**2 + rH_init**2)
        if r0_reference is not None:
            initial_residual_norm = cp.minimum(initial_residual_norm, r0_reference)
        relative_residual_norm = cp.float32(1.0)

        if self._fas_config.report_norms:
            print(f"  Initial:   |r0|     = {initial_residual_norm:.2e}, "
                  f"|r_u| = {float(ru_init):.2e}, "
                  f"|r_v| = {float(rv_init):.2e}, "
                  f"|r_ud| = {float(rud_init):.2e}, "
                  f"|r_vd| = {float(rvd_init):.2e}, "
                  f"|r_H| = {float(rH_init):.2e}")

        absolute_residual_norm = initial_residual_norm
        iteration = 0
        self._trace_solve += 1
        self._trace_mask = None
        rel, ab, n_cycles = self._solve_loop(dt, start_level, start_level_, initial_residual_norm,
                                             relative_residual_norm, absolute_residual_norm)
        rel, ab = float(rel), float(ab)
        converged = (rel <= float(self._fas_config.relative_tolerance)
                     or ab <= float(self._fas_config.absolute_tolerance))
        finite = bool(np.isfinite(ab))
        self.last_solve = dict(converged=converged and finite, finite=finite, cycles=n_cycles,
                               rel=rel, abs=ab, r0=float(initial_residual_norm))
        if snap is not None and not (converged and finite):
            from pathlib import Path
            from .dump import save_solve_state
            Path(dump_dir).mkdir(parents=True, exist_ok=True)
            path = Path(dump_dir) / f'solve_{self._trace_solve:04d}.npz'
            while len(self._dumped) >= self._fas_config.dump_max:
                old = self._dumped.pop(0)
                if old.exists():
                    old.unlink()
            save_solve_state(path, start_level_, snap, dt, self, start_level,
                             info=dict(self.last_solve, solve=self._trace_solve))
            self._dumped.append(path)
            print(f'  dumped unconverged solve {self._trace_solve} to {path}')
        if not finite and self._fas_config.raise_on_nonfinite:
            where = f' (starting state dumped to {path})' if snap is not None else ''
            raise FloatingPointError(
                f'forward solve {self._trace_solve} ended with a non-finite residual '
                f'after {n_cycles} V-cycles, dt = {float(dt):g}{where}')

    def _solve_loop(self, dt, start_level, start_level_, initial_residual_norm,
                    relative_residual_norm, absolute_residual_norm):
        iteration = 0
        while (relative_residual_norm > self._fas_config.relative_tolerance 
                and absolute_residual_norm > self._fas_config.absolute_tolerance
                and iteration < self._fas_config.maximum_vcycles):
            self._trace_cycle = iteration
            if self._fas_config.backtrack:
                grid = start_level_
                keep = ('u', 'v', 'ud', 'vd', 'H', 'mask', 'phi', 'psi', 'xi', 'dxi_dH')
                saved = {n: getattr(grid.state, n).data.copy() for n in keep
                         if getattr(grid.state, n, None) is not None}
                scales = tuple(self._fas_config.backtrack_scales)
                for k, sc in enumerate(scales):
                    self._corr_scale = float(sc)
                    self.vcycle(start_level,finest=True)
                    ru,rv,rud,rvd,rH = start_level_.forward_operators.compute_residual(dt,freeze_phi=True,return_norms=True)
                    new = cp.sqrt(ru**2 + rv**2 + rud**2 + rvd**2 + rH**2)
                    if bool(cp.isfinite(new)) and new < absolute_residual_norm or k == len(scales) - 1:
                        break
                    for n, a in saved.items():
                        getattr(grid.state, n).data[:] = a
                self._corr_scale = 1.0
                if self._fas_config.report_norms and sc != 1.0:
                    print(f"  (coarse correction scaled by {sc:g})")
            else:
                self.vcycle(start_level,finest=True)
                ru,rv,rud,rvd,rH = start_level_.forward_operators.compute_residual(dt,freeze_phi=True,return_norms=True)

            absolute_residual_norm = cp.sqrt(ru**2 + rv**2 + rud**2 + rvd**2 + rH**2)
            relative_residual_norm = absolute_residual_norm / initial_residual_norm
            if self._fas_config.report_norms:
                print(f"  V-cycle {iteration}: |r|/|r0| = {relative_residual_norm:.2e}, "
                      f"|r_u| = {float(ru):.2e}, "
                      f"|r_v| = {float(rv):.2e}, "
                      f"|r_ud| = {float(rud):.2e}, "
                      f"|r_vd| = {float(rvd):.2e}, "
                      f"|r_H| = {float(rH):.2e}")
            iteration += 1
            if not bool(cp.isfinite(absolute_residual_norm)):
                # further V-cycles cannot recover a non-finite state
                print(f"  non-finite residual after V-cycle {iteration - 1}: stopping the solve")
                break
        return relative_residual_norm, absolute_residual_norm, iteration

        
    def vcycle(self, l, finest=False):
        """
        FASCD V-cycle for the coupled SSA + mass conservation system.

        Full Approximation Scheme with Constrained Descent handles the
        thickness inequality constraint H >= gamma via an active set method.

        Parameters
        ----------
        l : Current grid level
        """
        coarse = not finest
        mg = self.multigrid
        dt = self.dt
        level = self.levels[l]
        
        if finest:
            level.scratch.w_u[:,:] = level.grid.state.u.data[:,:]
            level.scratch.w_v[:,:] = level.grid.state.v.data[:,:]
            if not level.grid.ssa:
                level.scratch.w_ud[:,:] = level.grid.state.ud.data[:,:]
                level.scratch.w_vd[:,:] = level.grid.state.vd.data[:,:]
            level.scratch.w_H[:,:] = level.grid.state.H.data[:,:]
            level.scratch.chi[:,:] = level.grid.geometry.thklim.value - level.grid.state.H.data
            self.trace(l, 'start')

        if l == self.n_levels - 1:
            # Coarsest level: direct solve
            level.grid.forward_operators.gamma[:,:] = level.scratch.w_H[:,:] + level.scratch.chi[:,:]
            level.grid.forward_operators.vanka_sweep(self.dt,
                self._fas_config.coarsest_steps,
                freeze_calving=coarse and self._fas_config.freeze_coarse_calving,
                freeze_phi=coarse and self._fas_config.freeze_coarse_phi
            )
            level.grid.forward_operators.gamma.fill(level.grid.geometry.thklim.value)
            return

        next_level = self.levels[l+1]

        # Restrict constraint defect
        mg.restrict_cell(level.scratch.chi, next_level.scratch.chi, method='max')
        theta = self._fas_config.coarse_thinning_fraction
        if theta != 1.0:
            next_level.scratch.chi *= cp.float32(theta)

        # Prolongate and compute local constraint adjustment
        mg.prolongate_cell(-next_level.scratch.chi, level.scratch.phi, method='injection')
        level.scratch.phi[:,:] += level.scratch.chi

        # Pre-smooth with local constraint
        level.grid.forward_operators.gamma[:, :] = level.scratch.w_H + level.scratch.phi
        level.grid.forward_operators.vanka_sweep(self.dt,self._fas_config.pre_steps,
                freeze_calving=coarse and self._fas_config.freeze_coarse_calving,
                freeze_phi=coarse and self._fas_config.freeze_coarse_phi)
        level.grid.forward_operators.gamma.fill(level.grid.geometry.thklim.value)
        if finest:
            self.trace(l, 'pre')

        # Compute coarse grid correction
        level.scratch.y_u[:,:] = level.grid.state.u.data - level.scratch.w_u
        level.scratch.y_v[:,:] = level.grid.state.v.data - level.scratch.w_v
        ssa = level.grid.ssa
        if not ssa:
            level.scratch.y_ud[:,:] = level.grid.state.ud.data - level.scratch.w_ud
            level.scratch.y_vd[:,:] = level.grid.state.vd.data - level.scratch.w_vd
        level.scratch.y_H[:,:] = level.grid.state.H.data - level.scratch.w_H

        # Restrict solution to child
        mg.restrict_state(level.grid,next_level.grid)
        next_level.scratch.w_u[:,:] = next_level.grid.state.u.data[:,:]
        next_level.scratch.w_v[:,:] = next_level.grid.state.v.data[:,:]
        if not ssa:
            next_level.scratch.w_ud[:,:] = next_level.grid.state.ud.data[:,:]
            next_level.scratch.w_vd[:,:] = next_level.grid.state.vd.data[:,:]
        next_level.scratch.w_H[:,:] = next_level.grid.state.H.data[:,:]

        # Compute and restrict residual
        level.grid.forward_operators.compute_residual(dt, use_mask=False, 
                freeze_calving=coarse and self._fas_config.freeze_coarse_calving,
                freeze_phi=True)
        mg.restrict_residual(level.grid,next_level.grid)

        # Form coarse grid RHS: f_c = F_c(I_h^H u_h) - I_h^H r_h
        next_level.grid.forward_operators.compute_residual(dt, use_mask=False, 
                operator_only=True, 
                freeze_calving=self._fas_config.freeze_coarse_calving,
                freeze_phi=self._fas_config.freeze_coarse_phi)

        next_level.grid.forward_operators.f_u[:,:] = next_level.grid.forward_operators.F_u[:,:] - next_level.grid.forward_operators.r_u[:,:]
        next_level.grid.forward_operators.f_v[:,:] = next_level.grid.forward_operators.F_v[:,:] - next_level.grid.forward_operators.r_v[:,:]
        if not ssa:
            next_level.grid.forward_operators.f_ud[:,:] = next_level.grid.forward_operators.F_ud[:,:] - next_level.grid.forward_operators.r_ud[:,:]
            next_level.grid.forward_operators.f_vd[:,:] = next_level.grid.forward_operators.F_vd[:,:] - next_level.grid.forward_operators.r_vd[:,:]
        next_level.grid.forward_operators.f_H[:,:] = next_level.grid.forward_operators.F_H[:,:] - next_level.grid.forward_operators.r_H[:,:]

        # Recursive call
        self.vcycle(l+1)

        # Compute coarse correction
        next_level.scratch.z_u[:] = next_level.grid.state.u.data - next_level.scratch.w_u
        next_level.scratch.z_v[:] = next_level.grid.state.v.data - next_level.scratch.w_v
        if not ssa:
            next_level.scratch.z_ud[:] = next_level.grid.state.ud.data - next_level.scratch.w_ud
            next_level.scratch.z_vd[:] = next_level.grid.state.vd.data - next_level.scratch.w_vd
        next_level.scratch.z_H[:] = next_level.grid.state.H.data - next_level.scratch.w_H

        # Prolongate correction
        mg.prolongate_vfacet(next_level.scratch.z_u,level.scratch.z_u,method='bilinear')
        mg.prolongate_hfacet(next_level.scratch.z_v,level.scratch.z_v,method='bilinear')
        if not ssa:
            mg.prolongate_vfacet(next_level.scratch.z_ud,level.scratch.z_ud,method='bilinear')
            mg.prolongate_hfacet(next_level.scratch.z_vd,level.scratch.z_vd,method='bilinear')
        mg.prolongate_cell(next_level.scratch.z_H,level.scratch.z_H,method=self.h_prolongation)
        if self._corr_scale != 1.0:
            # backtracking (FASCDConfig.backtrack): applied at every level. A
            # zero scale must discard the correction even when a coarse level
            # went non-finite (0 * NaN = NaN), so it is assigned, not scaled
            zs = [level.scratch.z_u, level.scratch.z_v, level.scratch.z_H]
            if not ssa:
                zs += [level.scratch.z_ud, level.scratch.z_vd]
            for z in zs:
                if self._corr_scale == 0.0:
                    z.fill(0.0)
                else:
                    z *= self._corr_scale
        if self.correction_hook is not None:
            self.correction_hook(l, level)

        # Apply correction
        level.scratch.z_u[:,:] += level.scratch.y_u[:,:]
        level.scratch.z_v[:,:] += level.scratch.y_v[:,:]
        if not ssa:
            level.scratch.z_ud[:,:] += level.scratch.y_ud[:,:]
            level.scratch.z_vd[:,:] += level.scratch.y_vd[:,:]
        level.scratch.z_H[:,:] += level.scratch.y_H[:,:]

        level.grid.state.u.data[:,:] = level.scratch.w_u + level.scratch.z_u
        level.grid.state.v.data[:,:] = level.scratch.w_v + level.scratch.z_v
        if not ssa:
            level.grid.state.ud.data[:,:] = level.scratch.w_ud + level.scratch.z_ud
            level.grid.state.vd.data[:,:] = level.scratch.w_vd + level.scratch.z_vd
        level.grid.state.H.data[:,:] = level.scratch.w_H + level.scratch.z_H
        if finest:
            self.trace(l, 'coarse')

        # Post-smooth
        level.grid.forward_operators.gamma[:, :] = level.scratch.w_H + level.scratch.chi
        level.grid.forward_operators.vanka_sweep(self.dt,self._fas_config.post_steps,
                freeze_calving=coarse and self._fas_config.freeze_coarse_calving,
                freeze_phi=coarse and self._fas_config.freeze_coarse_phi)
        level.grid.forward_operators.gamma.fill(level.grid.geometry.thklim.value)

        if finest:
            self.trace(l, 'post')
            n, chunk = self._fas_config.finest_steps, self._fas_config.trace_every
            if not self._fas_config.trace_file:
                chunk = n
            done = 0
            while done < n:
                k = min(chunk, n - done)
                level.grid.forward_operators.vanka_sweep(self.dt, k,
                    freeze_phi=False,
                    freeze_calving=False)
                done += k
                self.trace(l, f'fine{done}')

class FASCDScratch:
    def __init__(self,grid):
        ny,nx = grid.ny,grid.nx
        
        self.w_u = cp.zeros((grid.ny,grid.nx+1),dtype=cp.float32)
        self.w_v = cp.zeros((grid.ny+1,grid.nx),dtype=cp.float32)
        self.w_ud = cp.zeros((grid.ny,grid.nx+1),dtype=cp.float32)
        self.w_vd = cp.zeros((grid.ny+1,grid.nx),dtype=cp.float32)
        self.w_H = cp.zeros((grid.ny,grid.nx),dtype=cp.float32)

        self.y_u = cp.zeros((grid.ny,grid.nx+1),dtype=cp.float32)
        self.y_v = cp.zeros((grid.ny+1,grid.nx),dtype=cp.float32)
        self.y_ud = cp.zeros((grid.ny,grid.nx+1),dtype=cp.float32)
        self.y_vd = cp.zeros((grid.ny+1,grid.nx),dtype=cp.float32)
        self.y_H = cp.zeros((grid.ny,grid.nx),dtype=cp.float32)

        self.z_u = cp.zeros((grid.ny,grid.nx+1),dtype=cp.float32)
        self.z_v = cp.zeros((grid.ny+1,grid.nx),dtype=cp.float32)
        self.z_ud = cp.zeros((grid.ny,grid.nx+1),dtype=cp.float32)
        self.z_vd = cp.zeros((grid.ny+1,grid.nx),dtype=cp.float32)
        self.z_H = cp.zeros((grid.ny,grid.nx),dtype=cp.float32)

        self.chi = cp.zeros((grid.ny,grid.nx),dtype=cp.float32)
        self.phi = cp.zeros((grid.ny,grid.nx),dtype=cp.float32)

@dataclass
class FASCDLevel:
    grid: Grid
    scratch: FASCDScratch

@dataclass
class FASCDConfig:
    freeze_coarse_calving: bool = True
    freeze_coarse_phi: bool = True
    # Diagnostics (FASCDSolver.trace): CSV file receiving, at fixed points of
    # every finest-level V-cycle, the residual split by cell class; None = off.
    # trace_every = the chunk (sweeps) at which the finest sweeps are traced.
    trace_file: str | None = None
    trace_every: int = 25
    # Save-and-replay (glide/dump.py): directory receiving the starting state
    # of every solve that ends unconverged or non-finite; the most recent
    # dump_max files are kept (older ones deleted, so the failure that ends
    # a run is always on disk); None = off.
    dump_dir: str | None = None
    dump_max: int = 5
    # Backtracking coarse correction: accept a V-cycle only if it lowers the
    # finest-level residual norm; otherwise restore the state and repeat it
    # with every prolongated coarse correction scaled by the next entry of
    # backtrack_scales (the last, 0, is pure smoothing and is kept whatever
    # it gives). Near the calving fronts the coarse grids cannot represent
    # the thin, fast aprons (a boundary layer of length u tau), and their
    # thickness correction there can be O(1) wrong -- the cause of the
    # stalls / divergences that extra finest sweeps were absorbing.
    backtrack: bool = False
    # Raise FloatingPointError when a solve ends with a non-finite residual
    # (after writing its dump), so the run stops instead of stepping on
    # from a NaN state.
    raise_on_nonfinite: bool = True
    # Cold start: a solve that starts from zero velocities with dt larger
    # than cold_start_dt first solves the same state at dt = cold_start_dt,
    # keeps those velocities and restores the thickness state, then takes the
    # real step. At large dt the thickness row of each Vanka patch is weak
    # (1 / dt), and from u = 0 a few patches on steep ice beside calving cells
    # took Newton steps of 1e4-1e6 in the first sweep (the first step of 1 km
    # Greenland runs at dt 25). None = off.
    cold_start_dt: float | None = None
    backtrack_scales: tuple = (1.0, 0.5, 0.25, 0.0)
    # Split of the thinning room between coarse correction and pre-smoother:
    # the coarse obstacle is chi_c = coarse_thinning_fraction * max_block(chi)
    # (chi = thklim - H <= 0). With injection the fine part
    # phi = chi - P chi_c and the coarse part sum to chi exactly, and zero
    # stays feasible in both for any value in [0, 1], so H >= thklim holds.
    # 1 is standard FASCD: the coarse grid gets all of each block minimum's
    # room above thklim, and the block's thinnest cell cannot thin at all in
    # pre-smoothing (10-12 % of Greenland's thick ice pinned in thinning
    # steps). Below 1 the pre-smoother keeps a share of it; blocks touching
    # the bound (max_block chi = 0) are unaffected. 0.9 removed the pinning
    # and the Scoresby Sund coarse burst on the 900 m example
    # (talks/experiments/pinning.py); 0.5 starves the coarse grid.
    coarse_thinning_fraction: float = 1.0
    coarsest_steps: int = 200
    pre_steps: int = 10
    post_steps: int = 20
    finest_steps: int = 50
    maximum_vcycles: int = 10
    relative_tolerance: cp.float32 = cp.float32(1e-3)
    absolute_tolerance: cp.float32 = cp.float32(5.0)
    report_norms: bool = True

def dataclass_field_names(cls):
    return [f.name for f in fields(cls)]

def validate_kwargs(config_cls, kwargs):
    valid = set(dataclass_field_names(config_cls))
    unknown = set(kwargs) - valid
    if unknown:
        raise AttributeError(
            f"Unknown {config_cls.__name__} option(s): {sorted(unknown)}. "
            f"Valid options are: {sorted(valid)}"
        )

class FASCDOptions:
    """
    User-facing wrapper around a single FASCDConfig.
    """

    def __init__(self, config: FASCDConfig):
        self._config = config

        self.options = ['freeze_coarse_calving',
            'freeze_coarse_phi',
            'trace_file',
            'trace_every',
            'dump_dir',
            'dump_max',
            'backtrack',
            'backtrack_scales',
            'coarse_thinning_fraction',
            'raise_on_nonfinite',
            'cold_start_dt',
            'coarsest_steps',
            'pre_steps',
            'post_steps',
            'finest_steps']

        self.freeze_coarse_calving = LocalOption(
            getter=lambda: self._config.freeze_coarse_calving,
            setter=lambda v: setattr(self._config, "freeze_coarse_calving", v),
            name="freeze_coarse_calving",
        )
        self.freeze_coarse_phi = LocalOption(
            getter=lambda: self._config.freeze_coarse_phi,
            setter=lambda v: setattr(self._config, "freeze_coarse_phi", v),
            name="freeze_coarse_phi",
        )
        self.backtrack = LocalOption(
            getter=lambda: self._config.backtrack,
            setter=lambda v: setattr(self._config, "backtrack", v),
            name="backtrack",
        )
        self.cold_start_dt = LocalOption(
            getter=lambda: self._config.cold_start_dt,
            setter=lambda v: setattr(self._config, "cold_start_dt", v),
            name="cold_start_dt",
        )
        self.raise_on_nonfinite = LocalOption(
            getter=lambda: self._config.raise_on_nonfinite,
            setter=lambda v: setattr(self._config, "raise_on_nonfinite", v),
            name="raise_on_nonfinite",
        )
        self.backtrack_scales = LocalOption(
            getter=lambda: self._config.backtrack_scales,
            setter=lambda v: setattr(self._config, "backtrack_scales", v),
            name="backtrack_scales",
        )
        self.coarse_thinning_fraction = LocalOption(
            getter=lambda: self._config.coarse_thinning_fraction,
            setter=lambda v: setattr(self._config, "coarse_thinning_fraction", v),
            name="coarse_thinning_fraction",
        )
        self.dump_dir = LocalOption(
            getter=lambda: self._config.dump_dir,
            setter=lambda v: setattr(self._config, "dump_dir", v),
            name="dump_dir",
        )
        self.dump_max = LocalOption(
            getter=lambda: self._config.dump_max,
            setter=lambda v: setattr(self._config, "dump_max", v),
            name="dump_max",
        )
        self.trace_file = LocalOption(
            getter=lambda: self._config.trace_file,
            setter=lambda v: setattr(self._config, "trace_file", v),
            name="trace_file",
        )
        self.trace_every = LocalOption(
            getter=lambda: self._config.trace_every,
            setter=lambda v: setattr(self._config, "trace_every", v),
            name="trace_every",
        )
        self.coarsest_steps = LocalOption(
            getter=lambda: self._config.coarsest_steps,
            setter=lambda v: setattr(self._config, "coarsest_steps", v),
            name="coarsest_steps",
        )
        self.pre_steps = LocalOption(
            getter=lambda: self._config.pre_steps,
            setter=lambda v: setattr(self._config, "pre_steps", v),
            name="pre_steps",
        )
        self.post_steps = LocalOption(
            getter=lambda: self._config.post_steps,
            setter=lambda v: setattr(self._config, "post_steps", v),
            name="post_steps",
        )
        self.finest_steps = LocalOption(
            getter=lambda: self._config.finest_steps,
            setter=lambda v: setattr(self._config, "finest_steps", v),
            name="finest_steps",
        )

        self.maximum_vcycles = LocalOption(
            getter=lambda: self._config.maximum_vcycles,
            setter=lambda v: setattr(self._config, "maximum_vcycles", v),
            name="maximum_vcyles",
        )
        
        self.relative_tolerance = LocalOption(
            getter=lambda: self._config.relative_tolerance,
            setter=lambda v: setattr(self._config, "relative_tolerance", v),
            name="relative_tolerance",
        )
        
        self.absolute_tolerance = LocalOption(
            getter=lambda: self._config.absolute_tolerance,
            setter=lambda v: setattr(self._config, "absolute_tolerance", v),
            name="absolute_tolerance",
        )

        self.report_norms = LocalOption(
            getter=lambda: self._config.absolute_tolerance,
            setter=lambda v: setattr(self._config, "report_norms", v),
            name="report_norms",
        )


    def set(self, **kwargs):
        validate_kwargs(FASCDConfig, kwargs)
        for k, v in kwargs.items():
            setattr(self._config, k, v)

    def __repr__(self):
        return 'fas_options={' + ', '.join([f"{getattr(self,o)}" for o in self.options]) + '}'

    def __dir__(self):
        return sorted(set(super().__dir__()) | set(self.options))



class VankaOptions:
    """
    Broadcast wrapper around VankaConfig across all solver levels.
    """

    def __init__(self, levels, getter):
        self._levels = levels
        self._getter = getter  # level -> VankaConfig

        self.options = ['omega','relax_phi']

        self.omega = BroadcastOption(self._levels, self._getter, "omega")
        self.relax_phi = BroadcastOption(self._levels, self._getter, "relax_phi")

        self.newton_options = NewtonOptions(
            self._levels,
            getter=lambda lev: self._getter(lev).newton_config,
        )

    def set(self, **kwargs):
        validate_kwargs(VankaConfig, kwargs)
        for lev in self._levels:
            cfg = self._getter(lev)
            for k, v in kwargs.items():
                setattr(cfg, k, v)

    def set_level(self, level_index: int, **kwargs):
        validate_kwargs(VankaConfig, kwargs)
        cfg = self._getter(self._levels[level_index])
        for k, v in kwargs.items():
            setattr(cfg, k, v)

    def __dir__(self):
        return sorted(set(super().__dir__()) | set(self.options))

    def __repr__(self):
        return 'vanka_options={' + ', '.join([f"{getattr(self,o)}" for o in self.options]) + '}'



class NewtonOptions:
    """
    Broadcast wrapper around NewtonConfig across all solver levels.
    """

    def __init__(self, levels, getter):
        self._levels = levels
        self._getter = getter  # level -> NewtonConfig
        self.options = ['steps','relaxation','step_tolerance','momentum_damping','shear_damping','mc_damping']

        self.steps = BroadcastOption(self._levels, self._getter, "steps")
        self.relaxation = BroadcastOption(self._levels, self._getter, "relaxation")
        self.step_tolerance = BroadcastOption(self._levels, self._getter, "step_tolerance")
        self.momentum_damping = BroadcastOption(self._levels, self._getter, "momentum_damping")
        self.shear_damping = BroadcastOption(self._levels, self._getter, "shear_damping")
        self.mc_damping = BroadcastOption(self._levels, self._getter, "mc_damping")

    def set(self, **kwargs):
        validate_kwargs(NewtonConfig, kwargs)
        for lev in self._levels:
            cfg = self._getter(lev)
            for k, v in kwargs.items():
                setattr(cfg, k, v)

    def set_level(self, level_index: int, **kwargs):
        validate_kwargs(NewtonConfig, kwargs)
        cfg = self._getter(self._levels[level_index])
        for k, v in kwargs.items():
            setattr(cfg, k, v)

    def __dir__(self):
        return sorted(set(super().__dir__()) | set(self.options))

    def __repr__(self):
        return 'newton_options={' + ', '.join([f"{getattr(self,o)}" for o in self.options]) + '}'


class FASAdjointSolver:
    def __init__(self,multigrid):
        self.multigrid = multigrid
        self.levels = [FASAdjointLevel(grid, FASAdjointScratch(grid)) for grid in multigrid.levels]

        self._fas_config = FASAdjointConfig()
        self.fas_options = FASAdjointOptions(self._fas_config)
        
        self.vanka_options = VankaOptions(
            self.levels,
            getter=lambda lev: lev.grid.adjoint_operators.vanka_config,
        )

        self.n_levels = len(self.levels)
        self.dt = None

    def solve(self,dt,start_level=0,report_norms=True,zero_init=True):
        # Coerce once (see FASCDSolver.solve): a python-float dt reaches the
        # kernels as float64 and corrupts the argument list after it
        dt = cp.float32(dt)
        self.dt = dt

        start_level_ = self.multigrid.levels[start_level]

        # The adjoint smoother's stability is state-dependent: the transposed
        # transport coupling at steep margins on the active-set boundary can
        # push the V-cycle growth factor above 1 at the fast default damping
        # (observed on Alaska-scale terrain; the forward smoother at the same
        # state is stable). Because the solve is linear and zero-initialized,
        # divergence is detected cheaply (residual growth beyond
        # divergence_threshold) and cured by restarting with the momentum
        # damping escalated - stable solves keep the fast operating point.
        base_damping = [
            lev.grid.adjoint_operators.vanka_config.newton_config.momentum_damping
            for lev in self.levels]
        # An explicit shear_damping escalates alongside momentum_damping;
        # None already follows momentum_damping at launch time.
        base_shear = [
            lev.grid.adjoint_operators.vanka_config.newton_config.shear_damping
            for lev in self.levels]

        def _set_damping(scale):
            for lev, base, bshear in zip(self.levels, base_damping, base_shear):
                nc = lev.grid.adjoint_operators.vanka_config.newton_config
                nc.momentum_damping = cp.float32(float(base)*scale)
                if bshear is not None:
                    nc.shear_damping = cp.float32(float(bshear)*scale)

        # Both failure modes of an attempt escalate the damping: outright
        # divergence (relative residual beyond divergence_threshold, caught
        # mid-solve) and exhausting the V-cycle allotment without converging
        # (which can be slow divergence that never crossed the threshold, or
        # marginal-stability stagnation - either way the multiplier is not
        # trustworthy at this damping). Across attempts the best finite
        # non-diverged multiplier is kept, so a solve that stalls even at
        # maximum damping returns its best bounded approximation; only a
        # solve whose every attempt diverged returns zeros.
        converged = False
        reason = None
        best_rel = float("inf")
        best_lambda = None
        adjoint = start_level_.adjoint
        lam_fields = (adjoint.lambda_u, adjoint.lambda_v, adjoint.lambda_ud,
                      adjoint.lambda_vd, adjoint.lambda_H)
        try:
            for attempt in range(self._fas_config.max_damping_restarts + 1):
                if attempt > 0:
                    scale = self._fas_config.damping_escalation ** attempt
                    _set_damping(scale)
                    print(f"  Adjoint V-cycles {reason}: restarting with "
                          f"momentum_damping x{scale:g}")

                if zero_init or attempt > 0:
                    start_level_.adjoint.lambda_u.data.fill(0.0)
                    start_level_.adjoint.lambda_v.data.fill(0.0)
                    start_level_.adjoint.lambda_ud.data.fill(0.0)
                    start_level_.adjoint.lambda_vd.data.fill(0.0)
                    start_level_.adjoint.lambda_H.data.fill(0.0)

                ru_init,rv_init,rud_init,rvd_init,rH_init = start_level_.adjoint_operators.compute_residual(dt,return_norms=True)
                initial_residual_norm = cp.sqrt(ru_init**2 + rv_init**2 + rud_init**2 + rvd_init**2 + rH_init**2)
                relative_residual_norm = cp.float32(1.0)

                if self._fas_config.report_norms:
                    print(f"  Initial:   |r0|     = {initial_residual_norm:.2e}, "
                          f"|r_u| = {float(ru_init):.2e}, "
                          f"|r_v| = {float(rv_init):.2e}, "
                          f"|r_ud| = {float(rud_init):.2e}, "
                          f"|r_vd| = {float(rvd_init):.2e}, "
                          f"|r_H| = {float(rH_init):.2e}")

                absolute_residual_norm = initial_residual_norm
                iteration = 0
                diverged = False

                while (relative_residual_norm > self._fas_config.relative_tolerance
                        and absolute_residual_norm > self._fas_config.absolute_tolerance
                        and iteration < self._fas_config.maximum_vcycles):
                    self.vcycle(start_level,finest=True)
                    ru,rv,rud,rvd,rH = start_level_.adjoint_operators.compute_residual(dt,return_norms=True)

                    absolute_residual_norm = cp.sqrt(ru**2 + rv**2 + rud**2 + rvd**2 + rH**2)
                    relative_residual_norm = absolute_residual_norm / initial_residual_norm
                    if self._fas_config.report_norms:
                        print(f"  V-cycle {iteration}: |r|/|r0| = {relative_residual_norm:.2e}, "
                              f"|r_u| = {float(ru):.2e}, "
                              f"|r_v| = {float(rv):.2e}, "
                              f"|r_ud| = {float(rud):.2e}, "
                              f"|r_vd| = {float(rvd):.2e}, "
                              f"|r_H| = {float(rH):.2e}")
                    iteration += 1

                    rel = float(relative_residual_norm)
                    if rel > self._fas_config.divergence_threshold or rel != rel:
                        diverged = True
                        break

                if not diverged and iteration < self._fas_config.maximum_vcycles:
                    converged = True
                    break

                # Failed attempt: classify for the escalation notice and, for
                # a stall (finite, non-diverged residual), remember the best
                # multiplier seen across attempts.
                if diverged:
                    reason = "diverging"
                else:
                    reason = "stalled at the V-cycle limit"
                    rel = float(relative_residual_norm)
                    if rel == rel and rel < best_rel:
                        best_rel = rel
                        best_lambda = [f.data.copy() for f in lam_fields]
        finally:
            for lev, base, bshear in zip(self.levels, base_damping, base_shear):
                nc = lev.grid.adjoint_operators.vanka_config.newton_config
                nc.momentum_damping = base
                nc.shear_damping = bshear

        if not converged:
            if best_lambda is not None:
                # Keep the best stalled iterate: bounded and partially
                # converged beats both a fresher-but-worse attempt and zeros.
                for f, b in zip(lam_fields, best_lambda):
                    f.data[:,:] = b
                print(f"  WARNING: adjoint solve unconverged at maximum "
                      f"damping; keeping best attempt (|r|/|r0| = "
                      f"{best_rel:.2e})")
            else:
                # Every attempt diverged: a garbage multiplier poisons every
                # downstream gradient (NaN parameters within one optimizer
                # step), while a zero multiplier merely drops this step's
                # contribution. Fail safe.
                for f in lam_fields:
                    f.data.fill(0.0)
                print("  WARNING: adjoint solve diverged at maximum damping; "
                      "multipliers zeroed (this step contributes no gradient)")

        return converged

    def vcycle(self, l, finest=False):

        coarse = not finest
        mg = self.multigrid
        dt = self.dt
        level = self.levels[l]

        # Coarsest level - smooth to convergence
        if l == self.n_levels - 1:
            level.grid.adjoint_operators.vanka_sweep(dt,
                self._fas_config.coarsest_steps)
            return

        next_level = self.levels[l+1]

        # Pre-smooth
        level.grid.adjoint_operators.vanka_sweep(dt,
            self._fas_config.pre_steps)

        # Restrict forward solution to child - ensures adjoint sees the restriction of the correct forward state
        mg.restrict_vfacet(level.grid.state.u.data,next_level.grid.state.u.data)
        mg.restrict_hfacet(level.grid.state.v.data,next_level.grid.state.v.data)
        mg.restrict_vfacet(level.grid.state.ud.data,next_level.grid.state.ud.data)
        mg.restrict_hfacet(level.grid.state.vd.data,next_level.grid.state.vd.data)
        mg.restrict_cell(level.grid.state.H.data,next_level.grid.state.H.data)
        mg.restrict_cell(level.grid.state.H_prev.data,next_level.grid.state.H_prev.data)
        mg.restrict_cell(level.grid.state.phi.data,next_level.grid.state.phi.data)
        mg.restrict_cell(level.grid.state.psi.data,next_level.grid.state.psi.data)
        mg.restrict_cell(level.grid.state.dpsi_dH.data,next_level.grid.state.dpsi_dH.data)
        mg.restrict_cell(level.grid.state.dpsi_dbed.data,next_level.grid.state.dpsi_dbed.data)
        mg.restrict_cell(level.grid.state.xi.data,next_level.grid.state.xi.data)
        # d xi/dH is RESTRICTED with xi, not recomputed from the averaged xi:
        # (1 - xi)/H holds for a uniformly grounded cell only, and on a coarse
        # cell mixing floating and grounded children (xi ~ 0) it is ~1/H, which
        # with a large beta made this level's smoother unstable (2026-09-17)
        mg.restrict_cell(level.grid.state.dxi_dH.data,next_level.grid.state.dxi_dH.data)
        for name in ('met_J', 'met_xx', 'met_xy', 'met_yy'):
            mg.restrict_cell(getattr(level.grid.state,name).data,getattr(next_level.grid.state,name).data)
        mg.restrict_zeta(level.grid,next_level.grid)
        mg.restrict_cell(level.grid.state.mask.data,next_level.grid.state.mask.data,method='max')

        # Restrict adjoint solution to child
        mg.restrict_vfacet(level.grid.adjoint.lambda_u.data,next_level.grid.adjoint.lambda_u.data)
        mg.restrict_hfacet(level.grid.adjoint.lambda_v.data,next_level.grid.adjoint.lambda_v.data)
        mg.restrict_vfacet(level.grid.adjoint.lambda_ud.data,next_level.grid.adjoint.lambda_ud.data)
        mg.restrict_hfacet(level.grid.adjoint.lambda_vd.data,next_level.grid.adjoint.lambda_vd.data)
        mg.restrict_cell(level.grid.adjoint.lambda_H.data,next_level.grid.adjoint.lambda_H.data)

        next_level.scratch.w_lambda_u[:,:] = next_level.grid.adjoint.lambda_u.data[:,:]
        next_level.scratch.w_lambda_v[:,:] = next_level.grid.adjoint.lambda_v.data[:,:]
        next_level.scratch.w_lambda_ud[:,:] = next_level.grid.adjoint.lambda_ud.data[:,:]
        next_level.scratch.w_lambda_vd[:,:] = next_level.grid.adjoint.lambda_vd.data[:,:]
        next_level.scratch.w_lambda_H[:,:] = next_level.grid.adjoint.lambda_H.data[:,:]

        # Compute and restrict adjoint residual
        # The adjoint smoother applies the active-set convention
        # unconditionally, so the FAS tau correction must be built from the
        # SAME (masked) operator - a mismatch here makes the coarse
        # correction inconsistent with the smoothed equations and the
        # V-cycle settles into a limit cycle instead of converging.
        level.grid.adjoint_operators.compute_residual(dt,use_mask=True)
        mg.restrict_vfacet(level.grid.adjoint_operators.r_u,next_level.grid.adjoint_operators.r_u)
        mg.restrict_hfacet(level.grid.adjoint_operators.r_v,next_level.grid.adjoint_operators.r_v)
        mg.restrict_vfacet(level.grid.adjoint_operators.r_ud,next_level.grid.adjoint_operators.r_ud)
        mg.restrict_hfacet(level.grid.adjoint_operators.r_vd,next_level.grid.adjoint_operators.r_vd)
        mg.restrict_cell(level.grid.adjoint_operators.r_H,next_level.grid.adjoint_operators.r_H)

        next_level.grid.adjoint_operators.compute_vjp(dt,use_mask=True)
        next_level.grid.adjoint_operators.f_u[:,:] = next_level.grid.adjoint_operators.vjp_u[:,:] - next_level.grid.adjoint_operators.r_u[:,:]
        next_level.grid.adjoint_operators.f_v[:,:] = next_level.grid.adjoint_operators.vjp_v[:,:] - next_level.grid.adjoint_operators.r_v[:,:]
        next_level.grid.adjoint_operators.f_ud[:,:] = next_level.grid.adjoint_operators.vjp_ud[:,:] - next_level.grid.adjoint_operators.r_ud[:,:]
        next_level.grid.adjoint_operators.f_vd[:,:] = next_level.grid.adjoint_operators.vjp_vd[:,:] - next_level.grid.adjoint_operators.r_vd[:,:]
        next_level.grid.adjoint_operators.f_H[:,:] = next_level.grid.adjoint_operators.vjp_H[:,:] - next_level.grid.adjoint_operators.r_H[:,:]

        # recursive call
        self.vcycle(l+1)

        # compute coarse_correction
        next_level.scratch.z_lambda_u[:,:] = next_level.grid.adjoint.lambda_u.data[:,:] - next_level.scratch.w_lambda_u[:,:]
        next_level.scratch.z_lambda_v[:,:] = next_level.grid.adjoint.lambda_v.data[:,:] - next_level.scratch.w_lambda_v[:,:]
        next_level.scratch.z_lambda_ud[:,:] = next_level.grid.adjoint.lambda_ud.data[:,:] - next_level.scratch.w_lambda_ud[:,:]
        next_level.scratch.z_lambda_vd[:,:] = next_level.grid.adjoint.lambda_vd.data[:,:] - next_level.scratch.w_lambda_vd[:,:]
        next_level.scratch.z_lambda_H[:,:] = next_level.grid.adjoint.lambda_H.data[:,:] - next_level.scratch.w_lambda_H[:,:]

        mg.prolongate_vfacet(next_level.scratch.z_lambda_u,level.scratch.z_lambda_u,method='bilinear')
        mg.prolongate_hfacet(next_level.scratch.z_lambda_v,level.scratch.z_lambda_v,method='bilinear')
        mg.prolongate_vfacet(next_level.scratch.z_lambda_ud,level.scratch.z_lambda_ud,method='bilinear')
        mg.prolongate_hfacet(next_level.scratch.z_lambda_vd,level.scratch.z_lambda_vd,method='bilinear')
        mg.prolongate_cell(next_level.scratch.z_lambda_H,level.scratch.z_lambda_H,method='bilinear')

        # Apply fine correction
        level.grid.adjoint.lambda_u.data[:,:] += level.scratch.z_lambda_u[:,:]
        level.grid.adjoint.lambda_v.data[:,:] += level.scratch.z_lambda_v[:,:]
        level.grid.adjoint.lambda_ud.data[:,:] += level.scratch.z_lambda_ud[:,:]
        level.grid.adjoint.lambda_vd.data[:,:] += level.scratch.z_lambda_vd[:,:]
        level.grid.adjoint.lambda_H.data[:,:] += level.scratch.z_lambda_H[:,:]

        # Post-smooth
        level.grid.adjoint_operators.vanka_sweep(dt, self._fas_config.post_steps)

        if not coarse:
            level.grid.adjoint_operators.vanka_sweep(dt, self._fas_config.finest_steps)

class FASAdjointScratch:
    def __init__(self,grid):
        ny,nx = grid.ny,grid.nx
        
        self.w_lambda_u = cp.zeros((grid.ny,grid.nx+1),dtype=cp.float32)
        self.w_lambda_v = cp.zeros((grid.ny+1,grid.nx),dtype=cp.float32)
        self.w_lambda_ud = cp.zeros((grid.ny,grid.nx+1),dtype=cp.float32)
        self.w_lambda_vd = cp.zeros((grid.ny+1,grid.nx),dtype=cp.float32)
        self.w_lambda_H = cp.zeros((grid.ny,grid.nx),dtype=cp.float32)

        self.z_lambda_u = cp.zeros((grid.ny,grid.nx+1),dtype=cp.float32)
        self.z_lambda_v = cp.zeros((grid.ny+1,grid.nx),dtype=cp.float32)
        self.z_lambda_ud = cp.zeros((grid.ny,grid.nx+1),dtype=cp.float32)
        self.z_lambda_vd = cp.zeros((grid.ny+1,grid.nx),dtype=cp.float32)
        self.z_lambda_H = cp.zeros((grid.ny,grid.nx),dtype=cp.float32)

@dataclass
class FASAdjointLevel:
    grid: Grid
    scratch: FASAdjointScratch

@dataclass
class FASAdjointConfig:
    coarsest_steps: int = 200
    pre_steps: int = 10
    post_steps: int = 20
    finest_steps: int = 50
    maximum_vcycles: int = 10
    relative_tolerance: cp.float32 = cp.float32(1e-3)
    absolute_tolerance: cp.float32 = cp.float32(5.0)
    report_norms: bool = True
    # Failure recovery (see FASAdjointSolver.solve): a solve whose relative
    # residual exceeds divergence_threshold OR that exhausts maximum_vcycles
    # without converging is restarted with the momentum damping multiplied
    # by damping_escalation, up to max_damping_restarts times. If nothing
    # converges, the best stalled multiplier across attempts is kept;
    # zeroed multipliers are returned only when every attempt diverged.
    divergence_threshold: float = 1.0
    damping_escalation: float = 10.0
    max_damping_restarts: int = 2


class FASAdjointOptions:
    """
    User-facing wrapper around a single FASCDConfig.
    """

    def __init__(self, config: FASCDConfig):
        self._config = config

        self.options = ['coarsest_steps',
            'pre_steps',
            'post_steps',
            'finest_steps']

        self.coarsest_steps = LocalOption(
            getter=lambda: self._config.coarsest_steps,
            setter=lambda v: setattr(self._config, "coarsest_steps", v),
            name="coarsest_steps",
        )
        self.pre_steps = LocalOption(
            getter=lambda: self._config.pre_steps,
            setter=lambda v: setattr(self._config, "pre_steps", v),
            name="pre_steps",
        )
        self.post_steps = LocalOption(
            getter=lambda: self._config.post_steps,
            setter=lambda v: setattr(self._config, "post_steps", v),
            name="post_steps",
        )
        self.finest_steps = LocalOption(
            getter=lambda: self._config.finest_steps,
            setter=lambda v: setattr(self._config, "finest_steps", v),
            name="finest_steps",
        )

        self.maximum_vcycles = LocalOption(
            getter=lambda: self._config.maximum_vcycles,
            setter=lambda v: setattr(self._config, "maximum_vcycles", v),
            name="maximum_vcyles",
        )
        
        self.relative_tolerance = LocalOption(
            getter=lambda: self._config.relative_tolerance,
            setter=lambda v: setattr(self._config, "relative_tolerance", v),
            name="relative_tolerance",
        )
        
        self.absolute_tolerance = LocalOption(
            getter=lambda: self._config.absolute_tolerance,
            setter=lambda v: setattr(self._config, "absolute_tolerance", v),
            name="absolute_tolerance",
        )

        self.report_norms = LocalOption(
            getter=lambda: self._config.absolute_tolerance,
            setter=lambda v: setattr(self._config, "report_norms", v),
            name="report_norms",
        )

    def set(self, **kwargs):
        validate_kwargs(FASAdjointConfig, kwargs)
        for k, v in kwargs.items():
            setattr(self._config, k, v)

    def __repr__(self):
        return 'fas_options={' + ', '.join([f"{getattr(self,o)}" for o in self.options]) + '}'

    def __dir__(self):
        return sorted(set(super().__dir__()) | set(self.options))
