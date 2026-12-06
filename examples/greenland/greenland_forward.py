"""
Greenland forward simulation example.

Run interactively or execute as a script. Modify the paths and parameters
below to match your setup.
"""
import cupy as cp
import numpy as np
import pyproj

from scipy.ndimage import gaussian_filter

from glide.model import IceDynamics
from glide.data import load_greenland_preprocessed
from glide.field import Field, GridEntity
from glide.io import ZarrWriter, VTIWriter

### Load a dataset (here a preprocessed greenland dataset)
dataset = load_greenland_preprocessed()

### Initialize grid
# ny and nx must both divide by 2^(n_levels - 1) cleanly!
ny,nx,dx = dataset.ny,dataset.nx,dataset.dx
model = IceDynamics(n_levels=6,ny=ny,nx=nx,dx=dx,
        x0=dataset.x[0].item(),y0=dataset.y[0].item(),
        crs=pyproj.CRS("EPSG:3413"),stress_scheme='molho')
mg = model.mg

### Initialize state
thk = gaussian_filter(dataset.thickness.values,1)
mg.state.H.set(thk)
mg.state.H_prev.set(thk)

### Initialize geometry
bed = dataset.bed.values#gaussian_filter(dataset.bed.values,1)
mg.geometry.thklim.set(0.1)
mg.geometry.bed.set(bed)
mg.geometry.depth.set(-bed)
mg.geometry.sigmoid_c.set(1.0)

### Initialize rheology
# Compute B (rate factor - we measure driving stress in units of head, so the rho g factor gets subsumed into definitions of beta and B!)
B = cp.zeros((ny,nx), dtype=cp.float32)
B.fill(2e-17 ** (-1.0 / 3.0) / (917 * 9.81)) 
mg.rheology.B.set(B)
mg.rheology.eps_reg.set(1e-6)
mg.rheology.n.set(3.0)
mg.rheology.H_reg.set(25.0)

### Initialize sliding
#BETA_PATH = None
BETA_PATH = "./inverse/level_0/beta_opt.nc"
if BETA_PATH:
    import xarray as xr
    beta = cp.array(xr.load_dataarray(BETA_PATH))
else:
    beta = cp.zeros((ny,nx), dtype=cp.float32)
    beta.fill(2.5)

beta[beta>20] = 20

mg.sliding.beta.set(beta)
mg.sliding.m.set(1./3.)
# Regularized-Coulomb transition speed (m/yr); 0 (default) = Weertman beta xi^p |u|^m.
# Must match the value beta_opt.nc was inverted with (greenland_inverse.py).
mg.sliding.u0.set(300.0)
mg.sliding.b.set(1./3.)   # exponent of (1 + |u|/u0)^(-b); b = m caps the drag, 0 = Weertman
mg.sliding.water_drag.set(1.0e-4)

### Initialize calving
# Decay timescale (years) of the non-conservative calving sink on
# cells below the height-above-buoyancy threshold; cp.inf disables it
mg.calving.timescale.set(1.0)
mg.calving.h0.set(50.0)
mg.calving.H_c.set(100.0)   # floating ice thinner than this calves

### Initialize forcing
smb = dataset.smb.values
smb -= 1.0
#smb[:] = 0.0
mg.forcing.smb.set(smb)

### Set multigrid solver parameters ###
model.forward_solver.fas_options.set(
        coarsest_steps=200, pre_steps=50, 
        post_steps=150, finest_steps=0,
        relative_tolerance=1e-2, absolute_tolerance=10.0,
        report_norms=True, freeze_coarse_calving=True,
        coarse_thinning_fraction=0.9)

model.forward_solver.vanka_options.omega.set(cp.float32(0.5))
model.forward_solver.vanka_options.relax_phi.set(cp.float32(0.0))
model.forward_solver.vanka_options.newton_options.momentum_damping.set(cp.float32(1.0))
model.forward_solver.vanka_options.newton_options.step_tolerance.set(cp.float32(1e-6))

# Derived surface velocity fields: with the MOLHO ansatz the surface
# velocity is u_bar + u_d/(n+1). These are refreshed from the state in the
# time loop before each write.
n_glen = float(mg[0].rheology.n.value)
u_s = Field(
        data=cp.zeros((ny,nx+1),dtype=cp.float32),
        grid_entity=GridEntity.VERTICAL_FACET,
        dx=mg[0].dx, grid=mg[0], name='u_s', units='m a^{-1}',
        attrs={'long_name':'Surface velocity (x)'})
v_s = Field(
        data=cp.zeros((ny+1,nx),dtype=cp.float32),
        grid_entity=GridEntity.HORIZONTAL_FACET,
        dx=mg[0].dx, grid=mg[0], name='v_s', units='m a^{-1}',
        attrs={'long_name':'Surface velocity (y)'})

u_b = Field(
        data=cp.zeros((ny,nx+1),dtype=cp.float32),
        grid_entity=GridEntity.VERTICAL_FACET,
        dx=mg[0].dx, grid=mg[0], name='u_b', units='m a^{-1}',
        attrs={'long_name':'Basal velocity (x)'})
v_b = Field(
        data=cp.zeros((ny+1,nx),dtype=cp.float32),
        grid_entity=GridEntity.HORIZONTAL_FACET,
        dx=mg[0].dx, grid=mg[0], name='v_b', units='m a^{-1}',
        attrs={'long_name':'Basal velocity (y)'})
srf  = Field(
        data=cp.zeros((ny,nx),dtype=cp.float32),
        grid_entity=GridEntity.CELL,
        dx=mg[0].dx, grid=mg[0], name='srf', units='m',
        attrs={'long_name':'Surface Elevation'})
            

def update_surface_velocity():
    u_s.data[:,:] = mg[0].state.u.data + mg[0].state.ud.data/(n_glen + 1.0)
    v_s.data[:,:] = mg[0].state.v.data + mg[0].state.vd.data/(n_glen + 1.0)

def update_basal_velocity():
    u_b.data[:,:] = mg[0].state.u.data - mg[0].state.ud.data
    v_b.data[:,:] = mg[0].state.v.data - mg[0].state.vd.data

def update_surface_elevation():
    srf.data[:,:] = cp.maximum(mg[0].state.H.data + mg[0].geometry.bed.data, (1 - 0.917)*mg[0].state.H.data)

# Examples of different writing utilities - First writes to vti/pvd
vti_writer = VTIWriter('forward/vti/', base='greenland', dx=mg[0].dx,
        static_fields={'bed':mg[0].geometry.bed,
                       'beta':mg[0].sliding.beta,},
        dynamic_fields={'H':mg[0].state.H,
                        'srf':srf,
                        'U':[mg[0].state.u, mg[0].state.v],
                        'U_s':[u_s, v_s],
                        'U_b':[u_b, v_b],
                        'mask':mg[0].state.mask,
                        'xi':mg[0].state.xi,
                        'phi':mg[0].state.phi}
        )
vti_writer.initialize(mg[0])

# Second writes to zarr archive, which can be converted to netcdf via xarray
zarr_writer = ZarrWriter('forward/example_run.zarr',
        static_fields={'bed':mg[0].geometry.bed,
                       'beta':mg[0].sliding.beta,},
        dynamic_fields={'H':mg[0].state.H,
                        'u':mg[0].state.u,
                        'v':mg[0].state.v,
                        'u_s':u_s,
                        'v_s':v_s,
                        'mask':mg[0].state.mask,}
        )

zarr_writer.initialize(mg[0],overwrite=True)

# Run simulation
t = cp.float32(0.0)
t_end = cp.float32(1000.0)
dt = cp.float32(20.0)

while t < t_end:
    print(f"Solving forward problem at t={t} with dt={dt:.2f}")
    model.forward(t,dt)
    print(model.mg[0].state.H.data.mean())
    t += dt

    # Write
    update_surface_velocity()
    update_basal_velocity()
    update_surface_elevation()
    vti_writer.append(mg[0],time=t)
    vti_writer.write_pvd()
    zarr_writer.append(mg[0],time=t)

# Finalize zarr for fast xarray reading
zarr_writer.consolidate_metadata()

# If you want a netcdf of the simulation, uncomment:
#import xarray as xr
#sim_ds = xr.load_dataset('forward/example_run.zarr')
#sim_ds.to_netcdf('forward/example_run.nc')
