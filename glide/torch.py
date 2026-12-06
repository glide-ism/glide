import torch
import cupy as cp

# The flotation / calving flag fields of State. Pointwise functions of
# (H, depth, q, h0) and scalar options, so backward regenerates them rather
# than have every step on the graph carry six level-sized copies.
_FLAGS = ('phi', 'psi', 'dpsi_dH', 'dpsi_dbed', 'xi', 'dxi_dH')

# The bed metric of the sliding law. A function of the bed alone (no solver
# history, unlike relaxed flags), so backward always regenerates it from the
# bed it has just restored.
_METRIC = ('met_J', 'met_xx', 'met_xy', 'met_yy')


def _shared_copy(model, key, array):
    """A torch copy of a model field that changes rarely between steps (the
    calving margins q/h0, the rate factor B). Consecutive steps that see the
    same values share one tensor instead of each saving their own; a step
    that sees new values gets a fresh copy, and earlier steps keep theirs."""
    cache = model.__dict__.setdefault('_glide_step_shared', {})
    held = cache.get(key)
    if (held is not None and held.shape == array.shape
            and bool((cp.asarray(held) == array).all())):
        return held
    cache[key] = torch.tensor(array)
    return cache[key]


class GlideStep(torch.autograd.Function):
    """One implicit time step of IceDynamics as a torch autograd node.

    What a step keeps for its backward pass, per level-sized field:

    * the converged state u, v, (ud, vd,) H -- the linearization point;
    * the active-set mask, as uint8 (it is exactly 0/1; it is set inside the
      smoother's local Newton solve and cannot be regenerated from the final
      state alone);
    * q, h0 and B through _shared_copy (they may change between steps --
      ocean forcing, a thermal model -- so backward must see the ones this
      step was integrated with, but most steps share them);
    * references to the inputs H_prev, bed, beta (no extra memory).

    NOT kept:

    * phi, xi, psi and their derivative fields: backward recomputes them
      from the saved H with the forward kernels. They are evaluated at the
      FINAL H, whereas the solver leaves them one smoother sweep behind it
      (its convergence check freezes them), so the two differ on the few
      cells still crossing a switch when the solve stopped -- not
      bit-identical to saving them. Recomputation requires
      vanka_config.relax_phi == 0: with relaxation the flags are blends of
      the solver's history, and the step falls back to saving them. It also
      requires geometry.depth and the scalar flotation/calving options to be
      unchanged between forward and backward (the step does not own them).
    * smb: the adjoint never reads its value (it enters the residual as a
      source term only), so backward leaves model.forcing.smb.data alone.
    """

    @staticmethod
    def forward(ctx,t,dt,model,level,H_prev,bed,beta,smb):
        ctx.t = t
        ctx.dt = dt
        ctx.model = model
        ctx.level = level
        ctx.ssa = model.mg.levels[level].ssa

        model.set_top_level(level)

        model.mg.state.H_prev.set(cp.asarray(H_prev.data),start_level=level)
        model.mg.state.H.set(cp.asarray(H_prev.data),start_level=level)
        model.mg.geometry.bed.set(cp.asarray(bed.data),start_level=level)
        model.mg.sliding.beta.set(cp.asarray(beta.data),start_level=level)
        model.mg.forcing.smb.set(cp.asarray(smb.data),start_level=level)

        grid = model.mg[level]

        # The calving margins q/h0 are model state that may change between
        # steps (ocean forcing): checkpoint them so backward re-solves this
        # step with the margins it was integrated with, not the run's last.
        q_torch = _shared_copy(model, ('q', level), grid.calving.q.data)
        h0_torch = _shared_copy(model, ('h0', level), grid.calving.h0.data)
        # Likewise the rate factor B, which a thermal model (ThermalModel)
        # updates between steps: backward must see the B this step used.
        B_torch = _shared_copy(model, ('B', level), grid.rheology.B.data)

        model.forward(t,dt,update_geometry=False)

        u_torch = torch.tensor(grid.state.u.data)
        v_torch = torch.tensor(grid.state.v.data)
        H_torch = torch.tensor(grid.state.H.data)
        mask_torch = torch.tensor(grid.state.mask.data)

        if ctx.ssa:
            # SSA mode: ud/vd are identically zero - return fresh zero
            # tensors so downstream code stays scheme-agnostic, but don't
            # copy or checkpoint the all-zero model state
            ud_torch = torch.zeros_like(u_torch)
            vd_torch = torch.zeros_like(v_torch)
            saved = (u_torch,v_torch,H_torch)
        else:
            ud_torch = torch.tensor(grid.state.ud.data)
            vd_torch = torch.tensor(grid.state.vd.data)
            saved = (u_torch,v_torch,ud_torch,vd_torch,H_torch)

        saved += (mask_torch.to(torch.uint8),H_prev,bed,beta,q_torch,h0_torch,B_torch)

        # Flags: recomputed in backward unless the smoother relaxes them
        # (then they carry solver history and must be saved as they are).
        relax_phi = float(model.mg.levels[level].forward_operators.vanka_config.relax_phi)
        ctx.recompute_flags = (relax_phi == 0.0)
        if not ctx.recompute_flags:
            saved += tuple(torch.tensor(getattr(grid.state, name).data) for name in _FLAGS)

        ctx.save_for_backward(*saved)
        ctx.mark_non_differentiable(mask_torch)

        return u_torch, v_torch, ud_torch, vd_torch, H_torch, mask_torch

    @staticmethod
    def backward(ctx, gu, gv, gud, gvd, gH, gM):
        t = ctx.t
        dt = ctx.dt
        model = ctx.model
        level = ctx.level

        saved = list(ctx.saved_tensors)
        if ctx.ssa:
            u_torch,v_torch,H_torch = saved[:3]
            del saved[:3]
        else:
            u_torch,v_torch,ud_torch,vd_torch,H_torch = saved[:5]
            del saved[:5]
        mask_u8,H_prev,bed,beta,q_torch,h0_torch,B_torch = saved[:7]
        flags = saved[7:]

        model.mg.calving.q.set(cp.asarray(q_torch.data),start_level=level)
        model.mg.calving.h0.set(cp.asarray(h0_torch.data),start_level=level)
        model.mg.rheology.B.set(cp.asarray(B_torch.data),start_level=level)
        model.mg.state.H_prev.set(cp.asarray(H_prev.data),start_level=level)
        model.mg.geometry.bed.set(cp.asarray(bed.data),start_level=level)
        model.mg.sliding.beta.set(cp.asarray(beta.data),start_level=level)

        model.mg.state.u.set(cp.asarray(u_torch.data),start_level=level)
        model.mg.state.v.set(cp.asarray(v_torch.data),start_level=level)
        if not ctx.ssa:
            # in SSA mode the model's ud/vd state is already (exactly) zero
            model.mg.state.ud.set(cp.asarray(ud_torch.data),start_level=level)
            model.mg.state.vd.set(cp.asarray(vd_torch.data),start_level=level)
        model.mg.state.H.set(cp.asarray(H_torch.data),start_level=level)
        model.mg.state.mask.set(cp.asarray(mask_u8.data).astype(cp.float32),start_level=level)

        if ctx.recompute_flags:
            # after H, q and h0 are in place: unrelaxed flags at this level,
            # then restricted to the coarser ones exactly as a set() would
            ops = model.mg.levels[level].forward_operators
            ops.compute_phi()
            ops.compute_xi()
            ops.compute_psi()
            for name in _FLAGS:
                getattr(model.mg.state, name).restrict_down(level)
        else:
            for name, value in zip(_FLAGS, flags):
                getattr(model.mg.state, name).set(cp.asarray(value.data),start_level=level)

        model.mg.levels[level].forward_operators.compute_metric()
        for name in _METRIC:
            getattr(model.mg.state, name).restrict_down(level)
        # zeta-metric coefficients: functions of the restored H, bed and phi
        # (no solver history), regenerated like the bed metric
        model.mg.levels[level].forward_operators.compute_zeta_metric()
        model.mg.restrict_zeta_down(level)

        # autograd passes None for outputs the objective never touched;
        # model.backward treats None as a zero adjoint forcing
        converged = model.backward(t,dt,
                dJdu=cp.asarray(gu) if gu is not None else None,
                dJdv=cp.asarray(gv) if gv is not None else None,
                dJdud=cp.asarray(gud) if gud is not None else None,
                dJdvd=cp.asarray(gvd) if gvd is not None else None,
                dJdH=cp.asarray(gH) if gH is not None else None)


        g_H_prev = torch.tensor(model.mg[level].state.H_prev.grad)
        g_bed = torch.tensor(model.mg[level].geometry.bed.grad)
        g_beta = torch.tensor(model.mg[level].sliding.beta.grad)
        g_smb = torch.tensor(model.mg[level].forcing.smb.grad)

        #if not converged:
        #    g_H_prev[:,:] = 0.0
        #    g_bed[:,:] = 0.0
        #    g_beta[:,:] = 0.0
        #    g_smb[:,:] = 0.0

        return None, None, None, None, g_H_prev, g_bed, g_beta, g_smb
