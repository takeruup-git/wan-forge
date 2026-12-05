class TeaCache:
    """TeaCache-inspired lightweight modulation-drift residual cache.

    Uses relative L1 drift of block-0 modulated hidden states with early-structure
    and late-detail step protection (always computing initial warmup steps and final
    detail steps, and capping consecutive skips to 1) so visual fidelity is preserved
    while skipping redundant mid-trajectory DiT passes.
    """

    cache_mode = "l1_mod_drift_residual_guarded"

    def __init__(self, num_steps, threshold=0.04, warmup_steps=None, max_consecutive_skips=1):
        self.num_steps = num_steps
        self.threshold = threshold
        self.warmup_steps = max(1, min(4, num_steps // 4)) if warmup_steps is None else warmup_steps
        self.tail_steps = max(1, min(2, num_steps // 8))
        self.max_consecutive_skips = max_consecutive_skips
        self.prev_mod_in = self.prev_residual = None
        self.accum = 0.0
        self.consecutive_skips = 0
        self.steps_computed = []
        self.steps_skipped = []

    @property
    def skip_ratio(self):
        return len(self.steps_skipped) / max(1, len(self.steps_computed) + len(self.steps_skipped))

    def forward(self, model, latent, t, kv, rope, step, compute=None):
        x, grid, emb, mod = model.prepare(latent, t)
        first = model.blocks[0]
        shift, scale = (first.scale_shift_table + mod.float()).chunk(6, 1)[:2]
        probe = first.adaln(first.norm1, x, scale, shift)
        if self.prev_mod_in is not None:
            prev = self.prev_mod_in.float()
            self.accum += ((probe.float() - prev).abs().mean() / (prev.abs().mean() + 1e-6)).item()
        self.prev_mod_in = probe.detach()
        in_mid = self.warmup_steps <= step < (self.num_steps - self.tail_steps)
        if (
            in_mid
            and self.prev_residual is not None
            and self.accum < self.threshold
            and self.consecutive_skips < self.max_consecutive_skips
        ):
            self.steps_skipped.append(step)
            self.consecutive_skips += 1
            return model.finish(x + self.prev_residual, grid, emb)
        self.steps_computed.append(step)
        self.accum = 0.0
        self.consecutive_skips = 0
        if compute is not None:
            output, self.prev_residual = compute(latent, t)
            return output
        y = model.run_blocks(x, mod, kv, rope)
        self.prev_residual = (y - x).detach()
        return model.finish(y, grid, emb)
