# Null-hypothesis test: does the inversion manufacture a downwind tail out of
# a spectrum that has none?
#
# Truth, per column: nwav waves drawn iid from an isotropic Gaussian in
# (cx, cy), centred on 0, std csig, equal flux each, resampled every column.
# Columns come from the convective subset, stratified by the quadrant of the
# source-level wind, so there are 4 runs per case: (+x,+y) (-x,+y) (-x,-y) (+x,-y).
#
# Cases:
#   null_clean  isotropic Gaussian, no noise   -> the algorithm by itself
#   null_noisy  isotropic Gaussian, GP noise   -> algorithm + noise-driven waves
#   tail_down   Gaussian core + tail ALONG the source wind    (positive control)
#   tail_up     Gaussian core + tail AGAINST the source wind  (positive control)
#
# Everything is analysed twice: in earth coordinates per quadrant (what was
# first asked for) and rotated into each column's source-wind frame, where
# the 4 quadrants can be pooled and the recovered spectrum is compared with
# the TRUE (projected) spectrum of the same column.
#
# Written by Claude per my instructions
#
# Run wrf_setup.jl first (defines wrf_ds).

include("../omp.jl")
include("../spectrum_recovery.jl")
include("../ensemble_accuracy.jl")
using Random, Statistics, Distributions, Plots, NetCDF

ds = wrf_ds
z  = mean_existing_dims(ds, :z, :z)
nz = length(z)

# =====================================================================
# 0. Settings -- MATCH THESE TO THE REAL-DATA RECONSTRUCTION
# =====================================================================
src         = 13            # fixed launch level index (16 km in wrf_conv_dist.jl)
kw          = 2pi/1e4
reg         = 1e-8
max_nw      = 20
bic_opts    = BICOptions()
project     = true
zis         = src:nz
olr_cutoff  = 200           # lower OLR means more cloud, which means deeper convection
umin        = 2.0           # m/s; drop near-calm columns (wind direction undefined)
dt_avg      = 4             # time averaging used by retrieve_fluxvec_avg! on real data

nwav        = 30
csig        = 7.0           # m/s; ideally the width of the base seen in real data
nsamp_q     = 500           # columns per quadrant per case
outdir      = "Testing/wind_tail"
real_file   = nothing       # path to a reconstruct_dataset output to overlay, or nothing
mkpath(outdir)

# Same red-noise model as null_hypothesis.jl -- use whatever your other
# synthetic tests use, so "noisy" means the same thing everywhere.
z0 = -7 / (5/4)
zdep = exp.(z/z0)
gp_noise = GPNoiseModel(z, 20e-2 .* zdep, 5e-2 .* zdep; l=1.5, lam=5.0, rxy=0.0, jitter=1e-8)
no_noise = WhiteNoiseModel(0.0, 0.0)

# =====================================================================
# 1. Column selection by source-wind quadrant
# =====================================================================
quadrant(u, v) = u > 0 ? (v > 0 ? 1 : 4) : (v > 0 ? 2 : 3)
const QUAD_NAMES = ("(+x,+y)", "(-x,+y)", "(-x,-y)", "(+x,-y)")

function quadrant_columns(ds, src; olr_cutoff, umin)
    out = [(Int[], Int[], Int[]) for _ in 1:4]
    for I in findall(abs.(ds[:olr]) .< olr_cutoff)
        x, y, t = Tuple(I)
        u = ds[:U][x, y, src, t]
        v = ds[:V][x, y, src, t]
        hypot(u, v) < umin && continue
        q = quadrant(u, v)
        push!(out[q][1], x); push!(out[q][2], y); push!(out[q][3], t)
    end
    return out
end

# =====================================================================
# 2. Positive control: Gaussian core + a tail along/against the source wind
# =====================================================================
"""
    WindTailFamily(src, csig, ptail, sgn, μpar, αU, σpar, σperp)

Fraction (1-ptail) of waves from the isotropic core N(0, csig²) in (cx,cy);
fraction ptail from a Gaussian in the source-wind frame centred at
c_par = sgn*(μpar + αU*|U_src|), with widths σpar (along wind) and σperp.
sgn = +1 puts the tail downwind, -1 upwind.
"""
struct WindTailFamily <: AbstractLocProposalFamily
    src::Int
    csig::Float64
    ptail::Float64
    sgn::Float64
    μpar::Float64
    αU::Float64
    σpar::Float64
    σperp::Float64
end

struct WindTailProposal <: AbstractLocProposal
    θw::Float64
    μ::Float64
    fam::WindTailFamily
end

function condition(fam::WindTailFamily, U::AbstractVector, V::AbstractVector)
    u, v = U[fam.src], V[fam.src]
    return WindTailProposal(atan(v, u), fam.μpar + fam.αU*hypot(u, v), fam)
end

function rand_loc(p::WindTailProposal, U::AbstractVector, V::AbstractVector)
    f = p.fam
    if rand() < f.ptail
        cpar  = f.sgn*(p.μ + f.σpar*randn())
        cperp = f.σperp*randn()
        s, c = sincos(p.θw)
        cx = cpar*c - cperp*s
        cy = cpar*s + cperp*c
    else
        cx, cy = f.csig*randn(), f.csig*randn()
    end
    return (atan(cy, cx), hypot(cx, cy))
end

# =====================================================================
# 3. Flux-amplitude calibration
# =====================================================================
# Saturation, and so how the solver bundles waves, depends on amplitude.
# Scale total_flux so the median norm of the synthetic flux profile (over zis)
# matches the median norm of the real time-averaged profiles on the same
# columns. fwd! is sublinear in amplitude once waves saturate, so iterate.

function make_os(nz, src, kw, max_nw)
    wav = c_to_wave(0.0, [1.0; 0.0], kw, 0.0, src)
    col = ColumnProfile(zeros(nz), zeros(nz), zeros(nz), zeros(nz), nz, zeros(nz))
    return OMPStruct(col, L81_AD_wrapper!, wav; max_nw=max_nw)
end

function load_column!(os, ds, x, y, t)
    sample_existing_dims!(os.col.N,   ds, :N,   x, y, t)
    sample_existing_dims!(os.col.rho, ds, :rho, x, y, t)
    os.col.U .= ds[:U][x, y, :, t]
    os.col.V .= ds[:V][x, y, :, t]
    return os
end

profile_norm(fv, zis, nz) = sqrt(sum(abs2, view(fv, zis)) + sum(abs2, view(fv, zis .+ nz)))

function calibrate_total_flux(model_of, ds, xs, ys, ts; src, kw, max_nw, zis, dt,
        npilot=200, iters=5, F0=1e-3)
    nz = size(ds[:U], 3)
    os = make_os(nz, src, kw, max_nw)
    fv = zeros(2nz)
    pick = rand(1:length(xs), npilot)

    target = median(begin
        load_column!(os, ds, xs[i], ys[i], ts[i])
        retrieve_fluxvec_avg!(fv, ds, xs[i], ys[i], ts[i], os, dt)
        profile_norm(fv, zis, nz)
    end for i in pick)

    F = F0
    for it in 1:iters
        m = model_of(F)
        cur = median(begin
            load_column!(os, ds, xs[i], ys[i], ts[i])
            n, w = sample_spectrum(m, os.col.U, os.col.V)
            fwd!(fv, w, 3n, os)
            profile_norm(fv, zis, nz)
        end for i in pick)
        F *= target/cur
        println("  calib iter $it: synthetic/real = $(round(cur/target, sigdigits=3)), total_flux -> $(round(F, sigdigits=3))")
    end
    return F
end

# =====================================================================
# 4. Run all cases
# =====================================================================
iso = IndependentCartesianLocProposal(Normal(0, csig), Normal(0, csig))
f_unused = (th, c) -> 1.0

# Tail controls: set ptail / μpar / αU to roughly match the tail you see in the
# real reconstructions, so these tell you whether a tail of THAT size is visible.
tail_dn = WindTailFamily(src, csig, 0.3, +1.0, 10.0, 0.5, 6.0, 5.0)
tail_up = WindTailFamily(src, csig, 0.3, -1.0, 10.0, 0.5, 6.0, 5.0)

cases = [
    ("null_clean", F -> ProportionalFluxModel(iso,     f_unused, F, Dirac(nwav)), no_noise),
    ("null_noisy", F -> ProportionalFluxModel(iso,     f_unused, F, Dirac(nwav)), gp_noise),
    ("tail_down",  F -> ProportionalFluxModel(tail_dn, f_unused, F, Dirac(nwav)), gp_noise),
    ("tail_up",    F -> ProportionalFluxModel(tail_up, f_unused, F, Dirac(nwav)), gp_noise),
]

quads = quadrant_columns(ds, src; olr_cutoff, umin)
for q in 1:4
    println("quadrant $(QUAD_NAMES[q]): $(length(quads[q][1])) candidate columns")
end
xs_all = reduce(vcat, first.(quads))
ys_all = reduce(vcat, getindex.(quads, 2))
ts_all = reduce(vcat, last.(quads))

run_cases = true
if run_cases
    for (name, model_of, noise) in cases
        println("\n=== $name ===")
        Random.seed!(0)
        F = calibrate_total_flux(model_of, ds, xs_all, ys_all, ts_all;
                                 src, kw, max_nw, zis, dt=dt_avg)
        spec_model = model_of(F)
        for q in 1:4
            xs, ys, ts = quads[q]
            # Same seed per quadrant across cases -> ensemble_accuracy draws the
            # same columns (its first rand call), so cases are paired column-by-column.
            Random.seed!(q)
            res = ensemble_accuracy(ds, retrieve_fluxvec_from_model!;
                kw, src, reg, max_nw, nsamp=nsamp_q, bic_opts,
                retrieve_args=(spec_model, noise), project, zis, xs, ys, ts)
            res = merge(res, (total_flux = [F],))
            save_ensemble_to_netcdf(joinpath(outdir, "$(name)_q$(q).nc"), res)
        end
    end
end

# =====================================================================
# 5. Analysis helpers
# =====================================================================

# NB: unflatten_square in wrf-utils.jl sizes its output with maximum(offsets)
# (the TOTAL length) instead of maximum(diff(offsets)), so it allocates
# nsamp x (all waves). This version uses the per-row max.
function ragged_to_matrix(data, offsets)
    offsets = Int.(offsets)
    n = length(offsets) - 1
    nxs = diff(offsets)
    out = zeros(n, maximum(nxs))
    for i in 1:n
        out[i, 1:nxs[i]] .= view(data, offsets[i]+1:offsets[i+1])
    end
    return out, nxs
end

"""
    wind_frame(spectra, nxs, θw; cflag=99.0) -> (rotated, frac_nonbreaking)

Rotate each column's waves into its source-wind frame (θ -> θ - θw), so
+c_par is downwind. Non-breaking placeholder waves from project_to_min!
(c = 100) carry no phase-speed information: their flux is zeroed and
returned separately as a fraction of the column's total.
"""
function wind_frame(spectra, nxs, θw; cflag=99.0)
    out = Float64.(spectra)
    fnb = fill(NaN, size(spectra, 1))
    for i in axes(spectra, 1)
        tot = 0.0; nb = 0.0
        for k in 1:div(nxs[i], 3)
            f = out[i, 3k]
            tot += f
            out[i, 3k-2] -= θw[i]
            if out[i, 3k-1] > cflag
                nb += f
                out[i, 3k] = 0.0
            end
        end
        tot > 0 && (fnb[i] = nb/tot)
    end
    return out, fnb
end

"""
Per-column flux-weighted statistics in the wind frame:
  m1     mean c_par            (odd: a one-sided tail moves this)
  aniso  (<c_par²>-<c_perp²>)/(<c_par²>+<c_perp²>)  (even: the ±x bucketing artifact moves this)
  fdown  flux fraction with c_par >  ctail
  fup    flux fraction with c_par < -ctail
"""
function wind_moments(ws, nxs; ctail=2csig)
    n = size(ws, 1)
    m1 = fill(NaN, n); aniso = fill(NaN, n); fdown = fill(NaN, n); fup = fill(NaN, n)
    for i in 1:n
        F = 0.0; s1 = 0.0; spar = 0.0; sperp = 0.0; dn = 0.0; up = 0.0
        for k in 1:div(nxs[i], 3)
            θ, c, f = ws[i, 3k-2], ws[i, 3k-1], ws[i, 3k]
            f == 0 && continue
            cp, cq = c*cos(θ), c*sin(θ)
            F += f; s1 += f*cp; spar += f*cp^2; sperp += f*cq^2
            cp >  ctail && (dn += f)
            cp < -ctail && (up += f)
        end
        F == 0 && continue
        m1[i] = s1/F
        aniso[i] = (spar - sperp)/(spar + sperp + eps())
        fdown[i] = dn/F
        fup[i] = up/F
    end
    return (; m1, aniso, fdown, fup)
end

function boot_mean(x; nboot=2000)
    x = filter(!isnan, x)
    n = length(x)
    n < 2 && return (NaN, NaN, NaN)
    bs = [mean(rand(x, n)) for _ in 1:nboot]
    return (mean(x), quantile(bs, 0.025), quantile(bs, 0.975))
end

binned(stat, spd, edges) =
    [boot_mean(stat[(spd .>= edges[j]) .& (spd .< edges[j+1])]) for j in 1:length(edges)-1]

function source_wind(ds, xs, ys, ts, srcv)
    n = length(xs)
    s(i) = srcv isa Integer ? srcv : srcv[i]
    u = [ds[:U][xs[i], ys[i], s(i), ts[i]] for i in 1:n]
    v = [ds[:V][xs[i], ys[i], s(i), ts[i]] for i in 1:n]
    return atan.(v, u), hypot.(u, v)
end

function analyze_run(res, ds, src)
    θw, spd = source_wind(ds, Int.(res.xs), Int.(res.ys), Int.(res.ts), src)
    rec, fnb_rec = wind_frame(res.spectra, res.nxs, θw)
    ks, nxks = ragged_to_matrix(res.known_spectra, res.ks_offsets)
    tru, fnb_tru = wind_frame(ks, nxks, θw)
    return (; θw, spd, res, ks, nxks, rec, tru, fnb_rec, fnb_tru,
              mrec = wind_moments(rec, res.nxs), mtru = wind_moments(tru, nxks))
end

function analyze_real(file, ds; olr_cutoff, umin)
    sp  = ncread(file, "spectra"); nxs = Int.(ncread(file, "nxs"))
    xs  = Int.(ncread(file, "xs")); ys = Int.(ncread(file, "ys")); ts = Int.(ncread(file, "ts"))
    srv = Int.(ncread(file, "src"))
    conv = [abs(ds[:conv_dist_st][xs[i], ys[i], ts[i]]) < olr_cutoff for i in eachindex(xs)]
    keep = findall((nxs .> 0) .& (srv .> 0) .& conv)
    θw, spd = source_wind(ds, xs[keep], ys[keep], ts[keep], srv[keep])
    k2 = findall(spd .>= umin)
    keep, θw, spd = keep[k2], θw[k2], spd[k2]
    # If the real run used project=false, non-breaking waves sit at arbitrary
    # large c rather than at 100; lower cflag accordingly.
    rec, fnb = wind_frame(sp[keep, :], nxs[keep], θw)
    return (; θw, spd, rec, nxs=nxs[keep], fnb, m=wind_moments(rec, nxs[keep]))
end

circmean(θ) = atan(mean(sin.(θ)), mean(cos.(θ)))
pool(sel, f, g) = reduce(vcat, [getfield(g(a), f) for a in sel])

# =====================================================================
# 6. Analysis
# =====================================================================
grid  = -40.0:0.5:40.0
edges = [2.0, 5.0, 10.0, 15.0, 20.0, 30.0, 60.0]
ctrs  = 0.5 .* (edges[1:end-1] .+ edges[2:end])
realdat = isnothing(real_file) ? nothing : analyze_real(real_file, ds; olr_cutoff, umin)

marginal(dens) = vec(sum(dens, dims=1)) .* step(grid)   # integrate over c_perp -> f(c_par)

summary_rows = []
p_m1 = plot(xlabel="|U_src| (m/s)", ylabel="flux-weighted mean c_par (m/s)",
            title="Downwind shift vs source wind speed", legend=:topleft)

for (name, _, _) in cases
    A = [analyze_run(load_ensemble_from_netcdf(joinpath(outdir, "$(name)_q$(q).nc")), ds, src)
         for q in 1:4]

    # --- earth frame, per quadrant (truth row / recon row) ---
    panels = Any[]
    for row in (:truth, :recon), q in 1:4
        a = A[q]
        dens = row === :truth ? ensemble_mean_density(a.ks, a.nxks, grid) :
                                ensemble_mean_density(a.res.spectra, a.res.nxs, grid)
        p = heatmap(grid, grid, dens, aspect_ratio=1, colorbar=false,
                    title="$(row) $(QUAD_NAMES[q])", titlefontsize=8)
        θ̄, s̄ = circmean(a.θw), mean(a.spd)
        plot!(p, [0, s̄*cos(θ̄)], [0, s̄*sin(θ̄)], arrow=true, color=:white, lw=2, label="")
        push!(panels, p)
    end
    savefig(plot(panels..., layout=(2, 4), size=(1400, 700)),
            joinpath(outdir, "$(name)_earth_quadrants.png"))

    # --- wind frame, pooled over quadrants ---
    dtru = mean(ensemble_mean_density(a.tru, a.nxks, grid) for a in A)
    drec = mean(ensemble_mean_density(a.rec, a.res.nxs, grid) for a in A)
    lim = maximum(abs, drec .- dtru)
    pw = plot(
        heatmap(grid, grid, dtru, aspect_ratio=1, title="truth (wind frame)"),
        heatmap(grid, grid, drec, aspect_ratio=1, title="recon (wind frame)"),
        heatmap(grid, grid, drec .- dtru, aspect_ratio=1, title="recon - truth",
                c=:balance, clims=(-lim, lim)),
        layout=(1, 3), size=(1500, 450), xlabel="c_par (downwind +)", ylabel="c_perp")
    savefig(pw, joinpath(outdir, "$(name)_windframe.png"))

    pm = plot(grid, marginal(dtru), label="truth", xlabel="c_par (m/s, downwind +)",
              ylabel="flux density", title="$name: along-wind marginal")
    plot!(pm, grid, marginal(drec), label="recon")
    if !isnothing(realdat)
        dreal = ensemble_mean_density(realdat.rec, realdat.nxs, grid)
        plot!(pm, grid, marginal(dreal) .* (sum(marginal(drec))/sum(marginal(dreal))),
              label="real data (rescaled)", ls=:dash)
    end
    savefig(pm, joinpath(outdir, "$(name)_cpar_marginal.png"))

    # --- per-column paired statistics ---
    for q in 0:4
        sel = q == 0 ? A : A[q:q]
        Δm1 = pool(sel, :m1, a -> a.mrec) .- pool(sel, :m1, a -> a.mtru)
        Δan = pool(sel, :aniso, a -> a.mrec) .- pool(sel, :aniso, a -> a.mtru)
        push!(summary_rows, (case=name, quad=q == 0 ? "pooled" : QUAD_NAMES[q],
            dm1=boot_mean(Δm1), daniso=boot_mean(Δan),
            fdown_tru=mean(filter(!isnan, pool(sel, :fdown, a -> a.mtru))),
            fdown_rec=mean(filter(!isnan, pool(sel, :fdown, a -> a.mrec))),
            fup_tru=mean(filter(!isnan, pool(sel, :fup, a -> a.mtru))),
            fup_rec=mean(filter(!isnan, pool(sel, :fup, a -> a.mrec))),
            fnb_tru=mean(filter(!isnan, reduce(vcat, [a.fnb_tru for a in sel]))),
            fnb_rec=mean(filter(!isnan, reduce(vcat, [a.fnb_rec for a in sel])))))
    end

    # --- m1 vs |U_src| ---
    spd = reduce(vcat, [a.spd for a in A])
    for (lab, getm, ls) in (("truth", a -> a.mtru.m1, :dot), ("recon", a -> a.mrec.m1, :solid))
        b = binned(reduce(vcat, [getm(a) for a in A]), spd, edges)
        μ = first.(b)
        plot!(p_m1, ctrs, μ, ribbon=(μ .- getindex.(b, 2), getindex.(b, 3) .- μ),
              label="$name $lab", ls=ls, marker=:circle, ms=3, fillalpha=0.15)
    end
end

if !isnothing(realdat)
    b = binned(realdat.m.m1, realdat.spd, edges)
    μ = first.(b)
    plot!(p_m1, ctrs, μ, ribbon=(μ .- getindex.(b, 2), getindex.(b, 3) .- μ),
          label="real data", color=:black, lw=3, marker=:diamond)
end
savefig(p_m1, joinpath(outdir, "m1_vs_speed.png"))

fmt(t) = "$(round(t[1], digits=2)) [$(round(t[2], digits=2)), $(round(t[3], digits=2))]"
println("\ncase        quad      Δm1 (recon-truth) [95% CI]   Δaniso [95% CI]        " *
        "f_down tru/rec   f_up tru/rec   f_nonbreak tru/rec")
for r in summary_rows
    println(rpad(r.case, 12), rpad(r.quad, 10), rpad(fmt(r.dm1), 29), rpad(fmt(r.daniso), 23),
            rpad("$(round(r.fdown_tru, digits=3))/$(round(r.fdown_rec, digits=3))", 17),
            rpad("$(round(r.fup_tru, digits=3))/$(round(r.fup_rec, digits=3))", 15),
            "$(round(r.fnb_tru, digits=3))/$(round(r.fnb_rec, digits=3))")
end