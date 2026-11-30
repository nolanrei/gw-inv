# Testing/conv_annuli.jl
#
# Mean recovered spectra over deep-convective vs. not-deep-convective columns
# (split by OLR), drawn as annulus heatmaps whose color axis can be shared across
# any set of panels, including panels from different cases.
#
# Replaces wrf_setup.jl + shallow_vs_deep_conv.jl + the temp annulus file for this
# workflow. Each case is loaded into its own ConvCase value, so several cases can
# be open at once and nothing relies on globals like `case`, `cf` or `wrf_ds`.
#
# Run from the repo root (outputs go to Testing/c<case>/...):
#
#   include("Testing/conv_annuli.jl")
#   c4 = load_conv_case(4)
#   c7 = load_conv_case(7)
#
#   standard_plots(c4)       # everything shallow_vs_deep_conv.jl used to make
#   standard_plots(c7)
#
#   # background (not-deep) spectrum, case 4 vs case 7, one color axis
#   save_panels([panel(c4, :shallow), panel(c7, :shallow)])
#   # -> Testing/c4/ans_rot_not_deep_47.png, Testing/c7/ans_rot_not_deep_47.png
#
#   olr_flux_plot(c4)        # the OLR vs. column-flux scatter (was commented out)

using Random
using Plots
using NetCDF

include("../waccm-utils.jl")
include("../wrf-utils.jl")          # load_wrf_case
include("../L81-2.jl")
include("../reconstruct_dataset.jl") # load_ensemble_from_netcdf, condense_spectra
# splat_spectrum! must also be defined (it was in scope when the temp file ran);
# include the file that defines it here if it isn't one of the above.

# ═════════════════════════════════════════════════════════════════════════════════
# Loading a case
# ═════════════════════════════════════════════════════════════════════════════════

"""
    ConvCase

One case's reconstruction plus the per-column WRF fields this analysis needs.
The WRF dataset itself is not kept (only OLR and the source-level wind for each
reconstructed column), so holding several cases at once is cheap.
"""
struct ConvCase
    case::Int
    cf::NamedTuple             # reconstruction, from full_recon.nc
    olr::Vector{Float64}       # OLR per column (W/m^2)
    θwind::Vector{Float64}     # source-level wind direction per column (rad)
    src::Int                   # U_raw/V_raw level used for θwind
    deep::Vector{Int}          # columns with OLR <  cutoff
    shallow::Vector{Int}       # columns with OLR >= cutoff
end

"""
    load_conv_case(case; src=16, olr_cutoff=200.0, recon=..., wrf_ds=nothing)

Load the reconstruction for `case`, look up OLR and the wind at raw level `src`
for each column, and split the columns into deep / not-deep by `olr_cutoff`.
Pass an already-loaded `wrf_ds` to skip `load_wrf_case`.
Columns that were never processed (nxs < 0) are left out of both groups.
"""
function load_conv_case(case::Int; src::Int=16, olr_cutoff=200.0,
                        recon="Testing/c$(case)/full_recon.nc", wrf_ds=nothing)
    ds = isnothing(wrf_ds) ? load_wrf_case(case) : wrf_ds
    ds_case = get(DimensionalData.metadata(ds), "case", case)
    ds_case == case || error("wrf_ds is case $ds_case, not case $case")

    cf = load_ensemble_from_netcdf(recon)
    OLR, U, V = ds[:olr], ds[:U_raw], ds[:V_raw]

    ncol = size(cf.spectra, 1)
    olr  = Vector{Float64}(undef, ncol)
    θ    = Vector{Float64}(undef, ncol)
    for i in 1:ncol
        x, y, t = cf.xs[i], cf.ys[i], cf.ts[i]
        olr[i] = OLR[x, y, t]
        θ[i]   = atan(V[x, y, src, t], U[x, y, src, t])
    end

    valid   = findall(>=(0), cf.nxs)
    deep    = filter(i -> olr[i] <  olr_cutoff, valid)
    shallow = filter(i -> olr[i] >= olr_cutoff, valid)
    nbad = ncol - length(valid)
    nbad > 0 && @warn "case $case: $nbad unprocessed columns (nxs < 0) left out"
    println("case $case: $(length(deep)) deep, $(length(shallow)) not deep")

    return ConvCase(case, cf, olr, θ, src, deep, shallow)
end

# ═════════════════════════════════════════════════════════════════════════════════
# Choosing columns and averaging their spectra
# ═════════════════════════════════════════════════════════════════════════════════

"Bin 1..nbins of wind direction θ, counterclockwise from east."
wind_bin(θ, nbins) = min(nbins, floor(Int, nbins * mod2pi(θ) / 2π) + 1)

"Center of wind bin `b`, in whole degrees (used in file names)."
bin_degrees(b, nbins) = round(Int, (b - 0.5) * 360 / nbins)

"""
    columns(cc, kind; bin=nothing, nbins=4)

Column indices for `kind` (`:deep`, `:shallow` or `:all`), optionally restricted
to those whose source-level wind falls in direction bin `bin` of `nbins`.
"""
function columns(cc::ConvCase, kind::Symbol; bin=nothing, nbins::Int=4)
    idxs = kind === :deep    ? cc.deep :
           kind === :shallow ? cc.shallow :
           kind === :all     ? sort(vcat(cc.deep, cc.shallow)) :
           error("kind must be :deep, :shallow or :all, got :$kind")
    isnothing(bin) && return idxs
    return filter(i -> wind_bin(cc.θwind[i], nbins) == bin, idxs)
end

"""
    mean_spectrum(cc, idxs; rotate=true)

All waves from columns `idxs` as one condensed (θ, c, flux, θ, c, flux, ...) vector,
with flux divided by the number of columns (mean flux per column). With
`rotate=true`, each column's angles are measured from its source-level wind.
"""
function mean_spectrum(cc::ConvCase, idxs::AbstractVector{<:Integer}; rotate::Bool=true)
    cf = cc.cf
    cs = condense_spectra(cf.spectra[idxs, :], cf.nxs[idxs])
    if rotate
        off = 0
        for i in idxs
            n = cf.nxs[i]
            θs = @view cs[off+1:3:off+n]
            θs .= mod2pi.(θs .- cc.θwind[i])
            off += n
        end
    end
    cs[3:3:end] ./= max(length(idxs), 1)
    return cs
end

# ═════════════════════════════════════════════════════════════════════════════════
# Annulus grids
# ═════════════════════════════════════════════════════════════════════════════════

Base.@kwdef struct AnnulusGrid
    cmax::Float64 = 25.0   # largest phase speed shown (m/s)
    r0::Float64   = 2.0    # radial shift: speed c is drawn at radius c + r0
    ep::Float64   = 2.0    # splat width parameter
    n::Int        = 200    # grid points per side
end

radius(ag::AnnulusGrid) = ag.cmax + ag.r0      # the grid must reach the shifted radius
axis1d(ag::AnnulusGrid) = range(-radius(ag), radius(ag), length=ag.n)

"One annulus heatmap's data plus what's needed to label and name it."
struct Panel
    G::Matrix{Float64}
    ag::AnnulusGrid
    case::Int
    kind::Symbol
    rotate::Bool
    bin::Union{Nothing,Int}
    nbins::Int
    ncols::Int            # number of columns averaged
end

"""
    panel(cc, kind; rotate=true, bin=nothing, nbins=4, nsub=nothing, seed=1, ag=AnnulusGrid())

Mean spectrum over the chosen columns, splatted onto the annulus grid.
`nsub` caps the number of columns with a seeded random subsample, so
reruns give the same picture.
"""
function panel(cc::ConvCase, kind::Symbol; rotate::Bool=true, bin=nothing, nbins::Int=4,
               nsub=nothing, seed::Integer=1, ag::AnnulusGrid=AnnulusGrid())
    idxs = columns(cc, kind; bin, nbins)
    if !isnothing(nsub) && length(idxs) > nsub
        idxs = sort(shuffle(Xoshiro(seed), idxs)[1:nsub])
    end
    isempty(idxs) && @warn "case $(cc.case) $kind bin=$bin: no columns; panel will be empty"

    cs = mean_spectrum(cc, idxs; rotate)
    G  = zeros(ag.n, ag.n)
    splat_spectrum!(G, axis1d(ag), cs, length(cs); c0=ag.r0, ep=ag.ep, normalize=true)
    return Panel(G, ag, cc.case, kind, rotate, bin, nbins, length(idxs))
end

# ═════════════════════════════════════════════════════════════════════════════════
# Plotting and saving
# ═════════════════════════════════════════════════════════════════════════════════

function speed_rings!(p, cs, r0)
    θ = range(0, 2π, length=200)
    for c in cs
        r = c + r0
        plot!(p, r .* cos.(θ), r .* sin.(θ); color=:gray, lw=0.5, ls=:dash, label=false)
        annotate!(p, r/√2, r/√2, text("$c", 7, :gray, :left, :bottom))
    end
    return p
end

"""
    annulus_plot(pn::Panel, clims; tick_step=5, cmap=:Blues, kw...)

Draw one panel with a fixed color range. Extra keywords go to `heatmap`
(e.g. `title=...`). With a rotated panel the axes are along / across the wind.
"""
function annulus_plot(pn::Panel, clims; tick_step=5, cmap=:Blues, kw...)
    ag    = pn.ag
    lims  = (-1.05radius(ag), 1.05radius(ag))
    ticks = 0:tick_step:floor(Int, ag.cmax)
    tpos  = vcat(-reverse(ticks .+ ag.r0), ticks .+ ag.r0)
    tlab  = string.(vcat(reverse(ticks), ticks))
    xlab, ylab = pn.rotate ? ("c (m/s), along wind", "c (m/s), left of wind") :
                             ("c (m/s), eastward",   "c (m/s), northward")
    x = axis1d(ag)
    p = heatmap(x, x, permutedims(pn.G); aspect_ratio=:equal, color=cmap,
                xlims=lims, ylims=lims, clims=clims,
                xticks=(tpos, tlab), yticks=(tpos, tlab),
                xlabel=xlab, ylabel=ylab, kw...)
    return speed_rings!(p, ticks[2:end], ag.r0)
end

const KIND_NAME = Dict(:deep => "deep", :shallow => "not_deep", :all => "all")

"Default file name, e.g. Testing/c4/ans_rot_not_deep_47.png or Testing/c7/ans_deep_135.png"
function panel_path(pn::Panel, suffix)
    rot = pn.rotate ? "_rot" : ""
    bin = isnothing(pn.bin) ? "" : "_$(bin_degrees(pn.bin, pn.nbins))"
    return "Testing/c$(pn.case)/ans$(rot)_$(KIND_NAME[pn.kind])$(bin)$(suffix).png"
end

"""
    save_panels(panels; shared=true, path=panel_path, kw...)

Save each panel. With `shared=true` all of them use one color range (0, max over
all panels); with `shared=false` each gets its own. When the panels span several
cases, file names get a suffix naming them (e.g. `_47`), so cross-case plots
don't overwrite single-case ones. Returns the color range(s) used.
"""
function save_panels(panels::AbstractVector{Panel}; shared::Bool=true, path=panel_path, kw...)
    cases  = unique(pn.case for pn in panels)
    suffix = length(cases) > 1 ? "_" * join(cases) : ""
    vmax(pn) = maximum(x -> isnan(x) ? -Inf : x, pn.G)
    cmax_all = maximum(vmax, panels)

    used = map(panels) do pn
        clims = (0.0, shared ? cmax_all : vmax(pn))
        fn = path(pn, suffix)
        mkpath(dirname(fn))
        savefig(annulus_plot(pn, clims; kw...), fn)
        println("saved $fn  (n = $(pn.ncols) columns)")
        clims
    end
    return shared ? first(used) : used
end

"""
    standard_plots(cc; nsub=3000, nbins=4, shared=true)

The plots shallow_vs_deep_conv.jl made for one case:
  - wind-rotated mean spectrum, deep vs. not deep (ans_rot_deep / ans_rot_not_deep)
  - unrotated mean spectrum per source-wind direction bin, for each kind (ans_deep_45, ...)
With `shared=true` each group of panels shares a color axis.
"""
function standard_plots(cc::ConvCase; nsub=3000, nbins::Int=4, shared::Bool=true, kw...)
    save_panels([panel(cc, :deep; nsub), panel(cc, :shallow; nsub)]; shared, kw...)
    for kind in (:deep, :shallow)
        save_panels([panel(cc, kind; rotate=false, bin=b, nbins, nsub) for b in 1:nbins];
                    shared, kw...)
    end
    return nothing
end

"""
    olr_flux_plot(cc; olr_grid=150.0:300.0, path=...)

Scatter of total column flux vs. OLR with a least-squares line.
"""
function olr_flux_plot(cc::ConvCase; olr_grid=150.0:300.0,
                       path="Testing/c$(cc.case)/olr_vs_flux.png")
    idxs = columns(cc, :all)
    olr  = cc.olr[idxs]
    flux = [sum(@view cc.cf.spectra[i, 3:3:cc.cf.nxs[i]]) for i in idxs]
    coeff = hcat(ones(length(olr)), olr) \ flux
    pred  = coeff[1] .+ coeff[2] .* olr_grid

    p = scatter(olr, 1e3 .* flux; xlabel="OLR (W/m^2)", ylabel="Flux (mPa)",
                label="data", ms=2, msw=0, alpha=0.4)
    plot!(p, olr_grid, 1e3 .* pred; label="fit", lw=3)
    mkpath(dirname(path))
    savefig(p, path)
    println("saved $path")
    return p
end