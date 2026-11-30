include("../wrf-utils.jl")
include("../ensemble_accuracy.jl")

function eval_rbf!(out::AbstractVector, evalx::AbstractMatrix, nodex::AbstractVector,
                       w::Real, ep::Real)
    # ADDS ONTO out rather than overwriting it
    n_ev, d = size(evalx)
    length(out)   == n_ev || throw(DimensionMismatch("out must have length size(evalx,1)"))
    length(nodex) == d    || throw(DimensionMismatch("nodex must have length size(evalx,2)"))

    ep2 = ep * ep
    c   = w * (ep2 / pi)^(d / 2)  # d-dimensional normalization for rbf
    @inbounds for i in 1:n_ev
        # explicit sum prevents allocating or using view(view)
        r2 = zero(ep2)
        for j in 1:d
            δ = evalx[i, j] - nodex[j]
            r2 += δ * δ
        end
        out[i] += c * exp(-r2 * ep2)
    end
    return nothing
end

function eval_rbf_spectra!(out::AbstractVector, cc::AbstractMatrix, spec::AbstractVector, nx::Integer; c0=2.0,  ep=1.0)
    nw = div(nx,3)
    fill!(out,0.0)  # make sure there's nothing before we start writing
    for i = 1:nw
        th = spec[3i-2]
        c  = spec[3i-1] + c0  # we can't have (0,0.1) smoothing onto (pi/2,0.1) -- totally different waves.
        f  = spec[3i]
        cxy = SA[c*cos(th), c*sin(th)]
        eval_rbf!(out, cc, cxy, f, ep)   # adds onto out
    end
    return nothing
end

# load in full recon data
rec = load_ensemble_from_netcdf("Testing/c$(case)/full_recon.nc")

## Regression map

# Set up independent variable
nx,ny,nz,nt = size(wrf_ds[:U])
ns = size(rec.spectra, 1)

# rec is unstructured and includes stuff away from convection
olr_cutoff = 250.0
olr_all = wrf_ds[:olr][:,:,:]                       # read once
olr_rec = [olr_all[rec.xs[i], rec.ys[i], rec.ts[i]] for i in 1:ns]
rec_sub = olr_rec .< olr_cutoff
olrs  = olr_rec[rec_sub]
xs, ys, ts, nxs = rec.xs[rec_sub], rec.ys[rec_sub], rec.ts[rec_sub], rec.nxs[rec_sub]
spec  = rec.spectra[rec_sub, :]
nconv = count(rec_sub)


# Evaluate all spectra onto fixed grid so we can regress (i.e., smooth with RBFs)

c_off = 2.0
cmax = 30
N = 200
NN = N*N
c1d = range(-cmax, cmax, N)
ep = 1.0

spec_grid = zeros(NN, nconv)
Threads.@threads for n in 1:nconv
    splat_spectrum!(reshape(view(spec_grid, :, n), N, N), c1d, view(spec, n, :), nxs[n];
                    c0=c_off, ep=ep)
end

## Do the actual regression
A = hcat(ones(nconv), olrs .- mean(olrs))
soln = A\spec_grid'

s0 = reshape(soln[1,:], N, N)
s1 = reshape(soln[2,:], N, N)

m0 = maximum(abs, s0)
heatmap(c1d, c1d, s0', c=:balance, clims=(-m0, m0), xlabel="U (m/s)", ylabel="V (m/s)")
savefig("Testing/c$(case)/reg_olr_const.png")
m1 = maximum(abs, s1)
heatmap(c1d, c1d, s1', c=:balance, clims=(-m1, m1), xlabel="U (m/s)", ylabel="V (m/s)")
savefig("Testing/c$(case)/reg_olr_lin.png")