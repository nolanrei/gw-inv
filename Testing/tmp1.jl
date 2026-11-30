cmax = 25.0
r0   = 2.0
ep   = 2.0
n    = 200
R    = cmax + r0                         # grid must reach the shifted radius
lims = (-R*1.05, R*1.05)

cs_tick = 0:5:Int(cmax)
tpos = vcat(-reverse(cs_tick .+ r0), cs_tick .+ r0)
tlab = string.(vcat(reverse(cs_tick), cs_tick))

function speed_rings!(p, cs, r0)
    θ = range(0, 2π, length=200)
    for c in cs
        r = c + r0
        plot!(p, r .* cos.(θ), r .* sin.(θ); color=:gray, lw=0.5, ls=:dash, label=false)
        annotate!(p, r/√2, r/√2, text("$c", 7, :gray, :left, :bottom))
    end
    return p
end

spec_deep = cf.spectra[idxs_deep,:]
spec_shallow = cf.spectra[idxs_shallow,:]

rot_deep    = rot_by_wind(idxs_deep,    src_guess, cf, wrf_ds)
rot_shallow = rot_by_wind(idxs_shallow, src_guess, cf, wrf_ds)

csd = condense_spectra(rot_deep,    cf.nxs[idxs_deep])
css = condense_spectra(rot_shallow, cf.nxs[idxs_shallow])
#csd = condense_spectra(spec_deep, cf.nxs[idxs_deep])
#css = condense_spectra(spec_shallow, cf.nxs[idxs_shallow])
csd[3:3:end] ./= length(idxs_deep)       # mean flux per column
css[3:3:end] ./= length(idxs_shallow)

grid_1d = range(-R, R, length=n)
Gd4 = zeros(n, n); splat_spectrum!(Gd4, grid_1d, csd, length(csd); c0=r0, ep=ep, normalize=true)
Gs4 = zeros(n, n); splat_spectrum!(Gs4, grid_1d, css, length(css); c0=r0, ep=ep, normalize=true)

#maxc = max(maximum(Gd), maximum(Gs))
maxc = max(maximum(Gs4), maximum(Gs7))
hm(G) = speed_rings!(
    heatmap(grid_1d, grid_1d, permutedims(G); aspect_ratio=:equal, color=:Blues,
            xlims=lims, ylims=lims, clims=(0, maxc),
            xticks=(tpos, tlab), yticks=(tpos, tlab),
            xlabel="c (m/s), eastward", ylabel="c (m/s), northward"),
    cs_tick[2:end], r0)

savefig(hm(Gs4), "Testing/c4/ans_rot_not_deep_47.png")
savefig(hm(Gs7), "Testing/c7/ans_rot_not_deep_47.png")

#savefig(hm(Gd7), "Testing/c$(case)/ans_rot_deep.png")
#savefig(hm(Gs7), "Testing/c$(case)/ans_rot_not_deep.png")