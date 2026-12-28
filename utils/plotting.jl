# ===========================================================================
# Plot helpers shared by the scripts: one colour and one marker per sampler, so that a
# sampler looks the same in every figure, and the gray guides ∝ κ^a.
# ===========================================================================

using DataFrames, LaTeXStrings, Plots, Statistics

const SAMPLER_COLORS = Dict(
    "GS" => "#1baf7a",          # green
    "AG" => "#2a78d6",          # blue: the AG of a figure (the first one, if several)
    "AG-2" => "#c8322d",        # red: the second AG of a figure
    "AG-3" => "#f0a020",        # orange: the third
    "DS-AG" => "#8b5cc4",       # purple
    "RS-AG" => "#c43b6a",       # crimson
)
const SAMPLER_MARKERS = Dict("GS" => :utriangle, "AG" => :circle, "DS-AG" => :square, "RS-AG" => :diamond)
# Solid curves are drawn semi-transparent and the gray guides (dashed, dotted, dash-dotted)
# dark and on top, so that a guide stays visible where it overlaps a curve.
const SOLID_STYLE = (linealpha = 0.55, markeralpha = 0.7)
const GUIDE_STYLE = (color = :gray20, linewidth = 1.6)
const GUIDE_COLOR = :gray20
const SAMPLER_ALPHA = 0.8       # opacity of the traces of a sampler
const BAND_ALPHA = 0.18         # opacity of a min–max band

"""Save `figure` as `stem.pdf` and `stem.png`."""
function save_figure(figure, stem)
    mkpath(dirname(stem))
    savefig(figure, stem * ".pdf")
    savefig(figure, stem * ".png")
    println("Saved ", stem, ".pdf")
    return stem * ".pdf"
end

"""Legend label of a guide `∝ variable^exponent`."""
function slope_label(exponent::Real; variable = "\\kappa")
    exponent == 1 && return latexstring("\\propto ", variable)
    power = exponent == 0.5 ? "1/2" : exponent == -0.5 ? "-1/2" : exponent == 1.5 ? "3/2" :
            string(isinteger(exponent) ? Int(exponent) : exponent)
    return latexstring("\\propto ", variable, "^{", power, "}")
end

"""Mean, minimum and maximum of `column` over the repetitions of each (case, algorithm, kappa)."""
function summarize(results::DataFrame, column::Symbol)
    summary = combine(groupby(results, [:covariance_case, :algorithm, :kappa]),
                      column => mean => :mean, column => minimum => :min, column => maximum => :max,
                      nrow => :n_repetitions)
    return sort!(summary, [:covariance_case, :algorithm, :kappa])
end

"""Powers of ten covering `[lo, hi]`, for the ticks of a logarithmic axis."""
decade_ticks(lo, hi) = [10.0^k for k in ceil(Int, log10(lo)):floor(Int, log10(hi))]

"""
    axis_dots!(panel, xs, ylims; label = "", outline = false, color = :red, lift = 0, scale = 1)

Filled dots resting on the horizontal axis of a panel with a logarithmic vertical axis
and limits `ylims`, at the abscissae `xs` (centred one radius above the axis, since the
backend clips markers at the frame). With `outline` the dots get a thin white edge;
`lift` raises them by that many diameters, to stack a dot on one at nearly the same
abscissa. The heights are fractions of the panel chosen for panels ≈ 340 px high;
`scale` multiplies them, for lower panels.
"""
function axis_dots!(panel, xs, ylims; label = "", outline = false, color = :red, lift = 0, scale = 1)
    y = first(ylims) * (last(ylims) / first(ylims))^(scale * (0.0125 + 0.036lift))
    scatter!(panel, collect(xs), fill(y, length(xs)); label = label, color = color,
             markershape = :circle, markersize = 7,
             markerstrokewidth = outline ? 1 : 0, markerstrokecolor = :white)
    return panel
end
