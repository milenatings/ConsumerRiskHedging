function calculate_avg_EOM_price(λ, W)
    # λ: (nTimesteps, nReprDays, nScenarios)
    # W: (nReprDays, nScenarios)
    nH, nD, nY = size(λ)
    @assert size(W, 1) == nD && size(W, 2) == nY "W must be (nReprDays, nScenarios)"

    λ_avg = zeros(Float64, nY)  # one scalar per scenario

    for jy in 1:nY
        s = 0.0
        for jd in 1:nD
            day_mean = sum(λ[h, jd, jy] for h in 1:nH) / nH  # average over hours
            s += W[jd, jy] * day_mean                        # weight by repr‑day weight
        end
        λ_avg[jy] = s
    end

    return λ_avg
end

"""
    calculate_CfD_strike_price(λ_EOM, λ_CfD_contract_value, global_AF_dict, CfD_PAIRS, W, P)

Compute the implied CfD strike price per `(consumer, generator)` pair from:
- the EOM price realization `λ_EOM[h, jd, jy]`
- the equilibrium dual/contract value `λ_CfD_contract_value[pair]`
- the generator availability `global_AF_dict[gen_name][h, jd, jy]`
using representative-day weights `W[jd, jy]` and scenario probabilities `P[jy]`.

All inputs are assumed to be in consistent price units (same scale as in the ADMM model).
"""
function calculate_CfD_strike_price(
    λ_EOM::AbstractArray,
    λ_CfD_contract_value::Dict{Tuple{String,String},Float64},
    global_AF_dict::Dict{String,Array{Float64,3}},
    CfD_PAIRS,
    W::AbstractMatrix,
    P::AbstractVector
)
    JH, JD, JY = size(λ_EOM)
    @assert size(W, 1) == JD && size(W, 2) == JY "W must have shape (nReprDays, nScenarios)"
    @assert length(P) == JY

    eps = 1e-12
    strikeprice = Dict{Tuple{String,String},Float64}()

    for pair in CfD_PAIRS
        gen_name = pair[2]
        AF = global_AF_dict[gen_name]  # [jh, jd, jy]

        weighted_AF_factor = sum(P[jy] * W[jd, jy] * AF[jh, jd, jy] for jh in 1:JH, jd in 1:JD, jy in 1:JY)
        denom = max(weighted_AF_factor, eps)

        availability_weighted_EOM_price =
            sum(λ_EOM[jh, jd, jy] * P[jy] * W[jd, jy] * AF[jh, jd, jy] for jh in 1:JH, jd in 1:JD, jy in 1:JY) / denom
        strikeprice[pair] = availability_weighted_EOM_price + (λ_CfD_contract_value[pair] / denom)
    end

    return strikeprice
end

function calculate_AF_CfDPool_factor(global_AF_dict::Dict{String,Array{Float64,3}}, D_CfDPool::Dict, agents::Dict)
    sample_gen = first(agents[:GensCfD])
    AF_CfDPool_factor = zeros(size(global_AF_dict[sample_gen]))
    total_supply = 0.0
    for gen_name in agents[:GensCfD]
        q = get(D_CfDPool, gen_name, 0.0)
        AF_CfDPool_factor .+= global_AF_dict[gen_name] .* q
        total_supply += q
    end
    if total_supply > 1e-12
        AF_CfDPool_factor ./= total_supply
    end
    return AF_CfDPool_factor
end

"""Mean of per-generator AOPool premia (pooled premium offered to consumers)."""
function aopool_mean_generator_premium(results::Dict, agents::Dict)
    gs = agents[:GensAO]
    isempty(gs) && return 0.0
    return sum(results["AOPool_premium_generators"][g][end] * results["D_AOPool"][g][end] for g in gs)  / length(gs)
end

function calculate_CfDPool_strike_price(λ_EOM, CfDPool_contract_value, AF_CfDPool_factor, W, P)
    JH, JD, JY = size(λ_EOM)
    eps = 1e-12
    denom = sum(P[jy] * W[jd, jy] * AF_CfDPool_factor[jh, jd, jy] for jh in 1:JH, jd in 1:JD, jy in 1:JY)
    denom = max(denom, eps)
    avg_eom = sum(P[jy] * W[jd, jy] * AF_CfDPool_factor[jh, jd, jy] * λ_EOM[jh, jd, jy] for jh in 1:JH, jd in 1:JD, jy in 1:JY) / denom
    avg_contract = sum(P[jy] * W[jd, jy] * CfDPool_contract_value[jh, jd, jy] for jh in 1:JH, jd in 1:JD, jy in 1:JY) / denom
    return avg_eom + avg_contract
end