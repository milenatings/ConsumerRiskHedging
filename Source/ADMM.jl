# ADMM.jl — ADMM coordination for EOM and optional CfD, CfDPool, bilateral AO, AOPool, and combinations thereof.
# Shared helper: append EOM diagnostics for this iteration and optionally write to CSV (so file is updated even if run errors later).
# When bilateral AO data is present, appends AO columns (imbalance, rho, residuals, AO_premium).
# When CfD pairs exist, appends CfD aggregates and per-(consumer,generator) columns.

function _diagnostics_cfd_slug(pair::Tuple{String,String})
    c, g = pair
    return replace(string(c, "__", g), r"[^A-Za-z0-9_]+" => "_")
end

function _append_admm_eom_diagnostics(iter, ADMM, results, diagnostics_path::Union{String,Nothing})
    # Unit conventions for exported diagnostics:
    # - Model quantities are in `GWh` internally -> export in `MWh` (factor 1000)
    # - Model prices are in `million €/GWh` internally -> export in `€/MWh` (factor 1000)
    quantity_scale = 1000.0
    price_scale = 1000.0

    imb = ADMM["Imbalances"]["EOM"][end]
    λ_cur = results["λ"]["EOM"][end]
    dual_EOM = (length(ADMM["Residuals"]["Dual"]["EOM"]) > 0) ? ADMM["Residuals"]["Dual"]["EOM"][end] : NaN
    imb_scaled = imb .* quantity_scale
    λ_scaled = λ_cur .* price_scale

    col_order = Symbol[
        :iter, :rho_EOM, :primal_residual_EOM, :dual_residual_EOM,
        :lambda_EOM_min, :lambda_EOM_max, :lambda_EOM_mean,
        :imbalance_EOM_min, :imbalance_EOM_max, :imbalance_EOM_mean, :imbalance_EOM_norm,
    ]
    rowd = Dict{Symbol,Any}(
        :iter => iter,
        :rho_EOM => ADMM["ρ"]["EOM"][end],
        :primal_residual_EOM => ADMM["Residuals"]["Primal"]["EOM"][end] * quantity_scale,
        :dual_residual_EOM => dual_EOM * quantity_scale,
        :lambda_EOM_min => minimum(λ_scaled),
        :lambda_EOM_max => maximum(λ_scaled),
        :lambda_EOM_mean => sum(λ_scaled) / length(λ_scaled),
        :imbalance_EOM_min => minimum(imb_scaled),
        :imbalance_EOM_max => maximum(imb_scaled),
        :imbalance_EOM_mean => sum(imb_scaled) / length(imb_scaled),
        :imbalance_EOM_norm => sqrt(sum(imb_scaled .^ 2)),
    )

    has_ao = haskey(ADMM["Imbalances"], "AO") && haskey(ADMM["Residuals"]["Primal"], "AO") && !isempty(ADMM["Residuals"]["Primal"]["AO"])
    if has_ao
        ao_primal_agg = sqrt(sum((ADMM["Residuals"]["Primal"]["AO"][p][end])^2 for p in keys(ADMM["Residuals"]["Primal"]["AO"]))) * quantity_scale
        ao_dual_agg = sqrt(sum((ADMM["Residuals"]["Dual"]["AO"][p][end])^2 for p in keys(ADMM["Residuals"]["Dual"]["AO"]))) * quantity_scale
        rho_ao_vals = [ADMM["ρ"]["AO"][p][end] for p in keys(ADMM["ρ"]["AO"])]
        imb_ao_norm_agg = sqrt(sum((ADMM["Imbalances"]["AO"][p][end])^2 for p in keys(ADMM["Imbalances"]["AO"]))) * quantity_scale
        prem_ao_vals = [results["AO_premium"][p][end] * price_scale for p in keys(results["AO_premium"]) if p isa Tuple]
        append!(col_order, [
            :primal_residual_AO_agg, :dual_residual_AO_agg, :rho_AO_min, :rho_AO_max, :rho_AO_mean,
            :imbalance_AO_norm_agg, :AO_premium_min, :AO_premium_max, :AO_premium_mean,
        ])
        rowd[:primal_residual_AO_agg] = ao_primal_agg
        rowd[:dual_residual_AO_agg] = ao_dual_agg
        rowd[:rho_AO_min] = minimum(rho_ao_vals)
        rowd[:rho_AO_max] = maximum(rho_ao_vals)
        rowd[:rho_AO_mean] = sum(rho_ao_vals) / length(rho_ao_vals)
        rowd[:imbalance_AO_norm_agg] = imb_ao_norm_agg
        rowd[:AO_premium_min] = minimum(prem_ao_vals)
        rowd[:AO_premium_max] = maximum(prem_ao_vals)
        rowd[:AO_premium_mean] = sum(prem_ao_vals) / length(prem_ao_vals)
    end

    cfd_pairs_diag = get(ADMM, "diagnostics_cfd_pairs", Tuple{String,String}[])
    bilateral_cfd_updated = !isempty(cfd_pairs_diag) &&
        any(length(ADMM["Imbalances"]["CfD"][p]) > 1 for p in cfd_pairs_diag if haskey(ADMM["Imbalances"]["CfD"], p))
    has_cfd = !isempty(cfd_pairs_diag) &&
        haskey(ADMM["Imbalances"], "CfD") &&
        haskey(ADMM["Residuals"]["Primal"], "CfD") &&
        haskey(results["λ"], "CfD_contract_value") &&
        bilateral_cfd_updated

    if has_cfd
        cfd_primal_agg = sqrt(sum((ADMM["Residuals"]["Primal"]["CfD"][p][end])^2 for p in cfd_pairs_diag)) * quantity_scale
        cfd_dual_agg = sqrt(sum((ADMM["Residuals"]["Dual"]["CfD"][p][end])^2 for p in cfd_pairs_diag)) * quantity_scale
        rho_cfd_vals = [ADMM["ρ"]["CfD"][p][end] for p in cfd_pairs_diag]
        lam_cfd_vals = [results["λ"]["CfD_contract_value"][p][end] * price_scale for p in cfd_pairs_diag]
        imb_cfd_vals = [ADMM["Imbalances"]["CfD"][p][end] * quantity_scale for p in cfd_pairs_diag]
        append!(col_order, [
            :primal_residual_CfD_agg, :dual_residual_CfD_agg,
            :rho_CfD_min, :rho_CfD_max, :rho_CfD_mean,
            :lambda_CfD_min, :lambda_CfD_max, :lambda_CfD_mean,
            :imbalance_CfD_norm_agg,
        ])
        rowd[:primal_residual_CfD_agg] = cfd_primal_agg
        rowd[:dual_residual_CfD_agg] = cfd_dual_agg
        rowd[:rho_CfD_min] = minimum(rho_cfd_vals)
        rowd[:rho_CfD_max] = maximum(rho_cfd_vals)
        rowd[:rho_CfD_mean] = sum(rho_cfd_vals) / length(rho_cfd_vals)
        rowd[:lambda_CfD_min] = minimum(lam_cfd_vals)
        rowd[:lambda_CfD_max] = maximum(lam_cfd_vals)
        rowd[:lambda_CfD_mean] = sum(lam_cfd_vals) / length(lam_cfd_vals)
        rowd[:imbalance_CfD_norm_agg] = sqrt(sum(x^2 for x in imb_cfd_vals))
        for p in cfd_pairs_diag
            slug = _diagnostics_cfd_slug(p)
            sym_imb = Symbol("imbalance_CfD_" * slug)
            sym_pr = Symbol("primal_residual_CfD_" * slug)
            sym_du = Symbol("dual_residual_CfD_" * slug)
            sym_la = Symbol("lambda_CfD_" * slug)
            sym_rh = Symbol("rho_CfD_" * slug)
            push!(col_order, sym_imb, sym_pr, sym_du, sym_la, sym_rh)
        rowd[sym_imb] = ADMM["Imbalances"]["CfD"][p][end] * quantity_scale
        rowd[sym_pr] = ADMM["Residuals"]["Primal"]["CfD"][p][end] * quantity_scale
        rowd[sym_du] = ADMM["Residuals"]["Dual"]["CfD"][p][end] * quantity_scale
        rowd[sym_la] = results["λ"]["CfD_contract_value"][p][end] * price_scale
            rowd[sym_rh] = ADMM["ρ"]["CfD"][p][end]
        end
    end

    has_cfd_pool = haskey(ADMM["Imbalances"], "CfDPool") &&
        haskey(ADMM["Residuals"]["Primal"], "CfDPool") &&
        haskey(ADMM["Residuals"]["Dual"], "CfDPool") &&
        haskey(ADMM["ρ"], "CfDPool") &&
        haskey(results["λ"], "CfDPool_contract_value") &&
        haskey(results["λ"], "CfDPool_strike_price") &&
        haskey(results, "AF_CfDPool_factor")

    if has_cfd_pool
        imb_pool = ADMM["Imbalances"]["CfDPool"][end] .* quantity_scale
        lam_pool = results["λ"]["CfDPool_contract_value"][end] .* price_scale
        af_pool = results["AF_CfDPool_factor"][end]
        pool_vals = [results["D_CfDPool"][m][end] for m in keys(results["D_CfDPool"])]
        pool_gen_vals = [x for x in pool_vals if x >= 0.0]
        pool_con_vals = [x for x in pool_vals if x < 0.0]
        append!(col_order, [
            :primal_residual_CfDPool, :dual_residual_CfDPool, :rho_CfDPool,
            :lambda_CfDPool_min, :lambda_CfDPool_max, :lambda_CfDPool_mean,
            :strike_CfDPool, :imbalance_CfDPool_norm,
            :D_CfDPool_supply_total, :D_CfDPool_demand_total,
            :AF_CfDPool_min, :AF_CfDPool_max, :AF_CfDPool_mean,
        ])
        rowd[:primal_residual_CfDPool] = ADMM["Residuals"]["Primal"]["CfDPool"][end] * quantity_scale
        rowd[:dual_residual_CfDPool] = ADMM["Residuals"]["Dual"]["CfDPool"][end] * quantity_scale
        rowd[:rho_CfDPool] = ADMM["ρ"]["CfDPool"][end]
        rowd[:lambda_CfDPool_min] = minimum(lam_pool)
        rowd[:lambda_CfDPool_max] = maximum(lam_pool)
        rowd[:lambda_CfDPool_mean] = sum(lam_pool) / length(lam_pool)
        rowd[:strike_CfDPool] = price_scale * results["λ"]["CfDPool_strike_price"][end]
        rowd[:imbalance_CfDPool_norm] = sqrt(sum(imb_pool .^ 2))
        rowd[:D_CfDPool_supply_total] = isempty(pool_gen_vals) ? 0.0 : sum(pool_gen_vals) * quantity_scale
        rowd[:D_CfDPool_demand_total] = isempty(pool_con_vals) ? 0.0 : sum(pool_con_vals) * quantity_scale
        rowd[:AF_CfDPool_min] = minimum(af_pool)
        rowd[:AF_CfDPool_max] = maximum(af_pool)
        rowd[:AF_CfDPool_mean] = sum(af_pool) / length(af_pool)

        for m in sort!(collect(keys(results["D_CfDPool"])))
            sym_q = Symbol("D_CfDPool_" * replace(m, r"[^A-Za-z0-9_]+" => "_"))
            push!(col_order, sym_q)
            rowd[sym_q] = results["D_CfDPool"][m][end] * quantity_scale
        end
    end

    has_ao_pool = haskey(ADMM["Imbalances"], "AOPool") &&
        haskey(ADMM["Residuals"]["Primal"], "AOPool") &&
        haskey(ADMM["Residuals"]["Dual"], "AOPool") &&
        haskey(ADMM["ρ"], "AOPool") &&
        haskey(results, "AOPool_premium")

    if has_ao_pool
        imb_ao = ADMM["Imbalances"]["AOPool"][end] * quantity_scale
        pool_vals = [results["D_AOPool"][m][end] for m in keys(results["D_AOPool"])]
        pool_gen_vals = [x for x in pool_vals if x >= 0.0]
        pool_con_vals = [x for x in pool_vals if x < 0.0]
        prem_gen_vals = haskey(results, "AOPool_premium_generators") ? [results["AOPool_premium_generators"][g][end] * price_scale for g in sort(collect(keys(results["AOPool_premium_generators"])))] : Float64[]
        append!(col_order, [
            :primal_residual_AOPool, :dual_residual_AOPool, :rho_AOPool,
            :AOPool_premium_mean, :imbalance_AOPool_scalar,
            :D_AOPool_supply_total, :D_AOPool_demand_total,
            :AOPool_premium_gen_min, :AOPool_premium_gen_max, :AOPool_premium_gen_mean,
        ])
        rowd[:primal_residual_AOPool] = ADMM["Residuals"]["Primal"]["AOPool"][end] * quantity_scale
        rowd[:dual_residual_AOPool] = ADMM["Residuals"]["Dual"]["AOPool"][end] * quantity_scale
        rowd[:rho_AOPool] = ADMM["ρ"]["AOPool"][end]
        rowd[:AOPool_premium_mean] = price_scale * results["AOPool_premium"][end]
        rowd[:imbalance_AOPool_scalar] = imb_ao
        rowd[:D_AOPool_supply_total] = isempty(pool_gen_vals) ? 0.0 : sum(pool_gen_vals) * quantity_scale
        rowd[:D_AOPool_demand_total] = isempty(pool_con_vals) ? 0.0 : sum(pool_con_vals) * quantity_scale
        rowd[:AOPool_premium_gen_min] = isempty(prem_gen_vals) ? NaN : minimum(prem_gen_vals)
        rowd[:AOPool_premium_gen_max] = isempty(prem_gen_vals) ? NaN : maximum(prem_gen_vals)
        rowd[:AOPool_premium_gen_mean] = isempty(prem_gen_vals) ? NaN : sum(prem_gen_vals) / length(prem_gen_vals)
        for m in sort!(collect(keys(results["D_AOPool"])))
            sym_q = Symbol("D_AOPool_" * replace(m, r"[^A-Za-z0-9_]+" => "_"))
            push!(col_order, sym_q)
            rowd[sym_q] = results["D_AOPool"][m][end] * quantity_scale
        end
    end

    push!(ADMM["iter_diagnostics"], rowd)

    if diagnostics_path !== nothing
        if iter == 1
            ADMM["_diagnostics_csv_columns"] = col_order
        end
        cols = ADMM["_diagnostics_csv_columns"]
        open(diagnostics_path, iter == 1 ? "w" : "a") do io
            if iter == 1
                println(io, join(string.(cols), ";"))
            end
            println(io, join((rowd[k] for k in cols), ";"))
        end
    end
end

function ADMM_EOM!(results::Dict, ADMM::Dict, EOM::Dict, mdict::Dict, agents::Dict, data::Dict, TO::TimerOutput, is_risk::Bool; diagnostics_path::Union{String,Nothing}=nothing)
    convergence = 0
    iterations = ProgressBar(1:data["ADMM"]["max_iter"])

    for iter in iterations
        if convergence == 0
            # Multi-threaded version
            @sync for m in agents[:all] 
                try
                    ADMM_subroutine_EOM!(m, results, ADMM, EOM, mdict[m], agents, TO, is_risk)
                catch e
                    @warn "Error in ADMM subroutine for agent $m at iteration $iter: $e"
                    rethrow(e)
                end
            end

            # Imbalances 
            @timeit TO "Compute imbalances" begin
                push!(ADMM["Imbalances"]["EOM"], sum(results["g"][m][end] for m in agents[:eom]) .- EOM["D"]) 
            end

            # Primal residuals 
            @timeit TO "Compute primal residuals" begin
                push!(ADMM["Residuals"]["Primal"]["EOM"], sqrt(sum(ADMM["Imbalances"]["EOM"][end].^2)))
            end

            # Dual residuals
            @timeit TO "Compute dual residuals" begin 
                if iter > 2
                    # EOM dual residual
                    push!(ADMM["Residuals"]["Dual"]["EOM"], sqrt(sum(sum((ADMM["ρ"]["EOM"][end]*(
                        (results["g"][m][end] - sum(results["g"][mstar][end] for mstar in agents[:eom])./(EOM["nAgents"]+1)) -
                        (results["g"][m][end-1] - sum(results["g"][mstar][end-1] for mstar in agents[:eom])./(EOM["nAgents"]+1)))
                    ).^2 for m in agents[:eom]))))  

                end
            end

            # Price updates 
            @timeit TO "Update prices" begin
                # EOM price
                push!(results["λ"]["EOM"], results["λ"]["EOM"][end] - ADMM["ρ"]["EOM"][end]*ADMM["Imbalances"]["EOM"][end])
            end

            _append_admm_eom_diagnostics(iter, ADMM, results, diagnostics_path)

            # Update ρ-values
            @timeit TO "Update ρ" begin
                 update_rho_EOM!(ADMM, iter)
            end

            # Progress bar
            @timeit TO "Progress bar" begin
                set_description(iterations, string(@sprintf(
                    "pE %.2f dE %.2f ρE %.1f",
                    ADMM["Residuals"]["Primal"]["EOM"][end],
                    ADMM["Residuals"]["Dual"]["EOM"][end],
                    ADMM["ρ"]["EOM"][end]
                )))
            end

            # Check convergence: primal and dual satisfy tolerance.
            # Large peak imbalances (e.g. 50–150+ MWh) indicate structural undersupply: agents cannot or will not
            # meet demand at those times; check capacity/investment or accept residual imbalance.
            if ADMM["Residuals"]["Primal"]["EOM"][end] <= ADMM["Tolerance"]["EOM"] && ADMM["Residuals"]["Dual"]["EOM"][end] <= ADMM["Tolerance"]["EOM"] 
                convergence = 1
            end

            # store number of iterations
            ADMM["n_iter"] = copy(iter)
        end
    end
end


function ADMM_CfD!(results::Dict, ADMM::Dict, EOM::Dict, mdict::Dict, agents::Dict, data::Dict, TO::TimerOutput, is_risk::Bool; diagnostics_path::Union{String,Nothing}=nothing)
    convergence = 0
    iterations = ProgressBar(1:data["ADMM"]["max_iter"])
    cfd_pairs = [(c, g) for c in agents[:Cons], g in agents[:GensCfD]]
    sample_agent = first(agents[:all])
    W_matrix = mdict[sample_agent].ext[:parameters][:W]
    P = mdict[sample_agent].ext[:parameters][:P]
    global_AF_dict = Dict{String,Array{Float64,3}}(
        g => Array(mdict[g].ext[:timeseries][:AF]) for g in agents[:GensCfD]
    )
    
    for iter in iterations
        if convergence == 0
            # Multi-threaded version
            @sync for m in agents[:all] 
                try
                    ADMM_subroutine_CfD!(m, results, ADMM, EOM, mdict[m], agents, TO, is_risk)
                catch e
                    @warn "Error in ADMM subroutine for agent $m at iteration $iter: $e"
                    rethrow(e)
                end
            end

            # Imbalances 
            @timeit TO "Compute imbalances" begin
                
                push!(ADMM["Imbalances"]["EOM"], sum(results["g"][m][end] for m in agents[:eom]) .- EOM["D"]) 
                for pair in cfd_pairs
                    push!(ADMM["Imbalances"]["CfD"][pair], 
                        sum(results["D_CfD"][m][pair][end]  for m in agents[:CfD] if haskey(results["D_CfD"][m], pair))
                    )
                end
            end

            # Primal residuals 
            @timeit TO "Compute primal residuals" begin
                push!(ADMM["Residuals"]["Primal"]["EOM"], sqrt(sum(ADMM["Imbalances"]["EOM"][end].^2)))
                for pair in cfd_pairs
                    # Only compute if the imbalance exists
                    if haskey(ADMM["Imbalances"]["CfD"], pair)
                        push!(ADMM["Residuals"]["Primal"]["CfD"][pair], sqrt(sum(ADMM["Imbalances"]["CfD"][pair][end].^2)))
                    end
                end
            end

            # Dual residuals
            @timeit TO "Compute dual residuals" begin 
                if iter > 2
                    # EOM dual residual
                    push!(ADMM["Residuals"]["Dual"]["EOM"], sqrt(sum(sum((ADMM["ρ"]["EOM"][end]*(
                        (results["g"][m][end] - sum(results["g"][mstar][end] for mstar in agents[:eom])./(EOM["nAgents"]+1)) -
                        (results["g"][m][end-1] - sum(results["g"][mstar][end-1] for mstar in agents[:eom])./(EOM["nAgents"]+1)))
                    ).^2 for m in agents[:eom]))))  

                    for pair in cfd_pairs
                        reporting_agents = [m for m in agents[:CfD] if haskey(results["D_CfD"][m], pair)]
                        vals_iter = [results["D_CfD"][m][pair][end]   for m in reporting_agents]
                        vals_prev = [results["D_CfD"][m][pair][end-1] for m in reporting_agents]
                
                        mean_iter = mean(vals_iter)
                        mean_prev = mean(vals_prev)
                
                        diffs = (vals_iter .- mean_iter) .- (vals_prev .- mean_prev)
                        ρ_val = ADMM["ρ"]["CfD"][pair][end]
                
                        push!(ADMM["Residuals"]["Dual"]["CfD"][pair], sqrt(sum((ρ_val .* diffs).^2)))
                    end
                end
            end

            # Price updates 
            @timeit TO "Update prices" begin
                # EOM price
                push!(results["λ"]["EOM"], results["λ"]["EOM"][end] - ADMM["ρ"]["EOM"][end]*ADMM["Imbalances"]["EOM"][end])

                for pair in cfd_pairs
                    if haskey(ADMM["Imbalances"]["CfD"], pair)
                        push!(results["λ"]["CfD_contract_value"][pair], results["λ"]["CfD_contract_value"][pair][end]- ADMM["ρ"]["CfD"][pair][end] * ADMM["Imbalances"]["CfD"][pair][end])
                    end
                end

                contract_value_iter = Dict{Tuple{String,String},Float64}(
                    pair => results["λ"]["CfD_contract_value"][pair][end] for pair in cfd_pairs
                )
                strike_dict = calculate_CfD_strike_price(
                    results["λ"]["EOM"][end],
                    contract_value_iter,
                    global_AF_dict,
                    cfd_pairs,
                    W_matrix,
                    P
                )
                for pair in cfd_pairs
                    push!(results["λ"]["CfD_strike_price"][pair], strike_dict[pair])
                end
            end

            _append_admm_eom_diagnostics(iter, ADMM, results, diagnostics_path)

            # Update ρ-values
            @timeit TO "Update ρ" begin
                 update_rho_CfD!(ADMM, iter)
            end

            # Progress bar
            @timeit TO "Progress bar" begin
                cfd_primal_residual = sqrt(sum((ADMM["Residuals"]["Primal"]["CfD"][pair][end])^2 for pair in keys(ADMM["Residuals"]["Primal"]["CfD"])))
                cfd_dual_residual   = sqrt(sum((ADMM["Residuals"]["Dual"]["CfD"][pair][end])^2   for pair in keys(ADMM["Residuals"]["Dual"]["CfD"])))

                set_description(iterations, string(@sprintf(
                    "pE %.2f dE %.2f | pC %.2f dC %.2f | ρE %.1f",
                    ADMM["Residuals"]["Primal"]["EOM"][end],
                    ADMM["Residuals"]["Dual"]["EOM"][end],
                    cfd_primal_residual,
                    cfd_dual_residual,
                    ADMM["ρ"]["EOM"][end]
                )))
            end
            
            # Check convergence: primal and dual satisfy tolerance 
            if ADMM["Residuals"]["Primal"]["EOM"][end] <= ADMM["Tolerance"]["EOM"] && ADMM["Residuals"]["Dual"]["EOM"][end] <= ADMM["Tolerance"]["EOM"] 
                # Aggregate CfD residuals
                cfd_primal_residual = sqrt(sum((ADMM["Residuals"]["Primal"]["CfD"][pair][end])^2 for pair in keys(ADMM["Residuals"]["Primal"]["CfD"])))
                cfd_dual_residual   = sqrt(sum((ADMM["Residuals"]["Dual"]["CfD"][pair][end])^2   for pair in keys(ADMM["Residuals"]["Dual"]["CfD"])))
                if cfd_primal_residual <= ADMM["Tolerance"]["CfD"] && cfd_dual_residual <= ADMM["Tolerance"]["CfD"]
                    convergence = 1
                end
            end
            # store number of iterations
            ADMM["n_iter"] = copy(iter)
        end
    end
end

function ADMM_CfDPool!(results::Dict, ADMM::Dict, EOM::Dict, mdict::Dict, agents::Dict, data::Dict, TO::TimerOutput, is_risk::Bool; diagnostics_path::Union{String,Nothing}=nothing)
    convergence = 0
    iterations = ProgressBar(1:data["ADMM"]["max_iter"])
    sample_agent = first(agents[:all])
    W_matrix = mdict[sample_agent].ext[:parameters][:W]
    P = mdict[sample_agent].ext[:parameters][:P]
    global_AF_dict = Dict{String,Array{Float64,3}}(
        g => Array(mdict[g].ext[:timeseries][:AF]) for g in agents[:GensCfD]
    )
    
    for iter in iterations
        if convergence == 0
            # Multi-threaded version
            @sync for m in agents[:all] 
                try
                    ADMM_subroutine_CfDPool!(m, results, ADMM, EOM, mdict[m], agents, TO, is_risk, global_AF_dict)
                catch e
                    @warn "Error in ADMM CfDPool subroutine for agent $m at iteration $iter: $e"
                    rethrow(e)
                end
            end

            # Imbalances 
            @timeit TO "Compute imbalances" begin
                push!(ADMM["Imbalances"]["EOM"], sum(results["g"][m][end] for m in agents[:eom]) .- EOM["D"]) 
                af_pool = results["AF_CfDPool_factor"][end]  # 3D [jh, jd, jy]
                pool_weighted_supply = sum(results["D_CfDPool"][m][end] .* global_AF_dict[m] for m in agents[:GensCfD] if haskey(results["D_CfDPool"], m))
                pool_weighted_demand = sum(results["D_CfDPool"][m][end] .* af_pool for m in agents[:Cons] if haskey(results["D_CfDPool"], m))
                push!(ADMM["Imbalances"]["CfDPool"], (pool_weighted_supply + pool_weighted_demand))
            end

            # Primal residuals 
            @timeit TO "Compute primal residuals" begin
                push!(ADMM["Residuals"]["Primal"]["EOM"], sqrt(sum(ADMM["Imbalances"]["EOM"][end].^2)))
                push!(ADMM["Residuals"]["Primal"]["CfDPool"], sqrt(sum(ADMM["Imbalances"]["CfDPool"][end].^2)))
            end

            # Dual residuals
            @timeit TO "Compute dual residuals" begin 
                if iter > 2
                    # EOM dual residual
                    push!(ADMM["Residuals"]["Dual"]["EOM"], sqrt(sum(sum((ADMM["ρ"]["EOM"][end]*(
                        (results["g"][m][end] - sum(results["g"][mstar][end] for mstar in agents[:eom])./(EOM["nAgents"]+1)) -
                        (results["g"][m][end-1] - sum(results["g"][mstar][end-1] for mstar in agents[:eom])./(EOM["nAgents"]+1)))
                    ).^2 for m in agents[:eom]))))  

                    # Dual residual Pool (3D weighted consensus on D * AF)
                    profiles_iter = Dict{String,Array{Float64,3}}()
                    profiles_prev = Dict{String,Array{Float64,3}}()
                    for m in agents[:CfD]
                        if m in agents[:GensCfD]
                            profiles_iter[m] = results["D_CfDPool"][m][end]   .* global_AF_dict[m]
                            profiles_prev[m] = results["D_CfDPool"][m][end-1] .* global_AF_dict[m]
                        else
                            profiles_iter[m] = results["D_CfDPool"][m][end]   .* results["AF_CfDPool_factor"][end]
                            profiles_prev[m] = results["D_CfDPool"][m][end-1] .* results["AF_CfDPool_factor"][end-1]
                        end
                    end
                    n_pool = max(length(agents[:CfD]), 1)
                    mean_iter_pool = sum(profiles_iter[m] for m in agents[:CfD]) ./ n_pool
                    mean_prev_pool = sum(profiles_prev[m] for m in agents[:CfD]) ./ n_pool
                    ρ_pool = ADMM["ρ"]["CfDPool"][end]
                    dual_pool_sq = 0.0
                    for m in agents[:CfD]
                        diff = (profiles_iter[m] .- mean_iter_pool) .- (profiles_prev[m] .- mean_prev_pool)
                        dual_pool_sq += sum((ρ_pool .* diff).^2)
                    end
                    push!(ADMM["Residuals"]["Dual"]["CfDPool"], sqrt(dual_pool_sq))
                end
            end
            #Compute pool composition
            @timeit TO "Compute pool composition" begin
                D_pool_iter = Dict{String,Float64}(m => results["D_CfDPool"][m][end] for m in agents[:GensCfD] if haskey(results["D_CfDPool"], m))
                AF_CfDPool_factor = calculate_AF_CfDPool_factor(global_AF_dict, D_pool_iter, agents)
                push!(results["AF_CfDPool_factor"], AF_CfDPool_factor)
            end
            # Price updates 
            @timeit TO "Update prices" begin
                # EOM price
                push!(results["λ"]["EOM"], results["λ"]["EOM"][end] - ADMM["ρ"]["EOM"][end]*ADMM["Imbalances"]["EOM"][end])
                push!(results["λ"]["CfDPool_contract_value"], results["λ"]["CfDPool_contract_value"][end] - ADMM["ρ"]["CfDPool"][end] * 1/1000 * ADMM["Imbalances"]["CfDPool"][end])
                CfDPool_strike_price = calculate_CfDPool_strike_price(
                    results["λ"]["EOM"][end],
                    results["λ"]["CfDPool_contract_value"][end],
                    results["AF_CfDPool_factor"][end],
                    W_matrix,
                    P
                )
                push!(results["λ"]["CfDPool_strike_price"], CfDPool_strike_price)
            end

            _append_admm_eom_diagnostics(iter, ADMM, results, diagnostics_path)

            # Update ρ-values
            @timeit TO "Update ρ" begin
                 update_rho_CfDPool!(ADMM, iter)
            end

            # Progress bar
            @timeit TO "Progress bar" begin
                cfd_primal_residual = abs(ADMM["Residuals"]["Primal"]["CfDPool"][end])
                cfd_dual_residual   = abs(ADMM["Residuals"]["Dual"]["CfDPool"][end])

                set_description(iterations, string(@sprintf(
                    "pE %.2f dE %.2f | pP %.2f dP %.2f | ρE %.1f",
                    ADMM["Residuals"]["Primal"]["EOM"][end],
                    ADMM["Residuals"]["Dual"]["EOM"][end],
                    cfd_primal_residual,
                    cfd_dual_residual,
                    ADMM["ρ"]["EOM"][end]
                )))
            end
            
            # Check convergence: primal and dual satisfy tolerance 
            if ADMM["Residuals"]["Primal"]["EOM"][end] <= ADMM["Tolerance"]["EOM"] && ADMM["Residuals"]["Dual"]["EOM"][end] <= ADMM["Tolerance"]["EOM"] 
                # Aggregate CfD residuals
                cfd_primal_residual = abs(ADMM["Residuals"]["Primal"]["CfDPool"][end])
                cfd_dual_residual   = abs(ADMM["Residuals"]["Dual"]["CfDPool"][end])
                if cfd_primal_residual <= ADMM["Tolerance"]["CfDPool"] && cfd_dual_residual <= ADMM["Tolerance"]["CfDPool"]
                    convergence = 1
                end
            end
            # store number of iterations
            ADMM["n_iter"] = copy(iter)
        end
    end
end

function ADMM_AOPool!(results::Dict, ADMM::Dict, EOM::Dict, mdict::Dict, agents::Dict, data::Dict, TO::TimerOutput, is_risk::Bool; diagnostics_path::Union{String,Nothing}=nothing)
    convergence = 0
    iterations = ProgressBar(1:data["ADMM"]["max_iter"])

    for iter in iterations
        if convergence == 0
            @sync for m in agents[:all]
                try
                    ADMM_subroutine_AOPool!(m, results, ADMM, EOM, mdict[m], agents, TO, is_risk)
                catch e
                    @warn "Error in ADMM AOPool subroutine for agent $m at iteration $iter: $e"
                    rethrow(e)
                end
            end

            @timeit TO "Compute imbalances" begin
                push!(ADMM["Imbalances"]["EOM"], sum(results["g"][m][end] for m in agents[:eom]) .- EOM["D"])
                imb_scalar = sum(results["D_AOPool"][m][end] for m in agents[:AOPool] if haskey(results["D_AOPool"], m))
                push!(ADMM["Imbalances"]["AOPool"], imb_scalar)
            end

            @timeit TO "Compute primal residuals" begin
                push!(ADMM["Residuals"]["Primal"]["EOM"], sqrt(sum(ADMM["Imbalances"]["EOM"][end].^2)))
                push!(ADMM["Residuals"]["Primal"]["AOPool"], abs(ADMM["Imbalances"]["AOPool"][end]))
            end

            @timeit TO "Compute dual residuals" begin
                if iter > 2
                    push!(ADMM["Residuals"]["Dual"]["EOM"], sqrt(sum(sum((ADMM["ρ"]["EOM"][end]*(
                        (results["g"][m][end] - sum(results["g"][mstar][end] for mstar in agents[:eom])./(EOM["nAgents"]+1)) -
                        (results["g"][m][end-1] - sum(results["g"][mstar][end-1] for mstar in agents[:eom])./(EOM["nAgents"]+1)))
                    ).^2 for m in agents[:eom]))))
                    vals_iter = [results["D_AOPool"][m][end] for m in agents[:AOPool]]
                    vals_prev = [results["D_AOPool"][m][end-1] for m in agents[:AOPool]]
                    mean_iter = mean(vals_iter)
                    mean_prev = mean(vals_prev)
                    diffs = (vals_iter .- mean_iter) .- (vals_prev .- mean_prev)
                    ρ_pool = ADMM["ρ"]["AOPool"][end]
                    push!(ADMM["Residuals"]["Dual"]["AOPool"], sqrt(sum((ρ_pool .* diffs) .^ 2)))
                end
            end

            @timeit TO "Update prices" begin
                push!(results["λ"]["EOM"], results["λ"]["EOM"][end] - ADMM["ρ"]["EOM"][end]*ADMM["Imbalances"]["EOM"][end])
                for g in agents[:GensAO]
                    push!(results["AOPool_premium_generators"][g], results["AOPool_premium_generators"][g][end] - ADMM["ρ"]["AOPool"][end] * ADMM["Imbalances"]["AOPool"][end])
                end
                push!(results["AOPool_premium"], aopool_mean_generator_premium(results, agents))
            end

            _append_admm_eom_diagnostics(iter, ADMM, results, diagnostics_path)

            @timeit TO "Update ρ" begin
                 update_rho_AOPool!(ADMM, iter)
            end

            @timeit TO "Progress bar" begin
                ao_pool_primal = abs(ADMM["Residuals"]["Primal"]["AOPool"][end])
                ao_pool_dual   = abs(ADMM["Residuals"]["Dual"]["AOPool"][end])
                set_description(iterations, string(@sprintf(
                    "pE %.2f dE %.2f | Ap %.2f dp %.2f | ρE %.1f",
                    ADMM["Residuals"]["Primal"]["EOM"][end],
                    ADMM["Residuals"]["Dual"]["EOM"][end],
                    ao_pool_primal,
                    ao_pool_dual,
                    ADMM["ρ"]["EOM"][end]
                )))
            end

            if ADMM["Residuals"]["Primal"]["EOM"][end] <= ADMM["Tolerance"]["EOM"] && ADMM["Residuals"]["Dual"]["EOM"][end] <= ADMM["Tolerance"]["EOM"]
                ao_pool_primal = abs(ADMM["Residuals"]["Primal"]["AOPool"][end])
                ao_pool_dual   = abs(ADMM["Residuals"]["Dual"]["AOPool"][end])
                if ao_pool_primal <= ADMM["Tolerance"]["AOPool"] && ao_pool_dual <= ADMM["Tolerance"]["AOPool"]
                    convergence = 1
                end
            end
            ADMM["n_iter"] = copy(iter)
        end
    end
end

function ADMM_AO!(results::Dict, ADMM::Dict, EOM::Dict, mdict::Dict, agents::Dict, data::Dict, TO::TimerOutput, is_risk::Bool, W_matrix; diagnostics_path::Union{String,Nothing}=nothing)
    convergence = 0
    iterations = ProgressBar(1:data["ADMM"]["max_iter"])
    ao_pairs = [(c, g) for c in agents[:Cons], g in agents[:GensAO]]
    
    for iter in iterations
        if convergence == 0
            # Multi-threaded version
            @sync for m in agents[:all] 
                try
                    ADMM_subroutine_AO!(m, results, ADMM, EOM, mdict[m], agents, TO, is_risk)
                catch e
                    @warn "Error in ADMM subroutine for agent $m at iteration $iter: $e"
                    rethrow(e)
                end
            end

            # Imbalances 
            @timeit TO "Compute imbalances" begin
                
                push!(ADMM["Imbalances"]["EOM"], sum(results["g"][m][end] for m in agents[:eom]) .- EOM["D"]) 
                for pair in ao_pairs
                    push!(ADMM["Imbalances"]["AO"][pair], 
                        sum(results["D_AO"][m][pair][end]  for m in agents[:AO] if haskey(results["D_AO"][m], pair))
                    )
                end
            end

            # Primal residuals 
            @timeit TO "Compute primal residuals" begin
                push!(ADMM["Residuals"]["Primal"]["EOM"], sqrt(sum(ADMM["Imbalances"]["EOM"][end].^2)))
                for pair in ao_pairs
                    # Only compute if the imbalance exists
                    if haskey(ADMM["Imbalances"]["AO"], pair)
                        push!(ADMM["Residuals"]["Primal"]["AO"][pair], sqrt(sum(ADMM["Imbalances"]["AO"][pair][end].^2)))
                    end
                end
            end

            # Dual residuals
            @timeit TO "Compute dual residuals" begin 
                if iter > 2
                    # EOM dual residual
                    push!(ADMM["Residuals"]["Dual"]["EOM"], sqrt(sum(sum((ADMM["ρ"]["EOM"][end]*(
                        (results["g"][m][end] - sum(results["g"][mstar][end] for mstar in agents[:eom])./(EOM["nAgents"]+1)) -
                        (results["g"][m][end-1] - sum(results["g"][mstar][end-1] for mstar in agents[:eom])./(EOM["nAgents"]+1)))
                    ).^2 for m in agents[:eom]))))  

                    for pair in ao_pairs
                        reporting_agents = [m for m in agents[:AO] if haskey(results["D_AO"][m], pair)]
                        vals_iter = [results["D_AO"][m][pair][end]   for m in reporting_agents]
                        vals_prev = [results["D_AO"][m][pair][end-1] for m in reporting_agents]
                
                        mean_iter = mean(vals_iter)
                        mean_prev = mean(vals_prev)
                
                        diffs = (vals_iter .- mean_iter) .- (vals_prev .- mean_prev)
                        ρ_val = ADMM["ρ"]["AO"][pair][end]
                
                        push!(ADMM["Residuals"]["Dual"]["AO"][pair], sqrt(sum((ρ_val .* diffs).^2)))
                    end
                end
            end

            # Price updates 
            @timeit TO "Update prices" begin
                λ_avg = calculate_avg_EOM_price(results["λ"]["EOM"][end], W_matrix)
                push!(results["λ"]["EOMaveragedforAO"], λ_avg)
                # EOM price
                push!(results["λ"]["EOM"], results["λ"]["EOM"][end] - ADMM["ρ"]["EOM"][end]*ADMM["Imbalances"]["EOM"][end])

                # AO premium (dual): premium - ρ*imbalance. Clamp to ≥ 0 so consumer always pays a non-negative premium.
                for pair in ao_pairs
                    if haskey(ADMM["Imbalances"]["AO"], pair)
                        #new_AO_premium = max(0.0, results["AO_premium"][pair][end] - ADMM["ρ"]["AO"][pair][end] * ADMM["Imbalances"]["AO"][pair][end])
                        push!(results["AO_premium"][pair], results["AO_premium"][pair][end] - ADMM["ρ"]["AO"][pair][end] * ADMM["Imbalances"]["AO"][pair][end])
                    end
                end
            end

            _append_admm_eom_diagnostics(iter, ADMM, results, diagnostics_path)

            # Update ρ-values
            @timeit TO "Update ρ" begin
                 update_rho_AO!(ADMM, iter)
            end

            # Progress bar
            @timeit TO "Progress bar" begin
                # Aggregate AO residuals across pairs (L2 over pairs)
                ao_primal_residual = sqrt(sum((ADMM["Residuals"]["Primal"]["AO"][pair][end])^2 for pair in keys(ADMM["Residuals"]["Primal"]["AO"])))
                ao_dual_residual   = sqrt(sum((ADMM["Residuals"]["Dual"]["AO"][pair][end])^2   for pair in keys(ADMM["Residuals"]["Dual"]["AO"])))

                set_description(iterations, string(@sprintf(
                    "pE %.2f dE %.2f | Ao %.2f do %.2f | ρE %.1f",
                    ADMM["Residuals"]["Primal"]["EOM"][end],
                    ADMM["Residuals"]["Dual"]["EOM"][end],
                    ao_primal_residual,
                    ao_dual_residual,
                    ADMM["ρ"]["EOM"][end]
                )))
            end
            
            

            # Check convergence: primal and dual satisfy tolerance 
            if ADMM["Residuals"]["Primal"]["EOM"][end] <= ADMM["Tolerance"]["EOM"] && ADMM["Residuals"]["Dual"]["EOM"][end] <= ADMM["Tolerance"]["EOM"] 
                # Aggregate AO residuals
                ao_primal_residual = sqrt(sum((ADMM["Residuals"]["Primal"]["AO"][pair][end])^2 for pair in keys(ADMM["Residuals"]["Primal"]["AO"])))
                ao_dual_residual   = sqrt(sum((ADMM["Residuals"]["Dual"]["AO"][pair][end])^2   for pair in keys(ADMM["Residuals"]["Dual"]["AO"])))
                if ao_primal_residual <= ADMM["Tolerance"]["AO"] && ao_dual_residual <= ADMM["Tolerance"]["AO"]
                    convergence = 1
                end
            end


            # store number of iterations
            ADMM["n_iter"] = copy(iter)
        end
    end
end


function ADMM_CfD_AO!(results::Dict, ADMM::Dict, EOM::Dict, mdict::Dict, agents::Dict, data::Dict, TO::TimerOutput, is_risk::Bool; diagnostics_path::Union{String,Nothing}=nothing)
    convergence = 0
    iterations = ProgressBar(1:data["ADMM"]["max_iter"])
    cfd_pairs = [(c, g) for c in agents[:Cons], g in agents[:GensCfD]]
    ao_pairs = [(c, g) for c in agents[:Cons], g in agents[:GensAO]]
    
    for iter in iterations
        if convergence == 0
            # Multi-threaded version
            @sync for m in agents[:all] 
                try
                    ADMM_subroutine_CfD_AO!(m, results, ADMM, EOM, mdict[m], agents, TO, is_risk)
                catch e
                    @warn "Error in ADMM subroutine for agent $m at iteration $iter: $e"
                    rethrow(e)
                end
            end

            # Imbalances 
            @timeit TO "Compute imbalances" begin
                
                push!(ADMM["Imbalances"]["EOM"], sum(results["g"][m][end] for m in agents[:eom]) .- EOM["D"]) 
                for pair in cfd_pairs
                    push!(ADMM["Imbalances"]["CfD"][pair], 
                        sum(results["D_CfD"][m][pair][end]  for m in agents[:CfD] if haskey(results["D_CfD"][m], pair))
                    )
                end
                for pair in ao_pairs
                    if haskey(ADMM["Imbalances"]["AO"], pair)
                        push!(ADMM["Imbalances"]["AO"][pair], sum(results["D_AO"][m][pair][end] for m in agents[:AO] if haskey(results["D_AO"][m], pair)))
                    end
                end
            end

            # Primal residuals 
            @timeit TO "Compute primal residuals" begin
                push!(ADMM["Residuals"]["Primal"]["EOM"], sqrt(sum(ADMM["Imbalances"]["EOM"][end].^2)))
                for pair in cfd_pairs
                    if haskey(ADMM["Imbalances"]["CfD"], pair)
                        push!(ADMM["Residuals"]["Primal"]["CfD"][pair], sqrt(sum(ADMM["Imbalances"]["CfD"][pair][end].^2)))
                    end
                end
                for pair in ao_pairs
                    if haskey(ADMM["Imbalances"]["AO"], pair)
                        push!(ADMM["Residuals"]["Primal"]["AO"][pair], sqrt(sum(ADMM["Imbalances"]["AO"][pair][end].^2)))
                    end
                end
            end

            # Dual residuals
            @timeit TO "Compute dual residuals" begin 
                if iter > 2
                    # EOM dual residual
                    push!(ADMM["Residuals"]["Dual"]["EOM"], sqrt(sum(sum((ADMM["ρ"]["EOM"][end]*(
                        (results["g"][m][end] - sum(results["g"][mstar][end] for mstar in agents[:eom])./(EOM["nAgents"]+1)) -
                        (results["g"][m][end-1] - sum(results["g"][mstar][end-1] for mstar in agents[:eom])./(EOM["nAgents"]+1)))
                    ).^2 for m in agents[:eom]))))  

                    for pair in cfd_pairs
                        reporting_agents = [m for m in agents[:CfD] if haskey(results["D_CfD"][m], pair)]
                        vals_iter = [results["D_CfD"][m][pair][end]   for m in reporting_agents]
                        vals_prev = [results["D_CfD"][m][pair][end-1] for m in reporting_agents]

                        mean_iter = mean(vals_iter)
                        mean_prev = mean(vals_prev)

                        diffs = (vals_iter .- mean_iter) .- (vals_prev .- mean_prev)
                        ρ_val = ADMM["ρ"]["CfD"][pair][end]

                        push!(ADMM["Residuals"]["Dual"]["CfD"][pair], sqrt(sum((ρ_val .* diffs).^2)))
                    end
                    for pair in ao_pairs
                        if haskey(ADMM["Imbalances"]["AO"], pair)
                            reporting_agents = [m for m in agents[:AO] if haskey(results["D_AO"][m], pair)]
                            vals_iter = [results["D_AO"][m][pair][end] for m in reporting_agents]
                            vals_prev = [results["D_AO"][m][pair][end-1] for m in reporting_agents]
                            mean_iter = mean(vals_iter)
                            mean_prev = mean(vals_prev)
                            diffs = (vals_iter .- mean_iter) .- (vals_prev .- mean_prev)
                            ρ_val = ADMM["ρ"]["AO"][pair][end]
                            push!(ADMM["Residuals"]["Dual"]["AO"][pair], sqrt(sum((ρ_val .* diffs).^2)))
                        end
                    end
                end
            end

            # Price updates 
            @timeit TO "Update prices" begin
                # EOM price
                push!(results["λ"]["EOM"], results["λ"]["EOM"][end] - ADMM["ρ"]["EOM"][end]/100*ADMM["Imbalances"]["EOM"][end])
                for pair in cfd_pairs
                    if haskey(ADMM["Imbalances"]["CfD"], pair)
                        push!(results["λ"]["CfD_contract_value"][pair], results["λ"]["CfD_contract_value"][pair][end] - ADMM["ρ"]["CfD"][pair][end]/100*ADMM["Imbalances"]["CfD"][pair][end])
                    end
                end
                for pair in ao_pairs
                    if haskey(ADMM["Imbalances"]["AO"], pair)
                        new_AO_premium = max(0.0, results["AO_premium"][pair][end] - ADMM["ρ"]["AO"][pair][end] * ADMM["Imbalances"]["AO"][pair][end])
                        push!(results["AO_premium"][pair], new_AO_premium)
                    end
                end
            end

            _append_admm_eom_diagnostics(iter, ADMM, results, diagnostics_path)

            # Update ρ-values
            @timeit TO "Update ρ" begin
                 update_rho_CfD_AO!(ADMM, iter)
            end

            # Progress bar
            @timeit TO "Progress bar" begin
                cfd_primal_residual = length(ADMM["Residuals"]["Primal"]["CfD"]) > 0 ? sqrt(sum((ADMM["Residuals"]["Primal"]["CfD"][pair][end])^2 for pair in keys(ADMM["Residuals"]["Primal"]["CfD"]))) : 0.0
                cfd_dual_residual   = length(ADMM["Residuals"]["Dual"]["CfD"]) > 0 ? sqrt(sum((ADMM["Residuals"]["Dual"]["CfD"][pair][end])^2   for pair in keys(ADMM["Residuals"]["Dual"]["CfD"]))) : 0.0
                ao_primal_residual = length(ADMM["Residuals"]["Primal"]["AO"]) > 0 ? sqrt(sum((ADMM["Residuals"]["Primal"]["AO"][pair][end])^2 for pair in keys(ADMM["Residuals"]["Primal"]["AO"]))) : 0.0
                ao_dual_residual   = length(ADMM["Residuals"]["Dual"]["AO"]) > 0 ? sqrt(sum((ADMM["Residuals"]["Dual"]["AO"][pair][end])^2   for pair in keys(ADMM["Residuals"]["Dual"]["AO"]))) : 0.0

                set_description(iterations, string(@sprintf(
                    "pE %.2f dE %.2f | pC %.2f dC %.2f | Ao %.2f do %.2f",
                    ADMM["Residuals"]["Primal"]["EOM"][end],
                    ADMM["Residuals"]["Dual"]["EOM"][end],
                    cfd_primal_residual,
                    cfd_dual_residual,
                    ao_primal_residual,
                    ao_dual_residual
                )))
            end
            
            

            # Check convergence: primal and dual satisfy tolerance 
            if ADMM["Residuals"]["Primal"]["EOM"][end] <= ADMM["Tolerance"]["EOM"] && ADMM["Residuals"]["Dual"]["EOM"][end] <= ADMM["Tolerance"]["EOM"] 
                cfd_pr_agg = sqrt(sum((ADMM["Residuals"]["Primal"]["CfD"][pair][end])^2 for pair in keys(ADMM["Residuals"]["Primal"]["CfD"])))
                cfd_du_agg = sqrt(sum((ADMM["Residuals"]["Dual"]["CfD"][pair][end])^2   for pair in keys(ADMM["Residuals"]["Dual"]["CfD"])))
                ao_pr_agg = sqrt(sum((ADMM["Residuals"]["Primal"]["AO"][pair][end])^2 for pair in keys(ADMM["Residuals"]["Primal"]["AO"])))
                ao_du_agg = sqrt(sum((ADMM["Residuals"]["Dual"]["AO"][pair][end])^2   for pair in keys(ADMM["Residuals"]["Dual"]["AO"])))
                if cfd_pr_agg <= ADMM["Tolerance"]["CfD"] && cfd_du_agg <= ADMM["Tolerance"]["CfD"] &&
                   ao_pr_agg <= ADMM["Tolerance"]["AO"] && ao_du_agg <= ADMM["Tolerance"]["AO"]
                    convergence = 1
                end
            end


            # store number of iterations
            ADMM["n_iter"] = copy(iter)
        end
    end
end

"""CfD pool (CfDPool) coupled with bilateral AO on the same EOM clearing."""
function ADMM_CfDPool_AO!(results::Dict, ADMM::Dict, EOM::Dict, mdict::Dict, agents::Dict, data::Dict, TO::TimerOutput, is_risk::Bool; diagnostics_path::Union{String,Nothing}=nothing)
    convergence = 0
    iterations = ProgressBar(1:data["ADMM"]["max_iter"])
    sample_agent = first(agents[:all])
    W_matrix = mdict[sample_agent].ext[:parameters][:W]
    P = mdict[sample_agent].ext[:parameters][:P]
    global_AF_dict = Dict{String,Array{Float64,3}}(
        g => Array(mdict[g].ext[:timeseries][:AF]) for g in agents[:GensCfD]
    )
    ao_pairs = [(c, g) for c in agents[:Cons], g in agents[:GensAO]]

    for iter in iterations
        if convergence == 0
            @sync for m in agents[:all]
                try
                    ADMM_subroutine_CfDPool_AO!(m, results, ADMM, EOM, mdict[m], agents, TO, is_risk, global_AF_dict)
                catch e
                    @warn "Error in ADMM CfDPool+AO subroutine for agent $m at iteration $iter: $e"
                    rethrow(e)
                end
            end

            @timeit TO "Compute imbalances" begin
                push!(ADMM["Imbalances"]["EOM"], sum(results["g"][m][end] for m in agents[:eom]) .- EOM["D"])
                af_pool = results["AF_CfDPool_factor"][end]
                pool_weighted_supply = sum(results["D_CfDPool"][m][end] .* global_AF_dict[m] for m in agents[:GensCfD] if haskey(results["D_CfDPool"], m))
                pool_weighted_demand = sum(results["D_CfDPool"][m][end] .* af_pool for m in agents[:Cons] if haskey(results["D_CfDPool"], m))
                push!(ADMM["Imbalances"]["CfDPool"], (pool_weighted_supply + pool_weighted_demand))
                for pair in ao_pairs
                    if haskey(ADMM["Imbalances"]["AO"], pair)
                        push!(ADMM["Imbalances"]["AO"][pair], sum(results["D_AO"][m][pair][end] for m in agents[:AO] if haskey(results["D_AO"][m], pair)))
                    end
                end
            end

            @timeit TO "Compute primal residuals" begin
                push!(ADMM["Residuals"]["Primal"]["EOM"], sqrt(sum(ADMM["Imbalances"]["EOM"][end].^2)))
                push!(ADMM["Residuals"]["Primal"]["CfDPool"], sqrt(sum(ADMM["Imbalances"]["CfDPool"][end].^2)))
                for pair in ao_pairs
                    if haskey(ADMM["Imbalances"]["AO"], pair)
                        push!(ADMM["Residuals"]["Primal"]["AO"][pair], sqrt(sum(ADMM["Imbalances"]["AO"][pair][end].^2)))
                    end
                end
            end

            @timeit TO "Compute dual residuals" begin
                if iter > 2
                    push!(ADMM["Residuals"]["Dual"]["EOM"], sqrt(sum(sum((ADMM["ρ"]["EOM"][end]*(
                        (results["g"][m][end] - sum(results["g"][mstar][end] for mstar in agents[:eom])./(EOM["nAgents"]+1)) -
                        (results["g"][m][end-1] - sum(results["g"][mstar][end-1] for mstar in agents[:eom])./(EOM["nAgents"]+1)))
                    ).^2 for m in agents[:eom]))))
                    profiles_iter = Dict{String,Array{Float64,3}}()
                    profiles_prev = Dict{String,Array{Float64,3}}()
                    for m in agents[:CfD]
                        if m in agents[:GensCfD]
                            profiles_iter[m] = results["D_CfDPool"][m][end]   .* global_AF_dict[m]
                            profiles_prev[m] = results["D_CfDPool"][m][end-1] .* global_AF_dict[m]
                        else
                            profiles_iter[m] = results["D_CfDPool"][m][end]   .* results["AF_CfDPool_factor"][end]
                            profiles_prev[m] = results["D_CfDPool"][m][end-1] .* results["AF_CfDPool_factor"][end-1]
                        end
                    end
                    n_pool = max(length(agents[:CfD]), 1)
                    mean_iter_pool = sum(profiles_iter[m] for m in agents[:CfD]) ./ n_pool
                    mean_prev_pool = sum(profiles_prev[m] for m in agents[:CfD]) ./ n_pool
                    ρ_pool = ADMM["ρ"]["CfDPool"][end]
                    dual_pool_sq = 0.0
                    for m in agents[:CfD]
                        diff = (profiles_iter[m] .- mean_iter_pool) .- (profiles_prev[m] .- mean_prev_pool)
                        dual_pool_sq += sum((ρ_pool .* diff).^2)
                    end
                    push!(ADMM["Residuals"]["Dual"]["CfDPool"], sqrt(dual_pool_sq))
                    for pair in ao_pairs
                        if haskey(ADMM["Imbalances"]["AO"], pair)
                            reporting_agents = [m for m in agents[:AO] if haskey(results["D_AO"][m], pair)]
                            vals_iter = [results["D_AO"][m][pair][end] for m in reporting_agents]
                            vals_prev = [results["D_AO"][m][pair][end-1] for m in reporting_agents]
                            mean_iter = mean(vals_iter)
                            mean_prev = mean(vals_prev)
                            diffs = (vals_iter .- mean_iter) .- (vals_prev .- mean_prev)
                            ρ_val = ADMM["ρ"]["AO"][pair][end]
                            push!(ADMM["Residuals"]["Dual"]["AO"][pair], sqrt(sum((ρ_val .* diffs).^2)))
                        end
                    end
                end
            end

            @timeit TO "Compute pool composition" begin
                D_pool_iter = Dict{String,Float64}(m => results["D_CfDPool"][m][end] for m in agents[:GensCfD] if haskey(results["D_CfDPool"], m))
                AF_CfDPool_factor = calculate_AF_CfDPool_factor(global_AF_dict, D_pool_iter, agents)
                push!(results["AF_CfDPool_factor"], AF_CfDPool_factor)
            end

            @timeit TO "Update prices" begin
                push!(results["λ"]["EOM"], results["λ"]["EOM"][end] - ADMM["ρ"]["EOM"][end]*ADMM["Imbalances"]["EOM"][end])
                push!(results["λ"]["CfDPool_contract_value"], results["λ"]["CfDPool_contract_value"][end] - ADMM["ρ"]["CfDPool"][end] * 1/1000 * ADMM["Imbalances"]["CfDPool"][end])
                CfDPool_strike_price = calculate_CfDPool_strike_price(
                    results["λ"]["EOM"][end],
                    results["λ"]["CfDPool_contract_value"][end],
                    results["AF_CfDPool_factor"][end],
                    W_matrix,
                    P
                )
                push!(results["λ"]["CfDPool_strike_price"], CfDPool_strike_price)
                λ_avg = calculate_avg_EOM_price(results["λ"]["EOM"][end], W_matrix)
                push!(results["λ"]["EOMaveragedforAO"], λ_avg)
                for pair in ao_pairs
                    if haskey(ADMM["Imbalances"]["AO"], pair)
                        push!(results["AO_premium"][pair], results["AO_premium"][pair][end] - ADMM["ρ"]["AO"][pair][end] * ADMM["Imbalances"]["AO"][pair][end])
                    end
                end
            end

            _append_admm_eom_diagnostics(iter, ADMM, results, diagnostics_path)

            @timeit TO "Update ρ" begin
                update_rho_CfDPool_AO!(ADMM, iter)
            end

            @timeit TO "Progress bar" begin
                cfd_primal_residual = abs(ADMM["Residuals"]["Primal"]["CfDPool"][end])
                cfd_dual_residual   = abs(ADMM["Residuals"]["Dual"]["CfDPool"][end])
                ao_primal_residual = sqrt(sum((ADMM["Residuals"]["Primal"]["AO"][p][end])^2 for p in keys(ADMM["Residuals"]["Primal"]["AO"])))
                ao_dual_residual   = sqrt(sum((ADMM["Residuals"]["Dual"]["AO"][p][end])^2 for p in keys(ADMM["Residuals"]["Dual"]["AO"])))
                set_description(iterations, string(@sprintf(
                    "pE %.2f dE %.2f | pP %.2f dP %.2f | Ao %.2f do %.2f",
                    ADMM["Residuals"]["Primal"]["EOM"][end],
                    ADMM["Residuals"]["Dual"]["EOM"][end],
                    cfd_primal_residual,
                    cfd_dual_residual,
                    ao_primal_residual,
                    ao_dual_residual
                )))
            end

            if ADMM["Residuals"]["Primal"]["EOM"][end] <= ADMM["Tolerance"]["EOM"] && ADMM["Residuals"]["Dual"]["EOM"][end] <= ADMM["Tolerance"]["EOM"]
                cfd_primal_residual = abs(ADMM["Residuals"]["Primal"]["CfDPool"][end])
                cfd_dual_residual   = abs(ADMM["Residuals"]["Dual"]["CfDPool"][end])
                ao_primal_residual = sqrt(sum((ADMM["Residuals"]["Primal"]["AO"][p][end])^2 for p in keys(ADMM["Residuals"]["Primal"]["AO"])))
                ao_dual_residual   = sqrt(sum((ADMM["Residuals"]["Dual"]["AO"][p][end])^2 for p in keys(ADMM["Residuals"]["Dual"]["AO"])))
                if cfd_primal_residual <= ADMM["Tolerance"]["CfDPool"] && cfd_dual_residual <= ADMM["Tolerance"]["CfDPool"] &&
                   ao_primal_residual <= ADMM["Tolerance"]["AO"] && ao_dual_residual <= ADMM["Tolerance"]["AO"]
                    convergence = 1
                end
            end
            ADMM["n_iter"] = copy(iter)
        end
    end
end

function ADMM_CfD_AOPool!(results::Dict, ADMM::Dict, EOM::Dict, mdict::Dict, agents::Dict, data::Dict, TO::TimerOutput, is_risk::Bool; diagnostics_path::Union{String,Nothing}=nothing)
    convergence = 0
    iterations = ProgressBar(1:data["ADMM"]["max_iter"])
    sample_agent = first(agents[:all])
    W_matrix = mdict[sample_agent].ext[:parameters][:W]
    P = mdict[sample_agent].ext[:parameters][:P]
    global_AF_dict_cfd = Dict{String,Array{Float64,3}}(
        g => Array(mdict[g].ext[:timeseries][:AF]) for g in agents[:GensCfD]
    )
    cfd_pairs = [(c, g) for c in agents[:Cons], g in agents[:GensCfD]]

    for iter in iterations
        if convergence == 0
            @sync for m in agents[:all]
                try
                    ADMM_subroutine_CfD_AOPool!(m, results, ADMM, EOM, mdict[m], agents, TO, is_risk)
                catch e
                    @warn "Error in ADMM CfD+AOPool subroutine for agent $m at iteration $iter: $e"
                    rethrow(e)
                end
            end

            @timeit TO "Compute imbalances" begin
                push!(ADMM["Imbalances"]["EOM"], sum(results["g"][m][end] for m in agents[:eom]) .- EOM["D"])
                for pair in cfd_pairs
                    push!(ADMM["Imbalances"]["CfD"][pair],
                        sum(results["D_CfD"][m][pair][end] for m in agents[:CfD] if haskey(results["D_CfD"][m], pair))
                    )
                end
                imb_ao_scalar = sum(results["D_AOPool"][m][end] for m in agents[:AOPool] if haskey(results["D_AOPool"], m))
                push!(ADMM["Imbalances"]["AOPool"], imb_ao_scalar)
            end

            @timeit TO "Compute primal residuals" begin
                push!(ADMM["Residuals"]["Primal"]["EOM"], sqrt(sum(ADMM["Imbalances"]["EOM"][end].^2)))
                for pair in cfd_pairs
                    if haskey(ADMM["Imbalances"]["CfD"], pair)
                        push!(ADMM["Residuals"]["Primal"]["CfD"][pair], sqrt(sum(ADMM["Imbalances"]["CfD"][pair][end].^2)))
                    end
                end
                push!(ADMM["Residuals"]["Primal"]["AOPool"], abs(ADMM["Imbalances"]["AOPool"][end]))
            end

            @timeit TO "Compute dual residuals" begin
                if iter > 2
                    push!(ADMM["Residuals"]["Dual"]["EOM"], sqrt(sum(sum((ADMM["ρ"]["EOM"][end]*(
                        (results["g"][m][end] - sum(results["g"][mstar][end] for mstar in agents[:eom])./(EOM["nAgents"]+1)) -
                        (results["g"][m][end-1] - sum(results["g"][mstar][end-1] for mstar in agents[:eom])./(EOM["nAgents"]+1)))
                    ).^2 for m in agents[:eom]))))
                    for pair in cfd_pairs
                        reporting_agents = [m for m in agents[:CfD] if haskey(results["D_CfD"][m], pair)]
                        vals_iter = [results["D_CfD"][m][pair][end] for m in reporting_agents]
                        vals_prev = [results["D_CfD"][m][pair][end-1] for m in reporting_agents]
                        mean_iter = mean(vals_iter)
                        mean_prev = mean(vals_prev)
                        diffs = (vals_iter .- mean_iter) .- (vals_prev .- mean_prev)
                        ρ_val = ADMM["ρ"]["CfD"][pair][end]
                        push!(ADMM["Residuals"]["Dual"]["CfD"][pair], sqrt(sum((ρ_val .* diffs).^2)))
                    end
                    vals_ao = [results["D_AOPool"][m][end] for m in agents[:AOPool]]
                    vals_ao_p = [results["D_AOPool"][m][end-1] for m in agents[:AOPool]]
                    mni, mnp = mean(vals_ao), mean(vals_ao_p)
                    diffs_ao = (vals_ao .- mni) .- (vals_ao_p .- mnp)
                    ρ_pool = ADMM["ρ"]["AOPool"][end]
                    push!(ADMM["Residuals"]["Dual"]["AOPool"], sqrt(sum((ρ_pool .* diffs_ao) .^ 2)))
                end
            end

            @timeit TO "Update prices" begin
                push!(results["λ"]["EOM"], results["λ"]["EOM"][end] - ADMM["ρ"]["EOM"][end]*ADMM["Imbalances"]["EOM"][end])
                for pair in cfd_pairs
                    if haskey(ADMM["Imbalances"]["CfD"], pair)
                        push!(results["λ"]["CfD_contract_value"][pair], results["λ"]["CfD_contract_value"][pair][end] - ADMM["ρ"]["CfD"][pair][end] * ADMM["Imbalances"]["CfD"][pair][end])
                    end
                end
                contract_value_iter = Dict{Tuple{String,String},Float64}(
                    pair => results["λ"]["CfD_contract_value"][pair][end] for pair in cfd_pairs
                )
                strike_dict = calculate_CfD_strike_price(
                    results["λ"]["EOM"][end],
                    contract_value_iter,
                    global_AF_dict_cfd,
                    cfd_pairs,
                    W_matrix,
                    P
                )
                for pair in cfd_pairs
                    push!(results["λ"]["CfD_strike_price"][pair], strike_dict[pair])
                end
                imb_s = ADMM["Imbalances"]["AOPool"][end]
                ρp = ADMM["ρ"]["AOPool"][end]
                for g in agents[:GensAO]
                    push!(results["AOPool_premium_generators"][g], results["AOPool_premium_generators"][g][end] - ρp * imb_s)
                end
                push!(results["AOPool_premium"], aopool_mean_generator_premium(results, agents))
            end

            _append_admm_eom_diagnostics(iter, ADMM, results, diagnostics_path)

            @timeit TO "Update ρ" begin
                update_rho_CfD_AOPool!(ADMM, iter)
            end

            @timeit TO "Progress bar" begin
                cfd_primal_residual = sqrt(sum((ADMM["Residuals"]["Primal"]["CfD"][pair][end])^2 for pair in keys(ADMM["Residuals"]["Primal"]["CfD"])))
                cfd_dual_residual = sqrt(sum((ADMM["Residuals"]["Dual"]["CfD"][pair][end])^2 for pair in keys(ADMM["Residuals"]["Dual"]["CfD"])))
                ao_pool_primal = abs(ADMM["Residuals"]["Primal"]["AOPool"][end])
                ao_pool_dual = abs(ADMM["Residuals"]["Dual"]["AOPool"][end])
                set_description(iterations, string(@sprintf(
                    "pE %.2f dE %.2f | pC %.2f dC %.2f | Ap %.2f dp %.2f",
                    ADMM["Residuals"]["Primal"]["EOM"][end],
                    ADMM["Residuals"]["Dual"]["EOM"][end],
                    cfd_primal_residual,
                    cfd_dual_residual,
                    ao_pool_primal,
                    ao_pool_dual
                )))
            end

            if ADMM["Residuals"]["Primal"]["EOM"][end] <= ADMM["Tolerance"]["EOM"] && ADMM["Residuals"]["Dual"]["EOM"][end] <= ADMM["Tolerance"]["EOM"]
                cfd_primal_residual = sqrt(sum((ADMM["Residuals"]["Primal"]["CfD"][pair][end])^2 for pair in keys(ADMM["Residuals"]["Primal"]["CfD"])))
                cfd_dual_residual = sqrt(sum((ADMM["Residuals"]["Dual"]["CfD"][pair][end])^2 for pair in keys(ADMM["Residuals"]["Dual"]["CfD"])))
                ao_pool_primal = abs(ADMM["Residuals"]["Primal"]["AOPool"][end])
                ao_pool_dual = abs(ADMM["Residuals"]["Dual"]["AOPool"][end])
                if cfd_primal_residual <= ADMM["Tolerance"]["CfD"] && cfd_dual_residual <= ADMM["Tolerance"]["CfD"] &&
                   ao_pool_primal <= ADMM["Tolerance"]["AOPool"] && ao_pool_dual <= ADMM["Tolerance"]["AOPool"]
                    convergence = 1
                end
            end
            ADMM["n_iter"] = copy(iter)
        end
    end
end

function ADMM_CfDPool_AOPool!(results::Dict, ADMM::Dict, EOM::Dict, mdict::Dict, agents::Dict, data::Dict, TO::TimerOutput, is_risk::Bool; diagnostics_path::Union{String,Nothing}=nothing)
    convergence = 0
    iterations = ProgressBar(1:data["ADMM"]["max_iter"])
    sample_agent = first(agents[:all])
    W_matrix = mdict[sample_agent].ext[:parameters][:W]
    P = mdict[sample_agent].ext[:parameters][:P]
    global_AF_dict = Dict{String,Array{Float64,3}}(
        g => Array(mdict[g].ext[:timeseries][:AF]) for g in agents[:GensCfD]
    )

    for iter in iterations
        if convergence == 0
            @sync for m in agents[:all]
                try
                    ADMM_subroutine_CfDPool_AOPool!(m, results, ADMM, EOM, mdict[m], agents, TO, is_risk, global_AF_dict)
                catch e
                    @warn "Error in ADMM CfDPool+AOPool subroutine for agent $m at iteration $iter: $e"
                    rethrow(e)
                end
            end

            @timeit TO "Compute imbalances" begin
                push!(ADMM["Imbalances"]["EOM"], sum(results["g"][m][end] for m in agents[:eom]) .- EOM["D"])
                af_cfd = results["AF_CfDPool_factor"][end]
                pool_cfd_supply = sum(results["D_CfDPool"][m][end] .* global_AF_dict[m] for m in agents[:GensCfD] if haskey(results["D_CfDPool"], m))
                pool_cfd_demand = sum(results["D_CfDPool"][m][end] .* af_cfd for m in agents[:Cons] if haskey(results["D_CfDPool"], m))
                push!(ADMM["Imbalances"]["CfDPool"], (pool_cfd_supply + pool_cfd_demand))
                imb_ao_scalar = sum(results["D_AOPool"][m][end] for m in agents[:AOPool] if haskey(results["D_AOPool"], m))
                push!(ADMM["Imbalances"]["AOPool"], imb_ao_scalar)
            end

            @timeit TO "Compute primal residuals" begin
                push!(ADMM["Residuals"]["Primal"]["EOM"], sqrt(sum(ADMM["Imbalances"]["EOM"][end].^2)))
                push!(ADMM["Residuals"]["Primal"]["CfDPool"], sqrt(sum(ADMM["Imbalances"]["CfDPool"][end].^2)))
                push!(ADMM["Residuals"]["Primal"]["AOPool"], abs(ADMM["Imbalances"]["AOPool"][end]))
            end

            @timeit TO "Compute dual residuals" begin
                if iter > 2
                    push!(ADMM["Residuals"]["Dual"]["EOM"], sqrt(sum(sum((ADMM["ρ"]["EOM"][end]*(
                        (results["g"][m][end] - sum(results["g"][mstar][end] for mstar in agents[:eom])./(EOM["nAgents"]+1)) -
                        (results["g"][m][end-1] - sum(results["g"][mstar][end-1] for mstar in agents[:eom])./(EOM["nAgents"]+1)))
                    ).^2 for m in agents[:eom]))))
                    profiles_cfd_iter = Dict{String,Array{Float64,3}}()
                    profiles_cfd_prev = Dict{String,Array{Float64,3}}()
                    for m in agents[:CfD]
                        if m in agents[:GensCfD]
                            profiles_cfd_iter[m] = results["D_CfDPool"][m][end] .* global_AF_dict[m]
                            profiles_cfd_prev[m] = results["D_CfDPool"][m][end-1] .* global_AF_dict[m]
                        else
                            profiles_cfd_iter[m] = results["D_CfDPool"][m][end] .* results["AF_CfDPool_factor"][end]
                            profiles_cfd_prev[m] = results["D_CfDPool"][m][end-1] .* results["AF_CfDPool_factor"][end-1]
                        end
                    end
                    n_cfd = max(length(agents[:CfD]), 1)
                    mean_cfd_i = sum(profiles_cfd_iter[m] for m in agents[:CfD]) ./ n_cfd
                    mean_cfd_p = sum(profiles_cfd_prev[m] for m in agents[:CfD]) ./ n_cfd
                    ρ_cfd = ADMM["ρ"]["CfDPool"][end]
                    dual_cfd_sq = 0.0
                    for m in agents[:CfD]
                        diff = (profiles_cfd_iter[m] .- mean_cfd_i) .- (profiles_cfd_prev[m] .- mean_cfd_p)
                        dual_cfd_sq += sum((ρ_cfd .* diff).^2)
                    end
                    push!(ADMM["Residuals"]["Dual"]["CfDPool"], sqrt(dual_cfd_sq))
                    vals_ao = [results["D_AOPool"][m][end] for m in agents[:AOPool]]
                    vals_ao_p = [results["D_AOPool"][m][end-1] for m in agents[:AOPool]]
                    mni, mnp = mean(vals_ao), mean(vals_ao_p)
                    diffs_ao = (vals_ao .- mni) .- (vals_ao_p .- mnp)
                    ρ_ao = ADMM["ρ"]["AOPool"][end]
                    push!(ADMM["Residuals"]["Dual"]["AOPool"], sqrt(sum((ρ_ao .* diffs_ao) .^ 2)))
                end
            end

            @timeit TO "Compute pool composition" begin
                D_cfd_iter = Dict{String,Float64}(m => results["D_CfDPool"][m][end] for m in agents[:GensCfD] if haskey(results["D_CfDPool"], m))
                push!(results["AF_CfDPool_factor"], calculate_AF_CfDPool_factor(global_AF_dict, D_cfd_iter, agents))
            end

            @timeit TO "Update prices" begin
                push!(results["λ"]["EOM"], results["λ"]["EOM"][end] - ADMM["ρ"]["EOM"][end]*ADMM["Imbalances"]["EOM"][end])
                push!(results["λ"]["CfDPool_contract_value"], results["λ"]["CfDPool_contract_value"][end] - ADMM["ρ"]["CfDPool"][end] * 1/1000 * ADMM["Imbalances"]["CfDPool"][end])
                push!(results["λ"]["CfDPool_strike_price"], calculate_CfDPool_strike_price(
                    results["λ"]["EOM"][end],
                    results["λ"]["CfDPool_contract_value"][end],
                    results["AF_CfDPool_factor"][end],
                    W_matrix,
                    P
                ))
                imb_s = ADMM["Imbalances"]["AOPool"][end]
                ρp = ADMM["ρ"]["AOPool"][end]
                for g in agents[:GensAO]
                    push!(results["AOPool_premium_generators"][g], results["AOPool_premium_generators"][g][end] - ρp * imb_s)
                end
                push!(results["AOPool_premium"], aopool_mean_generator_premium(results, agents))
            end

            _append_admm_eom_diagnostics(iter, ADMM, results, diagnostics_path)

            @timeit TO "Update ρ" begin
                update_rho_CfDPool_AOPool!(ADMM, iter)
            end

            @timeit TO "Progress bar" begin
                cfd_primal = abs(ADMM["Residuals"]["Primal"]["CfDPool"][end])
                cfd_dual = abs(ADMM["Residuals"]["Dual"]["CfDPool"][end])
                ao_primal = abs(ADMM["Residuals"]["Primal"]["AOPool"][end])
                ao_dual = abs(ADMM["Residuals"]["Dual"]["AOPool"][end])
                set_description(iterations, string(@sprintf(
                    "pE %.2f dE %.2f | pP %.2f dP %.2f | Ap %.2f dp %.2f",
                    ADMM["Residuals"]["Primal"]["EOM"][end],
                    ADMM["Residuals"]["Dual"]["EOM"][end],
                    cfd_primal,
                    cfd_dual,
                    ao_primal,
                    ao_dual
                )))
            end

            if ADMM["Residuals"]["Primal"]["EOM"][end] <= ADMM["Tolerance"]["EOM"] && ADMM["Residuals"]["Dual"]["EOM"][end] <= ADMM["Tolerance"]["EOM"]
                cfd_primal = abs(ADMM["Residuals"]["Primal"]["CfDPool"][end])
                cfd_dual = abs(ADMM["Residuals"]["Dual"]["CfDPool"][end])
                ao_primal = abs(ADMM["Residuals"]["Primal"]["AOPool"][end])
                ao_dual = abs(ADMM["Residuals"]["Dual"]["AOPool"][end])
                if cfd_primal <= ADMM["Tolerance"]["CfDPool"] && cfd_dual <= ADMM["Tolerance"]["CfDPool"] &&
                   ao_primal <= ADMM["Tolerance"]["AOPool"] && ao_dual <= ADMM["Tolerance"]["AOPool"]
                    convergence = 1
                end
            end
            ADMM["n_iter"] = copy(iter)
        end
    end
end

