# save_results.jl — Write ADMM results to CSV: overview, EOM prices/quantities, capacities, optional AO premiums/D_AO.

"""Installed capacities (GW/GWh in model → MW/MWh in CSV), including consumer inverter limits."""
function capacities_results_dataframe(results::Dict, agents::Dict)
    n_gen = length(agents[:Gen])
    n_cons = length(agents[:Cons])
    df_gen = DataFrame(
        Agent = collect(agents[:Gen]),
        Type = fill("Generator", n_gen),
        Installed_Capacity_MW = [1000 * results["cap"][m][end] for m in agents[:Gen]],
        PV_Capacity_MW = Vector{Union{Missing, Float64}}(missing, n_gen),
        Storage_Capacity_MWh = Vector{Union{Missing, Float64}}(missing, n_gen),
        Inverter_PV_Capacity_MW = Vector{Union{Missing, Float64}}(missing, n_gen),
        Inverter_Storage_Capacity_MW = Vector{Union{Missing, Float64}}(missing, n_gen),
    )
    df_cons = DataFrame(
        Agent = collect(agents[:Cons]),
        Type = fill("Consumer", n_cons),
        Installed_Capacity_MW = Vector{Union{Missing, Float64}}(missing, n_cons),
        PV_Capacity_MW = [1000 * results["pv_cap"][m][end] for m in agents[:Cons]],
        Storage_Capacity_MWh = [1000 * results["storage_cap"][m][end] for m in agents[:Cons]],
        Inverter_PV_Capacity_MW = [1000 * results["inverter_cap_pv"][m][end] for m in agents[:Cons]],
        Inverter_Storage_Capacity_MW = [1000 * results["inverter_cap_s"][m][end] for m in agents[:Cons]],
    )
    return vcat(df_gen, df_cons)
end

function save_results(mdict::Dict, EOM::Dict, ADMM::Dict, results::Dict,
                      data::Dict, agents::Dict, sens_str::String, CfD_market_active, CfDPool_market_active, AOPool_market_active, AO_market_active, is_risk;
                      results_subdir::String = "", diagnostics_path::Union{String,Nothing}=nothing, strike_price::Union{Real,Nothing}=nothing)

    results_dir = isempty(results_subdir) ? joinpath(home_dir, "Results") : joinpath(home_dir, "Results", results_subdir)
    if !isempty(results_subdir)
        mkpath(results_dir)
    end

    # Scenario index for filenames (single run from config: default 1; optional General.scenario_number in YAML)
    scen_number = Int(get(data["General"], "scenario_number", 1))

    # --- Overview row ---
    vector_output = [
        sens_str;
        ADMM["n_iter"];
        ADMM["walltime"];
        1000 .* ADMM["Residuals"]["Primal"]["EOM"][end];
        1000 .* ADMM["Residuals"]["Dual"]["EOM"][end]
    ]
    overview_path = isempty(results_subdir) ? joinpath(home_dir, "overview_results.csv") : joinpath(results_dir, "overview_results.csv")
    overview_df = DataFrame(
        Sensitivity = [string(vector_output[1])],
        ADMM_Iterations = [Int(vector_output[2])],
        Walltime_min = [Float64(vector_output[3])],
        EOM_Primal_Residual_MWh = [Float64(vector_output[4])],
        EOM_Dual_Residual_MWh = [Float64(vector_output[5])],
    )
    CSV.write(overview_path, overview_df, delim=";", append=true)

    # --- ADMM iteration diagnostics (prices, duals, imbalances per iteration) ---
    if haskey(ADMM, "iter_diagnostics") && !isempty(ADMM["iter_diagnostics"])
        diag_path = diagnostics_path !== nothing ? diagnostics_path : joinpath(results_dir, "ADMM_iteration_diagnostics.csv")
        CSV.write(diag_path, DataFrame(ADMM["iter_diagnostics"]), delim=";")
    end

    # --- Per-agent final objective and CVaR (last ADMM iteration model state) ---
    df_agent_obj = DataFrame(
        Agent = String[],
        Objective_Value = Union{Missing, Float64}[],
        CVaR_Value = Union{Missing, Float64}[],
    )
    for m in sort(collect(keys(mdict)))
        mod = mdict[m]

        obj_val = try
            Float64(JuMP.objective_value(mod))
        catch
            missing
        end

        cvar_val = missing
        if haskey(mod.ext, :expressions) && haskey(mod.ext[:expressions], :CVAR)
            cvar_expr = mod.ext[:expressions][:CVAR]
            cvar_val = try
                Float64(JuMP.value(cvar_expr))
            catch
                missing
            end
        end

        push!(df_agent_obj, (String(m), obj_val, cvar_val))
    end
    CSV.write(
        joinpath(results_dir, "Scenario_$(scen_number)_AgentObjectiveCVaR_$(sens_str).csv"),
        df_agent_obj;
        delim=";",
    )

    # --- Determine dimensions ---
    # Assume all g arrays have same dimensions: hours × days × scenarios
    sample_agent = agents[:eom][1]
    dims = size(results["g"][sample_agent][end])
    nHours, nDays, nScenarios = dims
    total_timesteps = nHours * nDays * nScenarios

    # --- Create timestep, day, scenario indices ---
    timestep_idx = repeat(1:nHours, nDays * nScenarios)
    day_idx = repeat(repeat(1:nDays, inner=nHours), nScenarios)
    scenario_idx = repeat(1:nScenarios, inner=nHours*nDays)

    # --- EOM generation outputs ---
    g_out = zeros(total_timesteps, EOM["nAgents"])
    for (mm, m) in enumerate(agents[:eom])
        # Convert GWh -> MWh for export
        g_out[:, mm] = 1000 .* vec(results["g"][m][end])
    end

    # Prices in million €/GWh -> €/MWh (multiply by 1000)
    λ_flat = 1000 .* vec(results["λ"]["EOM"][end])
    # Demand GWh -> MWh
    D_flat = 1000 .* vec(EOM["D"])

    # Base matrix: timestep, day, scenario, price, generation, demand
    mat_output = hcat(timestep_idx, day_idx, scenario_idx, λ_flat, g_out, -D_flat)

    # --- Headers ---
    headers = ["Timestep", "Day", "Scenario", "Price_EOM_EUR_per_MWh"]
    append!(headers, string.("G_", agents[:eom]))
    push!(headers, "Demand_MWh")

    # Add consumer-specific outputs
    for m in agents[:Cons]
        consumer_cols = [
            1000 .* vec(results["gpv"][m][end]),
            1000 .* vec(results["d_ELA"][m][end]),
            1000 .* vec(results["d_VOLL"][m][end]),
            1000 .* vec(results["d_ELA_max"][m][end]),
            1000 .* vec(results["d_VOLL_max"][m][end]),
            1000 .* vec(results["ch"][m][end]),
            1000 .* vec(results["dis"][m][end])
        ]
        mat_output = hcat(mat_output, consumer_cols...)
        append!(headers, [
            "gpv_$(m)_MWh", "d_ELA_$(m)_MWh", "d_VOLL_$(m)_MWh",
            "d_ELA_max_$(m)_MWh", "d_VOLL_max_$(m)_MWh", "ch_$(m)_MWh", "dis_$(m)_MWh"
        ])

    end

    if CfD_market_active && AO_market_active
        
    elseif CfDPool_market_active && AO_market_active

    elseif CfD_market_active && AOPool_market_active
        eom_suffix = is_risk ? "CfD_AOPool_withrisk" : "CfD_AOPool_norisk"
        cap_suffix = is_risk ? "CfD_AOPool_withrisk" : "CfD_AOPool_norisk"
        CSV.write(joinpath(results_dir, "Scenario_$(scen_number)_EOMresults_$(sens_str)_$(eom_suffix).csv"), DataFrame(mat_output, headers); delim=";")
        CSV.write(joinpath(results_dir, "Scenario_$(scen_number)_Capacities_$(sens_str)_$(cap_suffix).csv"), capacities_results_dataframe(results, agents); delim=";")
        CfD_PAIRS = [(c, g) for c in agents[:Cons], g in agents[:GensCfD]]
        df_cfd = DataFrame(Consumer = String[], Generator = String[], Contract_Value_EUR_per_MWh = Float64[], Strike_Price_EUR_per_MWh = Float64[], D_CfD_Consumer_MWh = Float64[], D_CfD_Generator_MWh = Float64[])
        for (c, g) in CfD_PAIRS
            pair = (c, g)
            push!(df_cfd, (c, g, 1000 * results["λ"]["CfD_contract_value"][pair][end], 1000 * results["λ"]["CfD_strike_price"][pair][end],
                1000 * results["D_CfD"][c][pair][end], 1000 * results["D_CfD"][g][pair][end]))
        end
        CSV.write(joinpath(results_dir, "Scenario_$(scen_number)_CfD_contracts_$(sens_str)_CfD_AOPool.csv"), df_cfd; delim=";")
        df_ao_pool = DataFrame(Iteration = Int[], AOPool_Premium_EUR_per_MWh = Float64[], Quantity_Supply_MWh = Float64[], Quantity_Demand_MWh = Float64[])
        iter_idx = ADMM["n_iter"] + 1
        q_supply = sum(results["D_AOPool"][m][end] for m in agents[:GensAO] if haskey(results["D_AOPool"], m))
        q_demand = sum(results["D_AOPool"][m][end] for m in agents[:Cons] if haskey(results["D_AOPool"], m))
        push!(df_ao_pool, (iter_idx, 1000 * results["AOPool_premium"][end], 1000 * q_supply, 1000 * q_demand))
        CSV.write(joinpath(results_dir, "Scenario_$(scen_number)_AOPool_summary_$(sens_str)_CfD_AOPool.csv"), df_ao_pool; delim=";")
        df_ao_prem_g = DataFrame(Generator = String[], Premium_EUR_per_MWh = Float64[])
        for g in agents[:GensAO]
            push!(df_ao_prem_g, (g, 1000 * results["AOPool_premium_generators"][g][end]))
        end
        CSV.write(joinpath(results_dir, "Scenario_$(scen_number)_AOPool_generator_premiums_$(sens_str)_CfD_AOPool.csv"), df_ao_prem_g; delim=";")
        df_q_ao = DataFrame(Agent = String[], Type = String[], Quantity_MWh = Float64[])
        for m in agents[:GensAO]
            push!(df_q_ao, (m, "Generator", 1000 * results["D_AOPool"][m][end]))
        end
        for m in agents[:Cons]
            push!(df_q_ao, (m, "Consumer", 1000 * results["D_AOPool"][m][end]))
        end
        CSV.write(joinpath(results_dir, "Scenario_$(scen_number)_AOPool_quantities_$(sens_str)_CfD_AOPool.csv"), df_q_ao; delim=";")

    elseif CfDPool_market_active && AOPool_market_active
        eom_suffix = is_risk ? "CfDPool_AOPool_withrisk" : "CfDPool_AOPool_norisk"
        CSV.write(joinpath(results_dir, "Scenario_$(scen_number)_EOMresults_$(sens_str)_$(eom_suffix).csv"), DataFrame(mat_output, headers); delim=";")
        CSV.write(joinpath(results_dir, "Scenario_$(scen_number)_Capacities_$(sens_str)_CfDPool_AOPool.csv"), capacities_results_dataframe(results, agents); delim=";")
        contract_val = results["λ"]["CfDPool_contract_value"][end]
        q_supply = sum(results["D_CfDPool"][m][end] for m in agents[:GensCfD] if haskey(results["D_CfDPool"], m))
        q_demand = sum(results["D_CfDPool"][m][end] for m in agents[:Cons] if haskey(results["D_CfDPool"], m))
        df_pool = DataFrame(Iteration = Int[], Strike_Price_EUR_per_MWh = Float64[], Contract_Value_Min_EUR_per_MWh = Float64[], Contract_Value_Max_EUR_per_MWh = Float64[], Contract_Value_Mean_EUR_per_MWh = Float64[], Quantity_Supply_MWh = Float64[], Quantity_Demand_MWh = Float64[])
        push!(df_pool, (ADMM["n_iter"] + 1, 1000 * results["λ"]["CfDPool_strike_price"][end], 1000 * minimum(contract_val), 1000 * maximum(contract_val),
            1000 * (sum(contract_val) / length(contract_val)), 1000 * q_supply, 1000 * q_demand))
        CSV.write(joinpath(results_dir, "Scenario_$(scen_number)_CfDPool_contract_$(sens_str).csv"), df_pool; delim=";")
        af = results["AF_CfDPool_factor"][end]
        CSV.write(
            joinpath(results_dir, "Scenario_$(scen_number)_CfDPool_AF_factor_$(sens_str).csv"),
            DataFrame(
                Timestep = repeat(1:nHours, nDays * nScenarios),
                Day = repeat(repeat(1:nDays, inner=nHours), nScenarios),
                Scenario = repeat(1:nScenarios, inner=nHours * nDays),
                AF_CfDPool_pu = vec(af),
            );
            delim = ";",
        )
        df_q = DataFrame(Agent = String[], Type = String[], Quantity_MWh = Float64[])
        for m in agents[:GensCfD]
            push!(df_q, (m, "Generator", 1000 * results["D_CfDPool"][m][end]))
        end
        for m in agents[:Cons]
            push!(df_q, (m, "Consumer", 1000 * results["D_CfDPool"][m][end]))
        end
        CSV.write(joinpath(results_dir, "Scenario_$(scen_number)_CfDPool_quantities_$(sens_str).csv"), df_q; delim=";")
        df_ao_pool = DataFrame(Iteration = Int[], AOPool_Premium_EUR_per_MWh = Float64[], Quantity_Supply_MWh = Float64[], Quantity_Demand_MWh = Float64[])
        q_ao_s = sum(results["D_AOPool"][m][end] for m in agents[:GensAO] if haskey(results["D_AOPool"], m))
        q_ao_d = sum(results["D_AOPool"][m][end] for m in agents[:Cons] if haskey(results["D_AOPool"], m))
        push!(df_ao_pool, (ADMM["n_iter"] + 1, 1000 * results["AOPool_premium"][end], 1000 * q_ao_s, 1000 * q_ao_d))
        CSV.write(joinpath(results_dir, "Scenario_$(scen_number)_AOPool_summary_$(sens_str)_CfDPool_AOPool.csv"), df_ao_pool; delim=";")
        df_ao_prem_g = DataFrame(Generator = String[], Premium_EUR_per_MWh = Float64[])
        for g in agents[:GensAO]
            push!(df_ao_prem_g, (g, 1000 * results["AOPool_premium_generators"][g][end]))
        end
        CSV.write(joinpath(results_dir, "Scenario_$(scen_number)_AOPool_generator_premiums_$(sens_str)_CfDPool_AOPool.csv"), df_ao_prem_g; delim=";")
        df_q_ao = DataFrame(Agent = String[], Type = String[], Quantity_MWh = Float64[])
        for m in agents[:GensAO]
            push!(df_q_ao, (m, "Generator", 1000 * results["D_AOPool"][m][end]))
        end
        for m in agents[:Cons]
            push!(df_q_ao, (m, "Consumer", 1000 * results["D_AOPool"][m][end]))
        end
        CSV.write(joinpath(results_dir, "Scenario_$(scen_number)_AOPool_quantities_$(sens_str)_CfDPool_AOPool.csv"), df_q_ao; delim=";")

    elseif CfD_market_active
        # Save EOM results and capacities, plus CfD contract diagnostics.
        if is_risk
            CSV.write(joinpath(results_dir,
                "Scenario_$(scen_number)_EOMresults_$(sens_str)_CfD_withrisk.csv"),
                DataFrame(mat_output, headers),
                delim=";")
        else
            CSV.write(joinpath(results_dir,
                "Scenario_$(scen_number)_EOMresults_$(sens_str)_CfD_norisk.csv"),
                DataFrame(mat_output, headers),
                delim=";")
        end

        cap_suffix = is_risk ? "CfD_withrisk" : "CfD_norisk"
        CSV.write(joinpath(results_dir, "Scenario_$(scen_number)_Capacities_$(sens_str)_$(cap_suffix).csv"), capacities_results_dataframe(results, agents); delim=";")

        # CfD contract value + implied strike per pair (equilibrium = last ADMM iterate)
        CfD_PAIRS = [(c, g) for c in agents[:Cons], g in agents[:GensCfD]]
        df_cfd = DataFrame(
            Consumer = String[],
            Generator = String[],
            Contract_Value_EUR_per_MWh = Float64[],
            Strike_Price_EUR_per_MWh = Float64[],
            D_CfD_Consumer_MWh = Float64[],
            D_CfD_Generator_MWh = Float64[],
        )

        for (c, g) in CfD_PAIRS
            pair = (c, g)
            contract_val = 1000 * results["λ"]["CfD_contract_value"][pair][end]
            strike_val = 1000 * results["λ"]["CfD_strike_price"][pair][end]
            d_con = 1000 * results["D_CfD"][c][pair][end]
            d_gen = 1000 * results["D_CfD"][g][pair][end]
            push!(df_cfd, (c, g, contract_val, strike_val, d_con, d_gen))
        end

        CSV.write(joinpath(results_dir, "Scenario_$(scen_number)_CfD_contracts_$(sens_str).csv"), df_cfd; delim=";")
        
    elseif CfDPool_market_active
        if is_risk
            CSV.write(joinpath(results_dir,
                "Scenario_$(scen_number)_EOMresults_$(sens_str)_CfDPool_withrisk.csv"),
                DataFrame(mat_output, headers),
                delim=";")
        else
            CSV.write(joinpath(results_dir,
                "Scenario_$(scen_number)_EOMresults_$(sens_str)_CfDPool_norisk.csv"),
                DataFrame(mat_output, headers),
                delim=";")
        end

        CSV.write(joinpath(results_dir, "Scenario_$(scen_number)_Capacities_$(sens_str)_CfDPool.csv"), capacities_results_dataframe(results, agents); delim=";")

        df_pool = DataFrame(
            Iteration = Int[],
            Strike_Price_EUR_per_MWh = Float64[],
            Contract_Value_Min_EUR_per_MWh = Float64[],
            Contract_Value_Max_EUR_per_MWh = Float64[],
            Contract_Value_Mean_EUR_per_MWh = Float64[],
            Quantity_Supply_MWh = Float64[],
            Quantity_Demand_MWh = Float64[],
        )
        iter_idx = ADMM["n_iter"] + 1
        contract_val = results["λ"]["CfDPool_contract_value"][end]
        q_supply = sum(results["D_CfDPool"][m][end] for m in agents[:GensCfD] if haskey(results["D_CfDPool"], m))
        q_demand = sum(results["D_CfDPool"][m][end] for m in agents[:Cons] if haskey(results["D_CfDPool"], m))
        push!(df_pool, (
            iter_idx,
            1000 * results["λ"]["CfDPool_strike_price"][end],
            1000 * minimum(contract_val),
            1000 * maximum(contract_val),
            1000 * (sum(contract_val) / length(contract_val)),
            1000 * q_supply,
            1000 * q_demand
        ))
        CSV.write(joinpath(results_dir, "Scenario_$(scen_number)_CfDPool_contract_$(sens_str).csv"), df_pool; delim=";")

        af = results["AF_CfDPool_factor"][end]
        df_af = DataFrame(
            Timestep = repeat(1:nHours, nDays * nScenarios),
            Day = repeat(repeat(1:nDays, inner=nHours), nScenarios),
            Scenario = repeat(1:nScenarios, inner=nHours * nDays),
            AF_CfDPool_pu = vec(af)
        )
        CSV.write(joinpath(results_dir, "Scenario_$(scen_number)_CfDPool_AF_factor_$(sens_str).csv"), df_af; delim=";")

        df_q = DataFrame(Agent = String[], Type = String[], Quantity_MWh = Float64[])
        for m in agents[:GensCfD]
            push!(df_q, (m, "Generator", 1000 * results["D_CfDPool"][m][end]))
        end
        for m in agents[:Cons]
            push!(df_q, (m, "Consumer", 1000 * results["D_CfDPool"][m][end]))
        end
        CSV.write(joinpath(results_dir, "Scenario_$(scen_number)_CfDPool_quantities_$(sens_str).csv"), df_q; delim=";")
    elseif AOPool_market_active
        if is_risk
            CSV.write(joinpath(results_dir,
                "Scenario_$(scen_number)_EOMresults_$(sens_str)_AOPool_withrisk.csv"),
                DataFrame(mat_output, headers),
                delim=";")
        else
            CSV.write(joinpath(results_dir,
                "Scenario_$(scen_number)_EOMresults_$(sens_str)_AOPool_norisk.csv"),
                DataFrame(mat_output, headers),
                delim=";")
        end
        CSV.write(joinpath(results_dir, "Scenario_$(scen_number)_Capacities_$(sens_str)_AOPool.csv"), capacities_results_dataframe(results, agents); delim=";")

        df_ao_pool = DataFrame(
            Iteration = Int[],
            AOPool_Premium_EUR_per_MWh = Float64[],
            Quantity_Supply_MWh = Float64[],
            Quantity_Demand_MWh = Float64[],
        )
        iter_idx = ADMM["n_iter"] + 1
        q_supply = sum(results["D_AOPool"][m][end] for m in agents[:GensAO] if haskey(results["D_AOPool"], m))
        q_demand = sum(results["D_AOPool"][m][end] for m in agents[:Cons] if haskey(results["D_AOPool"], m))
        push!(df_ao_pool, (
            iter_idx,
            1000 * results["AOPool_premium"][end],
            1000 * q_supply,
            1000 * q_demand
        ))
        CSV.write(joinpath(results_dir, "Scenario_$(scen_number)_AOPool_summary_$(sens_str).csv"), df_ao_pool; delim=";")

        df_ao_prem_g = DataFrame(Generator = String[], Premium_EUR_per_MWh = Float64[])
        for g in agents[:GensAO]
            push!(df_ao_prem_g, (g, 1000 * results["AOPool_premium_generators"][g][end]))
        end
        CSV.write(joinpath(results_dir, "Scenario_$(scen_number)_AOPool_generator_premiums_$(sens_str).csv"), df_ao_prem_g; delim=";")

        df_q_ao = DataFrame(Agent = String[], Type = String[], Quantity_MWh = Float64[])
        for m in agents[:GensAO]
            push!(df_q_ao, (m, "Generator", 1000 * results["D_AOPool"][m][end]))
        end
        for m in agents[:Cons]
            push!(df_q_ao, (m, "Consumer", 1000 * results["D_AOPool"][m][end]))
        end
        CSV.write(joinpath(results_dir, "Scenario_$(scen_number)_AOPool_quantities_$(sens_str).csv"), df_q_ao; delim=";")
    elseif AO_market_active
        CSV.write(joinpath(results_dir,
        "Scenario_$(scen_number)_EOMresults_$(sens_str)_EOM_AO_withrisk.csv"),
        DataFrame(mat_output, headers),
        delim=";")
        CSV.write(joinpath(results_dir, "Scenario_$(scen_number)_Capacities_$(sens_str)_EOMAOwithrisk.csv"), capacities_results_dataframe(results, agents); delim=";")

            # --- AO results ---
        ao_pairs = [(c,g) for c in agents[:Cons], g in agents[:GensAO]]
        df = DataFrame(
            Consumer = String[],
            Generator = String[],
            Premium_EUR_per_MWh = Float64[],
            D_AO_con_MWh = Float64[],
            D_AO_gen_MWh = Float64[],
        )

        for (c, g) in ao_pairs
            # Price: million €/GWh -> €/MWh
            premium = 1000 * results["AO_premium"][(c,g)][end]
            # Quantities: GWh -> MWh
            D_AO_con = 1000 * results["D_AO"][c][(c,g)][end]
            D_AO_gen = 1000 * results["D_AO"][g][(c,g)][end]
            push!(df, (c, g, premium, D_AO_con, D_AO_gen))
        end

        CSV.write(joinpath(results_dir,
                "Scenario_$(scen_number)_AO_$sens_str.csv"),
                df; delim=";")

        # --- Average EOM price per scenario (million €/GWh), used for AO payoff ---
        λ_avg = results["λ"]["EOMaveragedforAO"][end]
        df_lam = DataFrame(Scenario = 1:length(λ_avg), avg_lambda_million_eur_per_GWh = Float64.(λ_avg))
        if strike_price !== nothing
            df_lam[!, :strike_price_million_eur_per_GWh] = fill(Float64(strike_price), nrow(df_lam))
        end
        CSV.write(joinpath(results_dir, "Scenario_$(scen_number)_avg_lambda_$(sens_str).csv"), df_lam; delim=";")
        
    elseif is_risk
          # --- Save combined CSV ---
        CSV.write(joinpath(results_dir,
        "Scenario_$(scen_number)_EOMresults_$(sens_str)_EOMonly_withrisk.csv"),
        DataFrame(mat_output, headers),
        delim=";")
        CSV.write(joinpath(results_dir, "Scenario_$(scen_number)_Capacities_$(sens_str)_EOMonlywithrisk.csv"), capacities_results_dataframe(results, agents); delim=";")

    else 
          # --- Save combined CSV ---
        CSV.write(joinpath(results_dir,
        "Scenario_$(scen_number)_EOMresults_$(sens_str)__EOMonlynorisk.csv"),
        DataFrame(mat_output, headers),
        delim=";")
        CSV.write(joinpath(results_dir, "Scenario_$(scen_number)_Capacities_$(sens_str)_EOMonlynorisk.csv"), capacities_results_dataframe(results, agents); delim=";")

    end
  

end
