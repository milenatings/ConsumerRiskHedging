
import MathOptInterface as MOI

function ADMM_subroutine_EOM!(m::String, results::Dict, ADMM::Dict, EOM::Dict, mod::Model, agents::Dict, TO::TimerOutput, is_risk::Bool)
    TO_local = TimerOutput()

    # -------------------------------
    # 1) Compute ADMM penalty terms
    # -------------------------------
    @timeit TO_local "Compute ADMM penalty terms" begin
        # EOM (market) terms: 3D arrays over (jh, jd, jy)
        mod.ext[:parameters][:g_bar] = results["g"][m][end] .- (1/(EOM["nAgents"] + 1)) .* ADMM["Imbalances"]["EOM"][end]
        mod.ext[:parameters][:λ_EOM] = results["λ"]["EOM"][end]
        mod.ext[:parameters][:ρ_EOM] = ADMM["ρ"]["EOM"][end]
    end

    # -------------------------------
    # 2) Solve agent problem
    # -------------------------------
    if m in agents[:Gen]
        @timeit TO_local "Solve generator problems" begin
            solve_generator_agent_EOM!(mod, m, is_risk)            
        end
    elseif m in agents[:Cons]
        @timeit TO_local "Solve consumer problems" begin
            solve_consumer_agent_EOM!(mod, m, is_risk)
        end
    end

    # If the solver did not produce a feasible solution, value() will return NaN and ADMM will propagate NaNs.
    term = termination_status(mod)
    prim = primal_status(mod)
    if !(prim == MOI.FEASIBLE_POINT || term in (MOI.OPTIMAL, MOI.LOCALLY_SOLVED))
        error("Agent $m failed solve: termination_status=$term, primal_status=$prim")
    end

    # -------------------------------
    # 3) Query results
    # -------------------------------
    @timeit TO_local "Query results" begin
        # EOM decision (3D: jh, jd, jy)
        g_val = Array(value.(mod.ext[:variables][:g]))
        if any(isnan, g_val)
            error("Agent $m produced NaN values for g; likely due to infeasible/unbounded solve. termination_status=$(termination_status(mod)), primal_status=$(primal_status(mod))")
        end
        push!(results["g"][m], g_val)

        if m in agents[:Cons]

            push!(results["d_ELA"][m], Array(value.(mod.ext[:variables][:d_ELA])))
            push!(results["d_VOLL"][m], Array(value.(mod.ext[:variables][:d_VOLL])))
            push!(results["d_ELA_max"][m], Array(mod.ext[:timeseries][:d_ELA_max]))  # parameters, so no value()
            push!(results["d_VOLL_max"][m], Array(mod.ext[:timeseries][:d_VOLL_max]))
            push!(results["ch"][m], Array(value.(mod.ext[:variables][:ch])))
            push!(results["dis"][m], Array(value.(mod.ext[:variables][:dis])))
            push!(results["gpv"][m], Array(value.(mod.ext[:variables][:gpv])))
            push!(results["pv_cap"][m], value(mod.ext[:variables][:pv_cap]))
            push!(results["storage_cap"][m], value(mod.ext[:variables][:storage_cap]))
            push!(results["inverter_cap_pv"][m], value(mod.ext[:variables][:inverter_cap_pv]))
            push!(results["inverter_cap_s"][m], value(mod.ext[:variables][:inverter_cap_s]))

        end

        if m in agents[:Gen]
            push!(results["cap"][m], value(mod.ext[:variables][:cap]))
        end
    end
    # -------------------------------
    # 4) Merge timers
    # -------------------------------
    merge!(TO, TO_local)
end

function ADMM_subroutine_CfD!(m::String, results::Dict, ADMM::Dict, EOM::Dict, mod::Model, agents::Dict, TO::TimerOutput, is_risk::Bool)
    TO_local = TimerOutput()
    # -------------------------------
    # 1) Compute ADMM penalty terms
    # -------------------------------
    @timeit TO_local "Compute ADMM penalty terms" begin
        # EOM (market) terms: 3D arrays over (jh, jd, jy)
        mod.ext[:parameters][:g_bar] = results["g"][m][end] .- (1/(EOM["nAgents"] + 1)) .* ADMM["Imbalances"]["EOM"][end]
        mod.ext[:parameters][:λ_EOM] = results["λ"]["EOM"][end]
        mod.ext[:parameters][:ρ_EOM] = ADMM["ρ"]["EOM"][end]
        if m in agents[:Cons] || m in agents[:GensCfD]
            local_pairs = m in agents[:Cons] ? [(m, g) for g in agents[:GensCfD]] : [(c, m) for c in agents[:Cons]]
            for pair in local_pairs
                mod.ext[:parameters][:g_bar_CfD][pair] = results["D_CfD"][m][pair][end] -
                (1/(length(agents[:CfD]) + 1)) * ADMM["Imbalances"]["CfD"][pair][end]
                mod.ext[:parameters][:CfD_contract_value][pair] = results["λ"]["CfD_contract_value"][pair][end]
                mod.ext[:parameters][:CfD_strike_price][pair] = results["λ"]["CfD_strike_price"][pair][end]
                mod.ext[:parameters][:ρ_CfD][pair] = ADMM["ρ"]["CfD"][pair][end]
            end
        end
    end

    # -------------------------------
    # 2) Solve agent problem
    # -------------------------------
    if m in agents[:Gen]
        @timeit TO_local "Solve generator problems" begin
            if m in agents[:GensCfD]
                solve_generator_agent_CfD!(mod, m, is_risk)  
            else
                solve_generator_agent_EOM!(mod,m, is_risk)       
            end   
        end
    elseif m in agents[:Cons]
        @timeit TO_local "Solve consumer problems" begin
            solve_consumer_agent_CfD!(mod, m, is_risk)
        end
    end

    # Stop immediately if solver didn't produce a feasible point (otherwise value() -> NaN -> NaN prices next ADMM iter).
    term = termination_status(mod)
    prim = primal_status(mod)
    if !(prim == MOI.FEASIBLE_POINT || term in (MOI.OPTIMAL, MOI.LOCALLY_SOLVED))
        error("Agent $m failed CfD solve: termination_status=$term, primal_status=$prim")
    end


    # -------------------------------
    # 3) Query results
    # -------------------------------
    @timeit TO_local "Query results" begin
        # EOM decision (3D: jh, jd, jy)
        g_val = Array(value.(mod.ext[:variables][:g]))
        if any(isnan, g_val)
            error("Agent $m produced NaN values for g in CfD; termination_status=$(termination_status(mod)), primal_status=$(primal_status(mod))")
        end
        push!(results["g"][m], g_val)

        if m in agents[:Cons]

            push!(results["d_ELA"][m], Array(value.(mod.ext[:variables][:d_ELA])))
            push!(results["d_VOLL"][m], Array(value.(mod.ext[:variables][:d_VOLL])))
            push!(results["d_ELA_max"][m], Array(mod.ext[:timeseries][:d_ELA_max]))  # parameters, so no value()
            push!(results["d_VOLL_max"][m], Array(mod.ext[:timeseries][:d_VOLL_max]))
            push!(results["ch"][m], Array(value.(mod.ext[:variables][:ch])))
            push!(results["dis"][m], Array(value.(mod.ext[:variables][:dis])))
            push!(results["gpv"][m], Array(value.(mod.ext[:variables][:gpv])))
            push!(results["pv_cap"][m], value(mod.ext[:variables][:pv_cap]))
            push!(results["storage_cap"][m], value(mod.ext[:variables][:storage_cap]))
            push!(results["inverter_cap_pv"][m], value(mod.ext[:variables][:inverter_cap_pv]))
            push!(results["inverter_cap_s"][m], value(mod.ext[:variables][:inverter_cap_s]))

            local_pairs = [(m, g) for g in agents[:GensCfD]]
            D_CfD    = mod.ext[:variables][:D_CfD]
            W        = mod.ext[:parameters][:W]         # 2D weights [jd, jy]

            for pair in local_pairs
                dcfd = value(D_CfD[pair])
                push!(results["D_CfD"][m][pair], dcfd)
            end
        end

        if m in agents[:Gen]
        push!(results["cap"][m], value(mod.ext[:variables][:cap]))
            if m in agents[:GensCfD]
                local_pairs = [(c, m) for c in agents[:Cons]]
                D_CfD  = mod.ext[:variables][:D_CfD]

                for pair in local_pairs
                    dcfd = value(D_CfD[pair])
                    push!(results["D_CfD"][m][pair], dcfd)
                end
            end
        end
    end

    # -------------------------------
    # 4) Merge timers
    # -------------------------------
    merge!(TO, TO_local)
end

function ADMM_subroutine_CfDPool!(m::String, results::Dict, ADMM::Dict, EOM::Dict, mod::Model, agents::Dict, TO::TimerOutput, is_risk::Bool, global_AF_dict::Dict)
    TO_local = TimerOutput()
    # -------------------------------
    # 1) Compute ADMM penalty terms
    # -------------------------------
    @timeit TO_local "Compute ADMM penalty terms" begin
        # EOM (market) terms: 3D arrays over (jh, jd, jy)
        mod.ext[:parameters][:g_bar] = results["g"][m][end] .- (1/(EOM["nAgents"] + 1)) .* ADMM["Imbalances"]["EOM"][end]
        mod.ext[:parameters][:λ_EOM] = results["λ"]["EOM"][end]
        mod.ext[:parameters][:ρ_EOM] = ADMM["ρ"]["EOM"][end]
        if m in agents[:Cons] || m in agents[:GensCfD]
            mapped_profile = if m in agents[:GensCfD]
                results["D_CfDPool"][m][end] .* global_AF_dict[m]
            else
                results["D_CfDPool"][m][end] .* results["AF_CfDPool_factor"][end]
            end
            mod.ext[:parameters][:g_bar_CfDPool] = mapped_profile .- (1 / max(length(agents[:CfD]), 1)) .* ADMM["Imbalances"]["CfDPool"][end]
            mod.ext[:parameters][:CfDPool_contract_value] = results["λ"]["CfDPool_contract_value"][end]
            mod.ext[:parameters][:CfDPool_strike_price] = results["λ"]["CfDPool_strike_price"][end]
            mod.ext[:timeseries][:AF_CfDPool] = results["AF_CfDPool_factor"][end]
            mod.ext[:parameters][:ρ_CfDPool] = ADMM["ρ"]["CfDPool"][end]
        end
    end

    # -------------------------------
    # 2) Solve agent problem
    # -------------------------------
    if m in agents[:Gen]
        @timeit TO_local "Solve generator problems" begin
            if m in agents[:GensCfD]
                solve_generator_agent_CfDPool!(mod, m, is_risk)  
            else
                solve_generator_agent_EOM!(mod,m, is_risk)       
            end   
        end
    elseif m in agents[:Cons]
        @timeit TO_local "Solve consumer problems" begin
            solve_consumer_agent_CfDPool!(mod, m, is_risk)
        end
    end

    # Stop immediately if solver didn't produce a feasible point (otherwise value() -> NaN -> NaN prices next ADMM iter).
    term = termination_status(mod)
    prim = primal_status(mod)
    if !(prim == MOI.FEASIBLE_POINT || term in (MOI.OPTIMAL, MOI.LOCALLY_SOLVED))
        error("Agent $m failed CfD solve: termination_status=$term, primal_status=$prim")
    end


    # -------------------------------
    # 3) Query results
    # -------------------------------
    @timeit TO_local "Query results" begin
        # EOM decision (3D: jh, jd, jy)
        g_val = Array(value.(mod.ext[:variables][:g]))
        if any(isnan, g_val)
            error("Agent $m produced NaN values for g in CfD; termination_status=$(termination_status(mod)), primal_status=$(primal_status(mod))")
        end
        push!(results["g"][m], g_val)

        if m in agents[:Cons]

            push!(results["d_ELA"][m], Array(value.(mod.ext[:variables][:d_ELA])))
            push!(results["d_VOLL"][m], Array(value.(mod.ext[:variables][:d_VOLL])))
            push!(results["d_ELA_max"][m], Array(mod.ext[:timeseries][:d_ELA_max]))  # parameters, so no value()
            push!(results["d_VOLL_max"][m], Array(mod.ext[:timeseries][:d_VOLL_max]))
            push!(results["ch"][m], Array(value.(mod.ext[:variables][:ch])))
            push!(results["dis"][m], Array(value.(mod.ext[:variables][:dis])))
            push!(results["gpv"][m], Array(value.(mod.ext[:variables][:gpv])))
            push!(results["pv_cap"][m], value(mod.ext[:variables][:pv_cap]))
            push!(results["storage_cap"][m], value(mod.ext[:variables][:storage_cap]))
            push!(results["inverter_cap_pv"][m], value(mod.ext[:variables][:inverter_cap_pv]))
            push!(results["inverter_cap_s"][m], value(mod.ext[:variables][:inverter_cap_s]))

            D_CfDPool    = mod.ext[:variables][:D_CfDPool]
            push!(results["D_CfDPool"][m], value(D_CfDPool))
        end

        if m in agents[:Gen]
        push!(results["cap"][m], value(mod.ext[:variables][:cap]))
            if m in agents[:GensCfD]
                D_CfDPool  = mod.ext[:variables][:D_CfDPool]
                push!(results["D_CfDPool"][m], value(D_CfDPool))
            end
        end
    end

    # -------------------------------
    # 4) Merge timers
    # -------------------------------
    merge!(TO, TO_local)
end

function ADMM_subroutine_AO!(m::String, results::Dict, ADMM::Dict, EOM::Dict, mod::Model, agents::Dict, TO::TimerOutput, is_risk::Bool)
    TO_local = TimerOutput()

    # -------------------------------
    # 1) Compute ADMM penalty terms
    # -------------------------------
    @timeit TO_local "Compute ADMM penalty terms" begin
        # EOM (market) terms: 3D arrays over (jh, jd, jy)
        mod.ext[:parameters][:g_bar] = results["g"][m][end] .- (1/(EOM["nAgents"] + 1)) .* ADMM["Imbalances"]["EOM"][end]
        mod.ext[:parameters][:λ_EOM] = results["λ"]["EOM"][end]
        mod.ext[:parameters][:ρ_EOM] = ADMM["ρ"]["EOM"][end]
        if m in agents[:Cons] || m in agents[:GensAO]
            local_pairs = m in agents[:Cons] ? [(m, g) for g in agents[:GensAO]] : [(c, m) for c in agents[:Cons]]
            for pair in local_pairs
                mod.ext[:parameters][:premium_AO][pair] = results["AO_premium"][pair][end]
                mod.ext[:parameters][:g_bar_AO][pair] = results["D_AO"][m][pair][end] -
                    (1/(length(agents[:AO]) + 1)) * ADMM["Imbalances"]["AO"][pair][end]
                mod.ext[:parameters][:ρ_AO][pair] = ADMM["ρ"]["AO"][pair][end]
                mod.ext[:parameters][:λ_EOM_scenario_average] = results["λ"]["EOMaveragedforAO"][end]
            end
        end
    end

    # -------------------------------
    # 2) Solve agent problem
    # -------------------------------
    if m in agents[:Gen]
        @timeit TO_local "Solve generator problems" begin
            if m in agents[:GensAO]
                solve_generator_agent_AO!(mod, m, is_risk)  
            else
                solve_generator_agent_EOM!(mod,m, is_risk)       
            end   
        end
    elseif m in agents[:Cons]
        @timeit TO_local "Solve consumer problems" begin
            solve_consumer_agent_AO!(mod, m, is_risk)
        end
    end

    # Stop immediately if solver didn't produce a feasible point (otherwise value() -> NaN -> NaN prices next ADMM iter).
    term = termination_status(mod)
    prim = primal_status(mod)
    if !(prim == MOI.FEASIBLE_POINT || term in (MOI.OPTIMAL, MOI.LOCALLY_SOLVED))
        error("Agent $m failed AO solve: termination_status=$term, primal_status=$prim")
    end


    # -------------------------------
    # 3) Query results
    # -------------------------------
    @timeit TO_local "Query results" begin
        # EOM decision (3D: jh, jd, jy)
        g_val = Array(value.(mod.ext[:variables][:g]))
        if any(isnan, g_val)
            error("Agent $m produced NaN values for g in AO; termination_status=$(termination_status(mod)), primal_status=$(primal_status(mod))")
        end
        push!(results["g"][m], g_val)

        if m in agents[:Cons]

            push!(results["d_ELA"][m], Array(value.(mod.ext[:variables][:d_ELA])))
            push!(results["d_VOLL"][m], Array(value.(mod.ext[:variables][:d_VOLL])))
            push!(results["d_ELA_max"][m], Array(mod.ext[:timeseries][:d_ELA_max]))  # parameters, so no value()
            push!(results["d_VOLL_max"][m], Array(mod.ext[:timeseries][:d_VOLL_max]))
            push!(results["ch"][m], Array(value.(mod.ext[:variables][:ch])))
            push!(results["dis"][m], Array(value.(mod.ext[:variables][:dis])))
            push!(results["gpv"][m], Array(value.(mod.ext[:variables][:gpv])))
            push!(results["pv_cap"][m], value(mod.ext[:variables][:pv_cap]))
            push!(results["storage_cap"][m], value(mod.ext[:variables][:storage_cap]))
            push!(results["inverter_cap_pv"][m], value(mod.ext[:variables][:inverter_cap_pv]))
            push!(results["inverter_cap_s"][m], value(mod.ext[:variables][:inverter_cap_s]))


            local_pairs = [(m, g) for g in agents[:GensAO]]
            D_AO    = mod.ext[:variables][:D_AO]
            W        = mod.ext[:parameters][:W]         # 2D weights [jd, jy]

            for pair in local_pairs
                dao = value(D_AO[pair])
                push!(results["D_AO"][m][pair], dao)
            end
        end

        if m in agents[:Gen]
        push!(results["cap"][m], value(mod.ext[:variables][:cap]))
            if m in agents[:GensAO]
                local_pairs = [(c, m) for c in agents[:Cons]]
                D_AO  = mod.ext[:variables][:D_AO]

                for pair in local_pairs
                    dao = value(D_AO[pair])
                    push!(results["D_AO"][m][pair], dao)
                end
            end
        end
    end

    # -------------------------------
    # 4) Merge timers
    # -------------------------------
    merge!(TO, TO_local)
end

function ADMM_subroutine_AOPool!(m::String, results::Dict, ADMM::Dict, EOM::Dict, mod::Model, agents::Dict, TO::TimerOutput, is_risk::Bool)
    TO_local = TimerOutput()
    @timeit TO_local "Compute ADMM penalty terms" begin
        mod.ext[:parameters][:g_bar] = results["g"][m][end] .- (1/(EOM["nAgents"] + 1)) .* ADMM["Imbalances"]["EOM"][end]
        mod.ext[:parameters][:λ_EOM] = results["λ"]["EOM"][end]
        mod.ext[:parameters][:ρ_EOM] = ADMM["ρ"]["EOM"][end]
        if m in agents[:Cons] || m in agents[:GensAO]
            n_ao_pool = max(length(agents[:AOPool]), 1)
            imb_s = ADMM["Imbalances"]["AOPool"][end]
            d_last = results["D_AOPool"][m][end]
            mod.ext[:parameters][:g_bar_AOPool] = d_last - (1 / n_ao_pool) * imb_s
            mod.ext[:parameters][:ρ_AOPool] = ADMM["ρ"]["AOPool"][end]
            if m in agents[:Cons]
                mod.ext[:parameters][:AOPool_premium] = results["AOPool_premium"][end]
            end
            if m in agents[:GensAO]
                mod.ext[:parameters][:AOPool_premium_generators][m] = results["AOPool_premium_generators"][m][end]
            end
        end
    end

    if m in agents[:Gen]
        @timeit TO_local "Solve generator problems" begin
            if m in agents[:GensAO]
                solve_generator_agent_AOPool!(mod, m, is_risk)
            else
                solve_generator_agent_EOM!(mod, m, is_risk)
            end
        end
    elseif m in agents[:Cons]
        @timeit TO_local "Solve consumer problems" begin
            solve_consumer_agent_AOPool!(mod, m, is_risk)
        end
    end

    term = termination_status(mod)
    prim = primal_status(mod)
    if !(prim == MOI.FEASIBLE_POINT || term in (MOI.OPTIMAL, MOI.LOCALLY_SOLVED))
        error("Agent $m failed AOPool solve: termination_status=$term, primal_status=$prim")
    end

    @timeit TO_local "Query results" begin
        g_val = Array(value.(mod.ext[:variables][:g]))
        if any(isnan, g_val)
            error("Agent $m produced NaN values for g in AOPool; termination_status=$(termination_status(mod)), primal_status=$(primal_status(mod))")
        end
        push!(results["g"][m], g_val)

        if m in agents[:Cons]
            push!(results["d_ELA"][m], Array(value.(mod.ext[:variables][:d_ELA])))
            push!(results["d_VOLL"][m], Array(value.(mod.ext[:variables][:d_VOLL])))
            push!(results["d_ELA_max"][m], Array(mod.ext[:timeseries][:d_ELA_max]))
            push!(results["d_VOLL_max"][m], Array(mod.ext[:timeseries][:d_VOLL_max]))
            push!(results["ch"][m], Array(value.(mod.ext[:variables][:ch])))
            push!(results["dis"][m], Array(value.(mod.ext[:variables][:dis])))
            push!(results["gpv"][m], Array(value.(mod.ext[:variables][:gpv])))
            push!(results["pv_cap"][m], value(mod.ext[:variables][:pv_cap]))
            push!(results["storage_cap"][m], value(mod.ext[:variables][:storage_cap]))
            push!(results["inverter_cap_pv"][m], value(mod.ext[:variables][:inverter_cap_pv]))
            push!(results["inverter_cap_s"][m], value(mod.ext[:variables][:inverter_cap_s]))
            push!(results["D_AOPool"][m], value(mod.ext[:variables][:D_AOPool]))
        end

        if m in agents[:Gen]
            push!(results["cap"][m], value(mod.ext[:variables][:cap]))
            if m in agents[:GensAO]
                push!(results["D_AOPool"][m], value(mod.ext[:variables][:D_AOPool]))
            end
        end
    end

    merge!(TO, TO_local)
end

function ADMM_subroutine_CfD_AO!(m::String, results::Dict, ADMM::Dict, EOM::Dict, mod::Model, agents::Dict, TO::TimerOutput, is_risk::Bool)
    TO_local = TimerOutput()

    # -------------------------------
    # 1) Compute ADMM penalty terms
    # -------------------------------
    @timeit TO_local "Compute ADMM penalty terms" begin
        # EOM (market) terms: 3D arrays over (jh, jd, jy)
        mod.ext[:parameters][:g_bar] = results["g"][m][end] .- (1/(EOM["nAgents"] + 1)) .* ADMM["Imbalances"]["EOM"][end]
        mod.ext[:parameters][:λ_EOM] = results["λ"]["EOM"][end]
        mod.ext[:parameters][:ρ_EOM] = ADMM["ρ"]["EOM"][end]
        if m in agents[:Cons] || m in agents[:GensCfD]
            local_pairs = m in agents[:Cons] ? [(m, g) for g in agents[:GensCfD]] : [(c, m) for c in agents[:Cons]]
            for pair in local_pairs
                mod.ext[:parameters][:g_bar_CfD][pair] = results["D_CfD"][m][pair][end] -
                    (1/(length(agents[:CfD]) + 1)) * ADMM["Imbalances"]["CfD"][pair][end]
                mod.ext[:parameters][:CfD_contract_value][pair] = results["λ"]["CfD_contract_value"][pair][end]
                mod.ext[:parameters][:CfD_strike_price][pair] = results["λ"]["CfD_strike_price"][pair][end]
                mod.ext[:parameters][:ρ_CfD][pair] = ADMM["ρ"]["CfD"][pair][end]
            end
        end
        if m in agents[:Cons] || m in agents[:GensAO]
            local_pairs = m in agents[:Cons] ? [(m, g) for g in agents[:GensAO]] : [(c, m) for c in agents[:Cons]]
            for pair in local_pairs
                mod.ext[:parameters][:g_bar_AO][pair] = results["D_AO"][m][pair][end] -
                    (1/(length(agents[:AO]) + 1)) * ADMM["Imbalances"]["AO"][pair][end]
                mod.ext[:parameters][:premium_AO][pair] = results["AO_premium"][pair][end]
                mod.ext[:parameters][:ρ_AO][pair] = ADMM["ρ"]["AO"][pair][end]
            end
        end
    end

    # -------------------------------
    # 2) Solve agent problem
    # -------------------------------
    if m in agents[:Gen]
        @timeit TO_local "Solve generator problems" begin
            if m in agents[:GensCfD] && m in agents[:GensAO]
                print("This should not be reached")
            elseif m in agents[:GensCfD]
                solve_generator_agent_CfD!(mod,m, is_risk)
            elseif m in agents[:GensAO]
                solve_generator_agent_AO!(mod,m, is_risk)
            else
                solve_generator_agent_EOM!(mod,m, is_risk)       
            end   
        end
    elseif m in agents[:Cons]
        @timeit TO_local "Solve consumer problems" begin
            solve_consumer_agent_CfD_AO!(mod, m, is_risk)
        end
    end


    # -------------------------------
    # 3) Query results
    # -------------------------------
    @timeit TO_local "Query results" begin
        # EOM decision (3D: jh, jd, jy)
        push!(results["g"][m], Array(value.(mod.ext[:variables][:g])))

        if m in agents[:Cons]

            push!(results["d_ELA"][m], Array(value.(mod.ext[:variables][:d_ELA])))
            push!(results["d_VOLL"][m], Array(value.(mod.ext[:variables][:d_VOLL])))
            push!(results["d_ELA_max"][m], Array(mod.ext[:timeseries][:d_ELA_max]))  # parameters, so no value()
            push!(results["d_VOLL_max"][m], Array(mod.ext[:timeseries][:d_VOLL_max]))
            push!(results["ch"][m], Array(value.(mod.ext[:variables][:ch])))
            push!(results["dis"][m], Array(value.(mod.ext[:variables][:dis])))
            push!(results["gpv"][m], Array(value.(mod.ext[:variables][:gpv])))
            push!(results["pv_cap"][m], value(mod.ext[:variables][:pv_cap]))
            push!(results["storage_cap"][m], value(mod.ext[:variables][:storage_cap]))
            push!(results["inverter_cap_pv"][m], value(mod.ext[:variables][:inverter_cap_pv]))
            push!(results["inverter_cap_s"][m], value(mod.ext[:variables][:inverter_cap_s]))

            local_cfd_pairs = [(m, g) for g in agents[:GensCfD]]
            D_CfD = mod.ext[:variables][:D_CfD]
            for pair in local_cfd_pairs
                push!(results["D_CfD"][m][pair], value(D_CfD[pair]))
            end
            local_ao_pairs = [(m, g) for g in agents[:GensAO]]
            D_AO = mod.ext[:variables][:D_AO]
            for pair in local_ao_pairs
                push!(results["D_AO"][m][pair], value(D_AO[pair]))
            end
        end

        if m in agents[:Gen]
            push!(results["cap"][m], value(mod.ext[:variables][:cap]))
            if m in agents[:GensCfD]
                local_pairs = [(c, m) for c in agents[:Cons]]
                D_CfD = mod.ext[:variables][:D_CfD]
                for pair in local_pairs
                    push!(results["D_CfD"][m][pair], value(D_CfD[pair]))
                end
            elseif m in agents[:GensAO]
                local_pairs = [(c, m) for c in agents[:Cons]]
                D_AO = mod.ext[:variables][:D_AO]
                for pair in local_pairs
                    push!(results["D_AO"][m][pair], value(D_AO[pair]))
                end
            end
        end
    end

    # -------------------------------
    # 4) Merge timers
    # -------------------------------
    merge!(TO, TO_local)
end

function ADMM_subroutine_CfDPool_AO!(m::String, results::Dict, ADMM::Dict, EOM::Dict, mod::Model, agents::Dict, TO::TimerOutput, is_risk::Bool, global_AF_dict::Dict)
    TO_local = TimerOutput()
    @timeit TO_local "Compute ADMM penalty terms" begin
        mod.ext[:parameters][:g_bar] = results["g"][m][end] .- (1/(EOM["nAgents"] + 1)) .* ADMM["Imbalances"]["EOM"][end]
        mod.ext[:parameters][:λ_EOM] = results["λ"]["EOM"][end]
        mod.ext[:parameters][:ρ_EOM] = ADMM["ρ"]["EOM"][end]
        if m in agents[:Cons] || m in agents[:GensCfD]
            mapped_profile = if m in agents[:GensCfD]
                results["D_CfDPool"][m][end] .* global_AF_dict[m]
            else
                results["D_CfDPool"][m][end] .* results["AF_CfDPool_factor"][end]
            end
            mod.ext[:parameters][:g_bar_CfDPool] = mapped_profile .- (1 / max(length(agents[:CfD]), 1)) .* ADMM["Imbalances"]["CfDPool"][end]
            mod.ext[:parameters][:CfDPool_contract_value] = results["λ"]["CfDPool_contract_value"][end]
            mod.ext[:parameters][:CfDPool_strike_price] = results["λ"]["CfDPool_strike_price"][end]
            mod.ext[:timeseries][:AF_CfDPool] = results["AF_CfDPool_factor"][end]
            mod.ext[:parameters][:ρ_CfDPool] = ADMM["ρ"]["CfDPool"][end]
        end
        if m in agents[:Cons] || m in agents[:GensAO]
            local_pairs = m in agents[:Cons] ? [(m, g) for g in agents[:GensAO]] : [(c, m) for c in agents[:Cons]]
            for pair in local_pairs
                mod.ext[:parameters][:premium_AO][pair] = results["AO_premium"][pair][end]
                mod.ext[:parameters][:g_bar_AO][pair] = results["D_AO"][m][pair][end] -
                    (1/(length(agents[:AO]) + 1)) * ADMM["Imbalances"]["AO"][pair][end]
                mod.ext[:parameters][:ρ_AO][pair] = ADMM["ρ"]["AO"][pair][end]
                mod.ext[:parameters][:λ_EOM_scenario_average] = results["λ"]["EOMaveragedforAO"][end]
            end
        end
    end

    if m in agents[:Gen]
        @timeit TO_local "Solve generator problems" begin
            if m in agents[:GensCfD]
                solve_generator_agent_CfDPool!(mod, m, is_risk)
            elseif m in agents[:GensAO]
                solve_generator_agent_AO!(mod, m, is_risk)
            else
                solve_generator_agent_EOM!(mod, m, is_risk)
            end
        end
    elseif m in agents[:Cons]
        @timeit TO_local "Solve consumer problems" begin
            solve_consumer_agent_CfDPool_AO!(mod, m, is_risk)
        end
    end

    term = termination_status(mod)
    prim = primal_status(mod)
    if !(prim == MOI.FEASIBLE_POINT || term in (MOI.OPTIMAL, MOI.LOCALLY_SOLVED))
        error("Agent $m failed CfDPool+AO solve: termination_status=$term, primal_status=$prim")
    end

    @timeit TO_local "Query results" begin
        g_val = Array(value.(mod.ext[:variables][:g]))
        if any(isnan, g_val)
            error("Agent $m produced NaN values for g in CfDPool+AO; termination_status=$(termination_status(mod)), primal_status=$(primal_status(mod))")
        end
        push!(results["g"][m], g_val)

        if m in agents[:Cons]
            push!(results["d_ELA"][m], Array(value.(mod.ext[:variables][:d_ELA])))
            push!(results["d_VOLL"][m], Array(value.(mod.ext[:variables][:d_VOLL])))
            push!(results["d_ELA_max"][m], Array(mod.ext[:timeseries][:d_ELA_max]))
            push!(results["d_VOLL_max"][m], Array(mod.ext[:timeseries][:d_VOLL_max]))
            push!(results["ch"][m], Array(value.(mod.ext[:variables][:ch])))
            push!(results["dis"][m], Array(value.(mod.ext[:variables][:dis])))
            push!(results["gpv"][m], Array(value.(mod.ext[:variables][:gpv])))
            push!(results["pv_cap"][m], value(mod.ext[:variables][:pv_cap]))
            push!(results["storage_cap"][m], value(mod.ext[:variables][:storage_cap]))
            push!(results["inverter_cap_pv"][m], value(mod.ext[:variables][:inverter_cap_pv]))
            push!(results["inverter_cap_s"][m], value(mod.ext[:variables][:inverter_cap_s]))
            D_CfDPool = mod.ext[:variables][:D_CfDPool]
            push!(results["D_CfDPool"][m], value(D_CfDPool))
            local_pairs = [(m, g) for g in agents[:GensAO]]
            D_AO = mod.ext[:variables][:D_AO]
            for pair in local_pairs
                push!(results["D_AO"][m][pair], value(D_AO[pair]))
            end
        end

        if m in agents[:Gen]
            push!(results["cap"][m], value(mod.ext[:variables][:cap]))
            if m in agents[:GensCfD]
                D_CfDPool = mod.ext[:variables][:D_CfDPool]
                push!(results["D_CfDPool"][m], value(D_CfDPool))
            elseif m in agents[:GensAO]
                local_pairs = [(c, m) for c in agents[:Cons]]
                D_AO = mod.ext[:variables][:D_AO]
                for pair in local_pairs
                    push!(results["D_AO"][m][pair], value(D_AO[pair]))
                end
            end
        end
    end

    merge!(TO, TO_local)
end

function ADMM_subroutine_CfD_AOPool!(m::String, results::Dict, ADMM::Dict, EOM::Dict, mod::Model, agents::Dict, TO::TimerOutput, is_risk::Bool)
    TO_local = TimerOutput()
    @timeit TO_local "Compute ADMM penalty terms" begin
        mod.ext[:parameters][:g_bar] = results["g"][m][end] .- (1/(EOM["nAgents"] + 1)) .* ADMM["Imbalances"]["EOM"][end]
        mod.ext[:parameters][:λ_EOM] = results["λ"]["EOM"][end]
        mod.ext[:parameters][:ρ_EOM] = ADMM["ρ"]["EOM"][end]
        if m in agents[:Cons] || m in agents[:GensCfD]
            local_pairs = m in agents[:Cons] ? [(m, g) for g in agents[:GensCfD]] : [(c, m) for c in agents[:Cons]]
            for pair in local_pairs
                mod.ext[:parameters][:g_bar_CfD][pair] = results["D_CfD"][m][pair][end] -
                    (1/(length(agents[:CfD]) + 1)) * ADMM["Imbalances"]["CfD"][pair][end]
                mod.ext[:parameters][:CfD_contract_value][pair] = results["λ"]["CfD_contract_value"][pair][end]
                mod.ext[:parameters][:CfD_strike_price][pair] = results["λ"]["CfD_strike_price"][pair][end]
                mod.ext[:parameters][:ρ_CfD][pair] = ADMM["ρ"]["CfD"][pair][end]
            end
        end
        if m in agents[:Cons] || m in agents[:GensAO]
            n_ao_pool = max(length(agents[:AOPool]), 1)
            imb_s = ADMM["Imbalances"]["AOPool"][end]
            d_last = results["D_AOPool"][m][end]
            mod.ext[:parameters][:g_bar_AOPool] = d_last - (1 / n_ao_pool) * imb_s
            mod.ext[:parameters][:ρ_AOPool] = ADMM["ρ"]["AOPool"][end]
            if m in agents[:Cons]
                mod.ext[:parameters][:AOPool_premium] = aopool_mean_generator_premium(results, agents)
            end
            if m in agents[:GensAO]
                mod.ext[:parameters][:AOPool_premium_generators][m] = results["AOPool_premium_generators"][m][end]
            end
        end
    end

    if m in agents[:Gen]
        @timeit TO_local "Solve generator problems" begin
            if m in agents[:GensCfD]
                solve_generator_agent_CfD!(mod, m, is_risk)
            elseif m in agents[:GensAO]
                solve_generator_agent_AOPool!(mod, m, is_risk)
            else
                solve_generator_agent_EOM!(mod, m, is_risk)
            end
        end
    elseif m in agents[:Cons]
        @timeit TO_local "Solve consumer problems" begin
            solve_consumer_agent_CfD_AOPool!(mod, m, is_risk)
        end
    end

    term = termination_status(mod)
    prim = primal_status(mod)
    if !(prim == MOI.FEASIBLE_POINT || term in (MOI.OPTIMAL, MOI.LOCALLY_SOLVED))
        error("Agent $m failed CfD+AOPool solve: termination_status=$term, primal_status=$prim")
    end

    @timeit TO_local "Query results" begin
        g_val = Array(value.(mod.ext[:variables][:g]))
        if any(isnan, g_val)
            error("Agent $m produced NaN values for g in CfD+AOPool; termination_status=$(termination_status(mod)), primal_status=$(primal_status(mod))")
        end
        push!(results["g"][m], g_val)

        if m in agents[:Cons]
            push!(results["d_ELA"][m], Array(value.(mod.ext[:variables][:d_ELA])))
            push!(results["d_VOLL"][m], Array(value.(mod.ext[:variables][:d_VOLL])))
            push!(results["d_ELA_max"][m], Array(mod.ext[:timeseries][:d_ELA_max]))
            push!(results["d_VOLL_max"][m], Array(mod.ext[:timeseries][:d_VOLL_max]))
            push!(results["ch"][m], Array(value.(mod.ext[:variables][:ch])))
            push!(results["dis"][m], Array(value.(mod.ext[:variables][:dis])))
            push!(results["gpv"][m], Array(value.(mod.ext[:variables][:gpv])))
            push!(results["pv_cap"][m], value(mod.ext[:variables][:pv_cap]))
            push!(results["storage_cap"][m], value(mod.ext[:variables][:storage_cap]))
            push!(results["inverter_cap_pv"][m], value(mod.ext[:variables][:inverter_cap_pv]))
            push!(results["inverter_cap_s"][m], value(mod.ext[:variables][:inverter_cap_s]))
            local_cfd = [(m, g) for g in agents[:GensCfD]]
            D_CfD = mod.ext[:variables][:D_CfD]
            for pair in local_cfd
                push!(results["D_CfD"][m][pair], value(D_CfD[pair]))
            end
            push!(results["D_AOPool"][m], value(mod.ext[:variables][:D_AOPool]))
        end

        if m in agents[:Gen]
            push!(results["cap"][m], value(mod.ext[:variables][:cap]))
            if m in agents[:GensCfD]
                for pair in [(c, m) for c in agents[:Cons]]
                    push!(results["D_CfD"][m][pair], value(mod.ext[:variables][:D_CfD][pair]))
                end
            elseif m in agents[:GensAO]
                push!(results["D_AOPool"][m], value(mod.ext[:variables][:D_AOPool]))
            end
        end
    end

    merge!(TO, TO_local)
end

function ADMM_subroutine_CfDPool_AOPool!(m::String, results::Dict, ADMM::Dict, EOM::Dict, mod::Model, agents::Dict, TO::TimerOutput, is_risk::Bool, global_AF_dict::Dict)
    TO_local = TimerOutput()
    @timeit TO_local "Compute ADMM penalty terms" begin
        mod.ext[:parameters][:g_bar] = results["g"][m][end] .- (1/(EOM["nAgents"] + 1)) .* ADMM["Imbalances"]["EOM"][end]
        mod.ext[:parameters][:λ_EOM] = results["λ"]["EOM"][end]
        mod.ext[:parameters][:ρ_EOM] = ADMM["ρ"]["EOM"][end]
        if m in agents[:Cons] || m in agents[:GensCfD]
            mapped_profile = if m in agents[:GensCfD]
                results["D_CfDPool"][m][end] .* global_AF_dict[m]
            else
                results["D_CfDPool"][m][end] .* results["AF_CfDPool_factor"][end]
            end
            mod.ext[:parameters][:g_bar_CfDPool] = mapped_profile .- (1 / max(length(agents[:CfD]), 1)) .* ADMM["Imbalances"]["CfDPool"][end]
            mod.ext[:parameters][:CfDPool_contract_value] = results["λ"]["CfDPool_contract_value"][end]
            mod.ext[:parameters][:CfDPool_strike_price] = results["λ"]["CfDPool_strike_price"][end]
            mod.ext[:timeseries][:AF_CfDPool] = results["AF_CfDPool_factor"][end]
            mod.ext[:parameters][:ρ_CfDPool] = ADMM["ρ"]["CfDPool"][end]
        end
        if m in agents[:Cons] || m in agents[:GensAO]
            n_ao_pool = max(length(agents[:AOPool]), 1)
            imb_s = ADMM["Imbalances"]["AOPool"][end]
            d_last = results["D_AOPool"][m][end]
            mod.ext[:parameters][:g_bar_AOPool] = d_last - (1 / n_ao_pool) * imb_s
            mod.ext[:parameters][:ρ_AOPool] = ADMM["ρ"]["AOPool"][end]
            if m in agents[:Cons]
                mod.ext[:parameters][:AOPool_premium] = aopool_mean_generator_premium(results, agents)
            end
            if m in agents[:GensAO]
                mod.ext[:parameters][:AOPool_premium_generators][m] = results["AOPool_premium_generators"][m][end]
            end
        end
    end

    if m in agents[:Gen]
        @timeit TO_local "Solve generator problems" begin
            if m in agents[:GensCfD]
                solve_generator_agent_CfDPool!(mod, m, is_risk)
            elseif m in agents[:GensAO]
                solve_generator_agent_AOPool!(mod, m, is_risk)
            else
                solve_generator_agent_EOM!(mod, m, is_risk)
            end
        end
    elseif m in agents[:Cons]
        @timeit TO_local "Solve consumer problems" begin
            solve_consumer_agent_CfDPool_AOPool!(mod, m, is_risk)
        end
    end

    term = termination_status(mod)
    prim = primal_status(mod)
    if !(prim == MOI.FEASIBLE_POINT || term in (MOI.OPTIMAL, MOI.LOCALLY_SOLVED))
        error("Agent $m failed CfDPool+AOPool solve: termination_status=$term, primal_status=$prim")
    end

    @timeit TO_local "Query results" begin
        g_val = Array(value.(mod.ext[:variables][:g]))
        if any(isnan, g_val)
            error("Agent $m produced NaN values for g in CfDPool+AOPool; termination_status=$(termination_status(mod)), primal_status=$(primal_status(mod))")
        end
        push!(results["g"][m], g_val)

        if m in agents[:Cons]
            push!(results["d_ELA"][m], Array(value.(mod.ext[:variables][:d_ELA])))
            push!(results["d_VOLL"][m], Array(value.(mod.ext[:variables][:d_VOLL])))
            push!(results["d_ELA_max"][m], Array(mod.ext[:timeseries][:d_ELA_max]))
            push!(results["d_VOLL_max"][m], Array(mod.ext[:timeseries][:d_VOLL_max]))
            push!(results["ch"][m], Array(value.(mod.ext[:variables][:ch])))
            push!(results["dis"][m], Array(value.(mod.ext[:variables][:dis])))
            push!(results["gpv"][m], Array(value.(mod.ext[:variables][:gpv])))
            push!(results["pv_cap"][m], value(mod.ext[:variables][:pv_cap]))
            push!(results["storage_cap"][m], value(mod.ext[:variables][:storage_cap]))
            push!(results["inverter_cap_pv"][m], value(mod.ext[:variables][:inverter_cap_pv]))
            push!(results["inverter_cap_s"][m], value(mod.ext[:variables][:inverter_cap_s]))
            push!(results["D_CfDPool"][m], value(mod.ext[:variables][:D_CfDPool]))
            push!(results["D_AOPool"][m], value(mod.ext[:variables][:D_AOPool]))
        end

        if m in agents[:Gen]
            push!(results["cap"][m], value(mod.ext[:variables][:cap]))
            if m in agents[:GensCfD]
                push!(results["D_CfDPool"][m], value(mod.ext[:variables][:D_CfDPool]))
            elseif m in agents[:GensAO]
                push!(results["D_AOPool"][m], value(mod.ext[:variables][:D_AOPool]))
            end
        end
    end

    merge!(TO, TO_local)
end