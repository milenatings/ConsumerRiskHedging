function solve_generator_agent_EOM!(mod::Model, gen_name::String, is_risk::Bool)

    JH        = mod.ext[:sets][:JH]
    JD = mod.ext[:sets][:JD]   # representative days
    JY = mod.ext[:sets][:JY]   # years/scenarios

    g   = mod.ext[:variables][:g]
    cap = mod.ext[:variables][:cap]

    # --- Parameters ---
    A      = mod.ext[:parameters][:A]
    B      = mod.ext[:parameters][:B]  
    IC     = mod.ext[:parameters][:IC]
    λ_EOM       = mod.ext[:parameters][:λ_EOM] 
    g_bar       = mod.ext[:parameters][:g_bar]  
    ρ_EOM       = mod.ext[:parameters][:ρ_EOM] 
    AF     = mod.ext[:timeseries][:AF]
    C      = mod.ext[:parameters][:C]  
    P           = mod.ext[:parameters][:P] # probability of each scenario 
    W           = mod.ext[:parameters][:W] # weights for representative days [jd, jy]   


     # Start objective terms
    profit_EOM = mod.ext[:expressions][:profit_EOM] = @expression(mod, [jy = JY], 
        - sum(W[jd, jy] * A[1]/2 * g[jh, jd, jy]^2 for jh in JH, jd in JD)
        - sum(W[jd, jy] * B[jy] * g[jh, jd, jy] for jh in JH, jd in JD)
        - IC * cap
        + sum(W[jd, jy] * λ_EOM[jh, jd, jy] * g[jh, jd, jy] for jh in JH, jd in JD)
    )
    #penalty_EOM = mod.ext[:expressions][:penalty_EOM] = @expression(mod,  sum(ρ_EOM/2 * W[jd, jy] * (g[jh, jd, jy] - g_bar[jh, jd, jy])^2 for jh in JH, jd in JD, jy in JY))
    penalty_EOM = mod.ext[:expressions][:penalty_EOM] = @expression(mod, ρ_EOM/2 * (sum(W[jd, jy] * g[jh, jd, jy]^2 for jh in JH, jd in JD, jy in JY) - 2 * sum(W[jd, jy] * g[jh, jd, jy]* g_bar[jh, jd, jy] for jh in JH, jd in JD, jy in JY )))

    if is_risk
        γ           = mod.ext[:parameters][:γ] # weight of expected revenues and CVAR
        β           = mod.ext[:parameters][:β] # risk aversion parametrization

        # Risk-related variables and expressions
        α = mod.ext[:variables][:α]
        u = mod.ext[:variables][:u]

        CVAR = mod.ext[:expressions][:CVAR] = @expression(mod,
            α - ((1/β) * sum(P[jy] * u[jy] for jy in JY))
        )

        # Objective with risk aversion
        mod.ext[:objective] = @objective(mod, Max,
            γ * sum(P[jy] * profit_EOM[jy] for jy in JY) + (1 - γ) * CVAR
            - penalty_EOM
        )
        if γ < 1
            for jy in JY
                delete(mod, mod.ext[:constraints][:VAR_threshold][jy])
            end
                
            # CVAR constraint
            mod.ext[:constraints][:VAR_threshold] = @constraint(mod, [jy = JY],
            α - profit_EOM[jy] <= u[jy] )
        end
        
    else
        # Objective without risk aversion
        mod.ext[:objective] = @objective(mod, Max,
            sum(P[jy] * profit_EOM[jy] for jy in JY)
            - penalty_EOM
        )
    end
    
    optimize!(mod)
    #=
    println("Termination status Generator: ", gen_name, termination_status(mod))
    println("Primal status: ", primal_status(mod))
    println("Dual status: ", dual_status(mod))
    try 
        obj = objective_value(mod) 
        println("Objective value: ", obj) 
    catch e 
        @warn "objective_value not available: $e" 
    end 
    if primal_status(mod) == MOI.FEASIBLE_POINT || termination_status(mod) in (MOI.OPTIMAL, MOI.LOCALLY_SOLVED)
        #println("α value: ", value(mod.ext[:variables][:α])) 
        #println("u values: ", [value(mod.ext[:variables][:u][jy]) for jy in JY])
        println("profit values EOM: ", [value(profit_EOM[jy]) for jy in JY])
        #println("profit values contract: ", [value(profit_contract[jy]) for jy in JY])
        #println("Penalty EOM", penalty_EOM)
        #println("Penalty contract", penalty_contract)
    else 
        @warn "No primal: don't call value() — inspect variable bounds." 
        for v in [mod.ext[:variables][:α], first(mod.ext[:variables][:g])] 
            println("Variable bounds for $(v): ", JuMP.lower_bound(v), " to ", JuMP.upper_bound(v)) 
        end 
    end
=#
    return mod
end

function solve_generator_agent_CfD!(mod::Model, gen_name::String, is_risk::Bool)
    JH        = mod.ext[:sets][:JH]
    JD = mod.ext[:sets][:JD]   # representative days
    JY = mod.ext[:sets][:JY]   # years/scenarios

    CfD_PAIRS = mod.ext[:sets][:CfD_PAIRS]
    local_CfD_PAIRS = [(c, g) for (c, g) in CfD_PAIRS if g == gen_name]


    g   = mod.ext[:variables][:g]
    cap = mod.ext[:variables][:cap]

    # --- Parameters ---
    A      = mod.ext[:parameters][:A]
    B      = mod.ext[:parameters][:B]  
    IC     = mod.ext[:parameters][:IC] 
    λ_EOM       = mod.ext[:parameters][:λ_EOM] 
    g_bar       = mod.ext[:parameters][:g_bar] 
    g_bar_CfD    = mod.ext[:parameters][:g_bar_CfD] 
    ρ_EOM       = mod.ext[:parameters][:ρ_EOM] 
    ρ_CfD        = mod.ext[:parameters][:ρ_CfD] 
    AF     = mod.ext[:timeseries][:AF]
    C      = mod.ext[:parameters][:C]  
    P           = mod.ext[:parameters][:P] # probability of each scenario 
    W           = mod.ext[:parameters][:W] # weights for representative days [jd, jy]   

    CfD_AF = mod.ext[:timeseries][:CfD_AF]
    CfD_strike_price = mod.ext[:parameters][:CfD_strike_price]

     # Start objective terms
    profit_EOM = mod.ext[:expressions][:profit_EOM] = @expression(mod, [jy = JY], 
        - sum(W[jd, jy] * A[1]/2 * g[jh, jd, jy]^2 for jh in JH, jd in JD)
        - sum(W[jd, jy] * B[jy] * g[jh, jd, jy] for jh in JH, jd in JD)
        - IC * cap
        + sum(W[jd, jy] * λ_EOM[jh, jd, jy] * g[jh, jd, jy] for jh in JH, jd in JD)
    )
    #penalty_EOM = mod.ext[:expressions][:penalty_EOM] = @expression(mod,  sum(ρ_EOM/2 * W[jd, jy] * (g[jh, jd, jy] - g_bar[jh, jd, jy])^2 for jh in JH, jd in JD, jy in JY))
    penalty_EOM = mod.ext[:expressions][:penalty_EOM] = @expression(mod, ρ_EOM/2 * (sum(W[jd, jy] * g[jh, jd, jy]^2 for jh in JH, jd in JD, jy in JY) - 2 * sum(W[jd, jy] * g[jh, jd, jy]* g_bar[jh, jd, jy] for jh in JH, jd in JD, jy in JY )))

    D_CfD      = mod.ext[:variables][:D_CfD]
    profit_CfD = mod.ext[:expressions][:profitCfDutility] = @expression(mod, [jy = JY], sum(W[jd, jy] * ((CfD_strike_price[(c, g)] - λ_EOM[jh, jd, jy]) * D_CfD[(c, g)] * CfD_AF[(c, g)][jh, jd, jy]) for jh in JH, jd in JD, (c, g) in local_CfD_PAIRS))
    penalty_CfD = mod.ext[:expressions][:penalty_CfD] = @expression(mod, sum(ρ_CfD[(c, g)]/2 * (D_CfD[(c, g)] - g_bar_CfD[(c, g)])^2 for (c, g) in local_CfD_PAIRS))


    if is_risk
        γ           = mod.ext[:parameters][:γ] # weight of expected revenues and CVAR
        β           = mod.ext[:parameters][:β] # risk aversion parametrization

        # Risk-related variables and expressions
        α = mod.ext[:variables][:α]
        u = mod.ext[:variables][:u]

        CVAR = mod.ext[:expressions][:CVAR] = @expression(mod,
            α - ((1/β) * sum(P[jy] * u[jy] for jy in JY))
        )

        # Objective with risk aversion
        mod.ext[:objective] = @objective(mod, Max,
            γ * sum(P[jy] * (profit_EOM[jy] + profit_CfD[jy]) for jy in JY) +  (1 - γ) * CVAR
            - penalty_EOM
            - penalty_CfD
        )
        if γ < 1
            for jy in JY
                delete(mod, mod.ext[:constraints][:VAR_threshold][jy])
            end
            
            # CVAR constraint
            mod.ext[:constraints][:VAR_threshold] = @constraint(mod, [jy = JY],
            α - (profit_EOM[jy] + profit_CfD[jy]) <= u[jy])
        end

    else
        # Objective without risk aversion
        mod.ext[:objective] = @objective(mod, Max,
            sum(P[jy] * (profit_EOM[jy] + profit_CfD[jy])  for jy in JY)
            - penalty_EOM
            - penalty_CfD
        )
    end
 
    
    optimize!(mod)
    #=
    println("Termination status Generator: ", gen_name, termination_status(mod))
    println("Primal status: ", primal_status(mod))
    println("Dual status: ", dual_status(mod))
    try 
        obj = objective_value(mod) 
        println("Objective value: ", obj) 
    catch e 
        @warn "objective_value not available: $e" 
    end 
    if primal_status(mod) == MOI.FEASIBLE_POINT || termination_status(mod) in (MOI.OPTIMAL, MOI.LOCALLY_SOLVED)
        #println("α value: ", value(mod.ext[:variables][:α])) 
        #println("u values: ", [value(mod.ext[:variables][:u][jy]) for jy in JY])
        println("profit values EOM: ", [value(profit_EOM[jy]) for jy in JY])
        #println("profit values contract: ", [value(profit_contract[jy]) for jy in JY])
        #println("Penalty EOM", penalty_EOM)
        #println("Penalty contract", penalty_contract)
    else 
        @warn "No primal: don't call value() — inspect variable bounds." 
        for v in [mod.ext[:variables][:α], first(mod.ext[:variables][:g])] 
            println("Variable bounds for $(v): ", JuMP.lower_bound(v), " to ", JuMP.upper_bound(v)) 
        end 
    end
=#
    return mod
end


function solve_generator_agent_CfDPool!(mod::Model, gen_name::String, is_risk::Bool)
    JH = mod.ext[:sets][:JH]
    JD = mod.ext[:sets][:JD]   # representative days
    JY = mod.ext[:sets][:JY]   # years/scenarios

    g   = mod.ext[:variables][:g]
    cap = mod.ext[:variables][:cap]

    # --- Parameters ---
    A      = mod.ext[:parameters][:A]
    B      = mod.ext[:parameters][:B]  
    IC     = mod.ext[:parameters][:IC] 
    λ_EOM       = mod.ext[:parameters][:λ_EOM] 
    CfDPool_strike_price = mod.ext[:parameters][:CfDPool_strike_price]
    g_bar       = mod.ext[:parameters][:g_bar] 
    g_bar_CfDPool    = mod.ext[:parameters][:g_bar_CfDPool] 
    ρ_EOM       = mod.ext[:parameters][:ρ_EOM] 
    ρ_CfDPool        = mod.ext[:parameters][:ρ_CfDPool] 
    AF     = mod.ext[:timeseries][:AF]
    C      = mod.ext[:parameters][:C]  
    P           = mod.ext[:parameters][:P] # probability of each scenario 
    W           = mod.ext[:parameters][:W] # weights for representative days [jd, jy]   

    
     # Start objective terms
    profit_EOM = mod.ext[:expressions][:profit_EOM] = @expression(mod, [jy = JY], 
        - sum(W[jd, jy] * A[1]/2 * g[jh, jd, jy]^2 for jh in JH, jd in JD)
        - sum(W[jd, jy] * B[jy] * g[jh, jd, jy] for jh in JH, jd in JD)
        - IC * cap
        + sum(W[jd, jy] * λ_EOM[jh, jd, jy] * g[jh, jd, jy] for jh in JH, jd in JD)
    )
    #penalty_EOM = mod.ext[:expressions][:penalty_EOM] = @expression(mod,  sum(ρ_EOM/2 * W[jd, jy] * (g[jh, jd, jy] - g_bar[jh, jd, jy])^2 for jh in JH, jd in JD, jy in JY))
    penalty_EOM = mod.ext[:expressions][:penalty_EOM] = @expression(mod, ρ_EOM/2 * (sum(W[jd, jy] * g[jh, jd, jy]^2 for jh in JH, jd in JD, jy in JY) - 2 * sum(W[jd, jy] * g[jh, jd, jy]* g_bar[jh, jd, jy] for jh in JH, jd in JD, jy in JY )))

    D_CfDPool      = mod.ext[:variables][:D_CfDPool]
    profit_CfDPool = mod.ext[:expressions][:profitCfDPoolutility] = @expression(mod, [jy = JY], sum(W[jd, jy] * ((CfDPool_strike_price - λ_EOM[jh, jd, jy]) * D_CfDPool * AF[jh, jd, jy]) for jh in JH, jd in JD))
    af_gen_norm_sq = sum(AF[jh, jd, jy]^2 for jh in JH, jd in JD, jy in JY)
    af_gen_dot_gbar = sum(AF[jh, jd, jy] * g_bar_CfDPool[jh, jd, jy] for jh in JH, jd in JD, jy in JY)
    penalty_CfDPool = mod.ext[:expressions][:penalty_CfDPool] = @expression(mod, ρ_CfDPool/2 * (af_gen_norm_sq * D_CfDPool^2 - 2 * D_CfDPool * af_gen_dot_gbar))


    if is_risk
        γ           = mod.ext[:parameters][:γ] # weight of expected revenues and CVAR
        β           = mod.ext[:parameters][:β] # risk aversion parametrization

        # Risk-related variables and expressions
        α = mod.ext[:variables][:α]
        u = mod.ext[:variables][:u]

        CVAR = mod.ext[:expressions][:CVAR] = @expression(mod,
            α - ((1/β) * sum(P[jy] * u[jy] for jy in JY))
        )

        # Objective with risk aversion
        mod.ext[:objective] = @objective(mod, Max,
            γ * sum(P[jy] * (profit_EOM[jy] + profit_CfDPool[jy]) for jy in JY) +  (1 - γ) * CVAR
            - penalty_EOM
            - penalty_CfDPool
        )
        if γ < 1
            for jy in JY
                delete(mod, mod.ext[:constraints][:VAR_threshold][jy])
            end
            
            # CVAR constraint
            mod.ext[:constraints][:VAR_threshold] = @constraint(mod, [jy = JY],
            α - (profit_EOM[jy] + profit_CfDPool[jy]) <= u[jy])
        end

    else
        # Objective without risk aversion
        mod.ext[:objective] = @objective(mod, Max,
            sum(P[jy] * (profit_EOM[jy] + profit_CfDPool[jy])  for jy in JY)
            - penalty_EOM
            - penalty_CfDPool
        )
    end
    
    optimize!(mod)
    #=
    println("Termination status Generator: ", gen_name, termination_status(mod))
    println("Primal status: ", primal_status(mod))
    println("Dual status: ", dual_status(mod))
    try 
        obj = objective_value(mod) 
        println("Objective value: ", obj) 
    catch e 
        @warn "objective_value not available: $e" 
    end 
    if primal_status(mod) == MOI.FEASIBLE_POINT || termination_status(mod) in (MOI.OPTIMAL, MOI.LOCALLY_SOLVED)
        #println("α value: ", value(mod.ext[:variables][:α])) 
        #println("u values: ", [value(mod.ext[:variables][:u][jy]) for jy in JY])
        println("profit values EOM: ", [value(profit_EOM[jy]) for jy in JY])
        #println("profit values contract: ", [value(profit_contract[jy]) for jy in JY])
        #println("Penalty EOM", penalty_EOM)
        #println("Penalty contract", penalty_contract)
    else 
        @warn "No primal: don't call value() — inspect variable bounds." 
        for v in [mod.ext[:variables][:α], first(mod.ext[:variables][:g])] 
            println("Variable bounds for $(v): ", JuMP.lower_bound(v), " to ", JuMP.upper_bound(v)) 
        end 
    end
=#
    return mod
end


function solve_generator_agent_AOPool!(mod::Model, gen_name::String, is_risk::Bool)
    JH = mod.ext[:sets][:JH]
    JD = mod.ext[:sets][:JD]
    JY = mod.ext[:sets][:JY]

    g   = mod.ext[:variables][:g]
    cap = mod.ext[:variables][:cap]

    A      = mod.ext[:parameters][:A]
    B      = mod.ext[:parameters][:B]
    IC     = mod.ext[:parameters][:IC]
    λ_EOM       = mod.ext[:parameters][:λ_EOM]
    λ_AO        = mod.ext[:parameters][:λ_AO]
    prem_g      = mod.ext[:parameters][:AOPool_premium_generators][gen_name]
    g_bar       = mod.ext[:parameters][:g_bar]
    g_bar_AOPool = mod.ext[:parameters][:g_bar_AOPool]
    ρ_EOM       = mod.ext[:parameters][:ρ_EOM]
    ρ_AOPool    = mod.ext[:parameters][:ρ_AOPool]
    AF     = mod.ext[:timeseries][:AF]
    C      = mod.ext[:parameters][:C]
    P           = mod.ext[:parameters][:P]
    W           = mod.ext[:parameters][:W]

    profit_EOM = mod.ext[:expressions][:profit_EOM] = @expression(mod, [jy = JY],
        - sum(W[jd, jy] * A[1]/2 * g[jh, jd, jy]^2 for jh in JH, jd in JD)
        - sum(W[jd, jy] * B[jy] * g[jh, jd, jy] for jh in JH, jd in JD)
        - IC * cap
        + sum(W[jd, jy] * λ_EOM[jh, jd, jy] * g[jh, jd, jy] for jh in JH, jd in JD)
    )
    penalty_EOM = mod.ext[:expressions][:penalty_EOM] = @expression(mod, ρ_EOM/2 * (sum(W[jd, jy] * g[jh, jd, jy]^2 for jh in JH, jd in JD, jy in JY) - 2 * sum(W[jd, jy] * g[jh, jd, jy]* g_bar[jh, jd, jy] for jh in JH, jd in JD, jy in JY )))

    D_AOPool      = mod.ext[:variables][:D_AOPool]
    AO_payoff_jy = [sum(W[jd,jy] * max(λ_EOM[jh,jd,jy] - λ_AO, 0.0) for jh in JH, jd in JD) / sum(W[jd,jy] for jd in JD) for jy in JY]
    profit_AOPool = mod.ext[:expressions][:profit_AOPool_gen] = @expression(mod, [jy = JY],
        AO_payoff_jy[jy] * (-D_AOPool)
        + prem_g * D_AOPool
    )
    penalty_AOPool = mod.ext[:expressions][:penalty_AOPool_gen] = @expression(mod, ρ_AOPool/2 * (D_AOPool - g_bar_AOPool)^2)

    if is_risk
        γ           = mod.ext[:parameters][:γ]
        β           = mod.ext[:parameters][:β]
        α = mod.ext[:variables][:α]
        u = mod.ext[:variables][:u]
        CVAR = mod.ext[:expressions][:CVAR] = @expression(mod,
            α - ((1/β) * sum(P[jy] * u[jy] for jy in JY))
        )
        mod.ext[:objective] = @objective(mod, Max,
            γ * sum(P[jy] * (profit_EOM[jy] + profit_AOPool[jy]) for jy in JY) +  (1 - γ) * CVAR
            - penalty_EOM
            - penalty_AOPool
        )
        if γ < 1
            for jy in JY
                delete(mod, mod.ext[:constraints][:VAR_threshold][jy])
            end
            mod.ext[:constraints][:VAR_threshold] = @constraint(mod, [jy = JY],
            α - (profit_EOM[jy] + profit_AOPool[jy]) <= u[jy])
        end
    else
        mod.ext[:objective] = @objective(mod, Max,
            sum(P[jy] * (profit_EOM[jy] + profit_AOPool[jy])  for jy in JY)
            - penalty_EOM
            - penalty_AOPool
        )
    end

    optimize!(mod)
    return mod
end


function solve_generator_agent_AO!(mod::Model, gen_name::String, is_risk::Bool)

    JH        = mod.ext[:sets][:JH]
    JD = mod.ext[:sets][:JD]   # representative days
    JY = mod.ext[:sets][:JY]   # years/scenarios

    AO_PAIRS = mod.ext[:sets][:AO_PAIRS]
    local_AO_PAIRS = [(c, g) for (c, g) in AO_PAIRS if g == gen_name]

    g   = mod.ext[:variables][:g]
    cap = mod.ext[:variables][:cap]

    # --- Parameters ---
    A      = mod.ext[:parameters][:A]
    B      = mod.ext[:parameters][:B]  
    IC     = mod.ext[:parameters][:IC] 
    λ_EOM       = mod.ext[:parameters][:λ_EOM] 
    λ_AO        = mod.ext[:parameters][:λ_AO] # strike price fixed exogenously
    λ_avg       = mod.ext[:parameters][:λ_EOM_scenario_average]
    g_bar       = mod.ext[:parameters][:g_bar] 
    g_bar_AO    = mod.ext[:parameters][:g_bar_AO] 
    premium_AO  = mod.ext[:parameters][:premium_AO] #this is adjusted every iteration
    ρ_EOM       = mod.ext[:parameters][:ρ_EOM] 
    ρ_AO        = mod.ext[:parameters][:ρ_AO] 
    AF     = mod.ext[:timeseries][:AF]
    C      = mod.ext[:parameters][:C]  
    P           = mod.ext[:parameters][:P] # probability of each scenario 
    W           = mod.ext[:parameters][:W] # weights for representative days [jd, jy]   

    
     # Start objective terms
    profit_EOM = mod.ext[:expressions][:profit_EOM] = @expression(mod, [jy = JY], 
        - sum(W[jd, jy] * A[1]/2 * g[jh, jd, jy]^2 for jh in JH, jd in JD)
        - sum(W[jd, jy] * B[jy] * g[jh, jd, jy] for jh in JH, jd in JD)
        - IC * cap
        + sum(W[jd, jy] * λ_EOM[jh, jd, jy] * g[jh, jd, jy] for jh in JH, jd in JD)
    )
    #penalty_EOM = mod.ext[:expressions][:penalty_EOM] = @expression(mod,  sum(ρ_EOM/2 * W[jd, jy] * (g[jh, jd, jy] - g_bar[jh, jd, jy])^2 for jh in JH, jd in JD, jy in JY))
    penalty_EOM = mod.ext[:expressions][:penalty_EOM] = @expression(mod, ρ_EOM/2 * (sum(W[jd, jy] * g[jh, jd, jy]^2 for jh in JH, jd in JD, jy in JY) - 2 * sum(W[jd, jy] * g[jh, jd, jy]* g_bar[jh, jd, jy] for jh in JH, jd in JD, jy in JY )))

    D_AO      = mod.ext[:variables][:D_AO]
    # AO payoff (per unit): same as consumer — when λ_avg > λ_AO generator pays this to consumer. Generator D_AO ≥ 0 (quantity sold).
    #AO_payoff = [max((λ_avg[jy] - λ_AO), 0.0) for jy in JY]
    #AO_payoff = [max((λ_EOM[jh, jd, jy] - λ_AO), 0.0) for jh in JH, jd in JD, jy in JY]
    AO_payoff_jy = [sum(W[jd,jy] * max(λ_EOM[jh,jd,jy] - λ_AO, 0.0) for jh in JH, jd in JD) / sum(W[jd,jy] for jd in JD) for jy in JY]
    # Generator profit_AO = premium*D_AO - payoff*D_AO = (premium - payoff)*D_AO (D_AO positive).
    profit_AO = mod.ext[:expressions][:profitAOutility] = @expression(mod, [jy = JY], sum(AO_payoff_jy[jy] * -D_AO[(c,g)] + premium_AO[(c,g)] * D_AO[(c,g)]  for (c, g) in local_AO_PAIRS))
    # ADMM penalty: penalize deviation from consensus g_bar (same sign convention as D_AO).
    penalty_AO = mod.ext[:expressions][:penalty_AO] = @expression(mod, sum(ρ_AO[(c, g)]/2 * (D_AO[(c, g)] - g_bar_AO[(c, g)])^2 for (c, g) in local_AO_PAIRS))


    if is_risk
        γ           = mod.ext[:parameters][:γ] # weight of expected revenues and CVAR
        β           = mod.ext[:parameters][:β] # risk aversion parametrization

        # Risk-related variables and expressions
        α = mod.ext[:variables][:α]
        u = mod.ext[:variables][:u]

        CVAR = mod.ext[:expressions][:CVAR] = @expression(mod,
            α - ((1/β) * sum(P[jy] * u[jy] for jy in JY))
        )

        # Objective with risk aversion
        mod.ext[:objective] = @objective(mod, Max,
            γ * sum(P[jy] * (profit_EOM[jy] + profit_AO[jy]) for jy in JY) +  (1 - γ) * CVAR
            - penalty_EOM
            - penalty_AO
        )
        if γ < 1
            for jy in JY
                delete(mod, mod.ext[:constraints][:VAR_threshold][jy])
            end
            
            # CVAR constraint
            mod.ext[:constraints][:VAR_threshold] = @constraint(mod, [jy = JY],
            α - (profit_EOM[jy] + profit_AO[jy]) <= u[jy])
        end

    else
        # Objective without risk aversion
        mod.ext[:objective] = @objective(mod, Max,
            sum(P[jy] * (profit_EOM[jy] + profit_AO[jy])  for jy in JY)
            - penalty_EOM
            - penalty_AO
        )
    end
 
    
    optimize!(mod)
#=
    println("Termination status Generator: ", gen_name, termination_status(mod))
    println("Primal status: ", primal_status(mod))
    println("Dual status: ", dual_status(mod))
    try 
        obj = objective_value(mod) 
        println("Objective value: ", obj) 
    catch e 
        @warn "objective_value not available: $e" 
    end 
    if primal_status(mod) == MOI.FEASIBLE_POINT || termination_status(mod) in (MOI.OPTIMAL, MOI.LOCALLY_SOLVED)
        println("profit values EOM: ", [value(profit_EOM[jy]) for jy in JY])
    else 
        @warn "No primal: don't call value() — inspect variable bounds." 
        for v in [mod.ext[:variables][:α], first(mod.ext[:variables][:g])] 
            println("Variable bounds for $(v): ", JuMP.lower_bound(v), " to ", JuMP.upper_bound(v)) 
        end 
    end
    =#
    return mod
end
