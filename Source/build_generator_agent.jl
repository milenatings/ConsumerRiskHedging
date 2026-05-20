function build_generator_agent_EOM!(mod::Model, is_risk::Bool)
    # Extract sets
    JH = mod.ext[:sets][:JH]   # hours
    JD = mod.ext[:sets][:JD]   # representative days
    JY = mod.ext[:sets][:JY]   # years/scenarios

    # Extract time series data
    AC = mod.ext[:timeseries][:AC]
    AF = mod.ext[:timeseries][:AF]   # now should be indexed [jh, jd, jy]

    # Extract parameters
    A      = mod.ext[:parameters][:A] 
    B      = mod.ext[:parameters][:B]  
    C      = mod.ext[:parameters][:C]
    IC     = mod.ext[:parameters][:IC]
    λ_EOM       = mod.ext[:parameters][:λ_EOM] 
    g_bar       = mod.ext[:parameters][:g_bar] 
    ρ_EOM       = mod.ext[:parameters][:ρ_EOM] 

    P           = mod.ext[:parameters][:P] # probability of each scenario 
    W           = mod.ext[:parameters][:W] # weights for representative days [jd, jy]   

    # Variables
    g   = mod.ext[:variables][:g]   = @variable(mod, [jh=JH, jd=JD, jy=JY], lower_bound=0, base_name="generation")
    cap = mod.ext[:variables][:cap] = @variable(mod, lower_bound=0, base_name="capacity")


    # Start objective terms
    profit_EOM = mod.ext[:expressions][:profit_EOM] = @expression(mod, [jy = JY], 0)
    penalty_EOM = mod.ext[:expressions][:penalty_EOM] = @expression(mod, ρ_EOM/2 * (sum(W[jd, jy] * g[jh, jd, jy]^2 for jh in JH, jd in JD, jy in JY) - 2 * sum(W[jd, jy] * g[jh, jd, jy]* g_bar[jh, jd, jy] for jh in JH, jd in JD, jy in JY )))

    if is_risk
        γ           = mod.ext[:parameters][:γ] # weight of expected revenues and CVAR
        β           = mod.ext[:parameters][:β] # risk aversion parametrization

        # Risk-related variables and expressions
        α = mod.ext[:variables][:α] = @variable(mod, base_name = "VAR")
        u = mod.ext[:variables][:u] = @variable(mod, [jy = JY], lower_bound = 0, base_name = "tail profit difference") 

        CVAR = mod.ext[:expressions][:CVAR] = @expression(mod,
            α - ((1/β) * sum(P[jy] * u[jy] for jy in JY))
        )

        # Objective with risk aversion
        mod.ext[:objective] = @objective(mod, Max,
            0
        )
        if γ < 1
            mod.ext[:constraints][:VAR_threshold] = @constraint(mod, [jy = JY],
                α - profit_EOM[jy] <= u[jy] )
        end  
    else
        # Objective without risk aversion
        mod.ext[:objective] = @objective(mod, Max,
            0
        )
    end

        # Capacity constraints
    mod.ext[:constraints][:cap_limit] = @constraint(mod, [jh in JH, jd in JD, jy in JY],
        g[jh, jd, jy] <= AF[jh, jd, jy] * cap
        #g[jh, jd, jy] <= AF[jh, jd, jy] * C
    )

    mod.ext[:constraints][:cap_investment] = @constraint(mod,
        cap <= C
    )

    return mod
end


function build_generator_agent_CfD!(mod::Model, gen_name::String, data::Dict, global_AF_dict::Dict, is_risk::Bool, CfD_market_active::Bool, CfDPool_market_active::Bool, AOPool_market_active::Bool, AO_market_active::Bool)
    # Extract sets
    JH = mod.ext[:sets][:JH]   # hours
    JD = mod.ext[:sets][:JD]   # representative days
    JY = mod.ext[:sets][:JY]   # years/scenarios
    CfD_PAIRS = mod.ext[:sets][:CfD_PAIRS]
    local_CfD_PAIRS = [(c, g) for (c, g) in CfD_PAIRS if g == gen_name]

    # Extract time series data
    AC = mod.ext[:timeseries][:AC]
    AF = mod.ext[:timeseries][:AF] 

    # Extract parameters
    A      = mod.ext[:parameters][:A] 
    B      = mod.ext[:parameters][:B]  
    C      = mod.ext[:parameters][:C]
    IC     = mod.ext[:parameters][:IC]
    λ_EOM       = mod.ext[:parameters][:λ_EOM] 
    g_bar       = mod.ext[:parameters][:g_bar] 
    ρ_EOM       = mod.ext[:parameters][:ρ_EOM] 
    g_bar_CfD = mod.ext[:parameters][:g_bar_CfD]
    ρ_CfD     = mod.ext[:parameters][:ρ_CfD]

    P           = mod.ext[:parameters][:P] # probability of each scenario 
    W           = mod.ext[:parameters][:W] # weights for representative days [jd, jy]   


    # Variables
    g   = mod.ext[:variables][:g]   = @variable(mod, [jh=JH, jd=JD, jy=JY], lower_bound=0, base_name="generation")
    cap = mod.ext[:variables][:cap] = @variable(mod, lower_bound=0, base_name="capacity")
    # CfD variables
    D_CfD = mod.ext[:variables][:D_CfD] = @variable(mod, [pair in local_CfD_PAIRS], lower_bound=0, base_name="cfd_supply")


    # Start objective terms
    profit_EOM = mod.ext[:expressions][:profit_EOM] = @expression(mod, [jy = JY], 0)
    penalty_EOM = mod.ext[:expressions][:penalty_EOM] = @expression(mod, 0)
    # CfD contributions to objective
    profit_CfD = mod.ext[:expressions][:profit_CfD] = @expression(mod, [jy = JY], 0)
    penalty_CfD = mod.ext[:expressions][:penalty_CfD] = @expression(mod, 0) 

    # Build CfD_AF dictionary
    CfD_AF = Dict(pair => global_AF_dict[gen_name] for pair in local_CfD_PAIRS)
    mod.ext[:timeseries][:CfD_AF] = CfD_AF

    if is_risk
        γ           = mod.ext[:parameters][:γ] # weight of expected revenues and CVAR
        β           = mod.ext[:parameters][:β] # risk aversion parametrization

        # Risk-related variables and expressions
        α = mod.ext[:variables][:α] = @variable(mod, base_name = "VAR")
        u = mod.ext[:variables][:u] = @variable(mod, [jy = JY], lower_bound = 0, base_name = "tail profit difference") 

        CVAR = mod.ext[:expressions][:CVAR] = @expression(mod, 0)

        if γ < 1
            mod.ext[:constraints][:VAR_threshold] = @constraint(mod, [jy = JY], α - (profit_EOM[jy]+profit_CfD[jy]) <= u[jy] )   
        end
    end
    # Objective without risk aversion
    mod.ext[:objective] = @objective(mod, Max, 0)


    # Capacity constraints
    mod.ext[:constraints][:cap_limit] = @constraint(mod, [jh in JH, jd in JD, jy in JY],
        g[jh, jd, jy] <= AF[jh, jd, jy] * cap
        #g[jh, jd, jy] <= AF[jh, jd, jy] * C
    )

    mod.ext[:constraints][:cap_investment] = @constraint(mod,
        cap <= C
    )

    # CfD constraints
    mod.ext[:constraints][:cfd_limit] = @constraint(mod,sum(D_CfD[pair] for pair in local_CfD_PAIRS) <= cap)

    return mod
end


function build_generator_agent_CfDPool!(mod::Model, gen_name::String, data::Dict, global_AF_dict::Dict, is_risk::Bool, CfD_market_active::Bool, CfDPool_market_active::Bool, AOPool_market_active::Bool, AO_market_active::Bool)
    # Extract sets
    JH = mod.ext[:sets][:JH]   # hours
    JD = mod.ext[:sets][:JD]   # representative days
    JY = mod.ext[:sets][:JY]   # years/scenarios

    # Extract time series data
    AC = mod.ext[:timeseries][:AC]
    AF = mod.ext[:timeseries][:AF] 

    # Extract parameters
    A      = mod.ext[:parameters][:A] 
    B      = mod.ext[:parameters][:B]  
    C      = mod.ext[:parameters][:C]
    IC     = mod.ext[:parameters][:IC]
    λ_EOM       = mod.ext[:parameters][:λ_EOM] 
    g_bar       = mod.ext[:parameters][:g_bar] 
    ρ_EOM       = mod.ext[:parameters][:ρ_EOM] 
    g_bar_CfDPool = mod.ext[:parameters][:g_bar_CfDPool]
    ρ_CfDPool     = mod.ext[:parameters][:ρ_CfDPool]

    P           = mod.ext[:parameters][:P] # probability of each scenario 
    W           = mod.ext[:parameters][:W] # weights for representative days [jd, jy]   

    # Variables
    g   = mod.ext[:variables][:g]   = @variable(mod, [jh=JH, jd=JD, jy=JY], lower_bound=0, base_name="generation")
    cap = mod.ext[:variables][:cap] = @variable(mod, lower_bound=0, base_name="capacity")
    D_CfDPool = mod.ext[:variables][:D_CfDPool] = @variable(mod, lower_bound=0, base_name="cfd_pool_supply")

    profit_EOM = mod.ext[:expressions][:profit_EOM] = @expression(mod, [jy = JY], 0)
    penalty_EOM = mod.ext[:expressions][:penalty_EOM] = @expression(mod, 0)
    profit_CfDPool = mod.ext[:expressions][:profitCfDPoolutility] = @expression(mod, [jy = JY], 0)
    penalty_CfDPool = mod.ext[:expressions][:penalty_CfDPool] = @expression(mod, 0) 

    if is_risk
        γ           = mod.ext[:parameters][:γ] # weight of expected revenues and CVAR
        β           = mod.ext[:parameters][:β] # risk aversion parametrization

        # Risk-related variables and expressions
        α = mod.ext[:variables][:α] = @variable(mod, base_name = "VAR")
        u = mod.ext[:variables][:u] = @variable(mod, [jy = JY], lower_bound = 0, base_name = "tail profit difference") 

        CVAR = mod.ext[:expressions][:CVAR] = @expression(mod, 0)

        if γ < 1
            mod.ext[:constraints][:VAR_threshold] = @constraint(mod, [jy = JY], α - (profit_EOM[jy] + profit_CfDPool[jy]) <= u[jy] )   
        end
    end
    # Objective without risk aversion
    mod.ext[:objective] = @objective(mod, Max, 0)

    # Capacity constraints
    mod.ext[:constraints][:cap_limit] = @constraint(mod, [jh in JH, jd in JD, jy in JY],
        g[jh, jd, jy] <= AF[jh, jd, jy] * cap
        #g[jh, jd, jy] <= AF[jh, jd, jy] * C
    )

    mod.ext[:constraints][:cap_investment] = @constraint(mod,
        cap <= C
    )

    # CfD constraints
    mod.ext[:constraints][:cfd_pool_limit] = @constraint(mod, D_CfDPool <= cap) #only offer in the pool can only be offered up to the capacity of the generator

    return mod
end


function build_generator_agent_AO!(mod::Model, gen_name::String, is_risk::Bool)
    # Extract sets 
    JH = mod.ext[:sets][:JH]   # hours
    JD = mod.ext[:sets][:JD]   # representative days
    JY = mod.ext[:sets][:JY]   # years/scenarios

    # Extract time series data
    AC = mod.ext[:timeseries][:AC]
    AF = mod.ext[:timeseries][:AF]   # now should be indexed [jh, jd, jy]

    # Extract parameters
    A      = mod.ext[:parameters][:A] 
    B      = mod.ext[:parameters][:B]  
    C      = mod.ext[:parameters][:C]
    IC     = mod.ext[:parameters][:IC]
    λ_EOM       = mod.ext[:parameters][:λ_EOM] 
    g_bar       = mod.ext[:parameters][:g_bar] 
    ρ_EOM       = mod.ext[:parameters][:ρ_EOM] 

    P           = mod.ext[:parameters][:P] # probability of each scenario 
    W           = mod.ext[:parameters][:W] # weights for representative days [jd, jy]   

    # Variables
    g   = mod.ext[:variables][:g]   = @variable(mod, [jh=JH, jd=JD, jy=JY], lower_bound=0, base_name="generation")
    cap = mod.ext[:variables][:cap] = @variable(mod, lower_bound=0, base_name="capacity")

    #AO additions
    AO_PAIRS = mod.ext[:sets][:AO_PAIRS]
    local_AO_PAIRS = [(c, g) for (c, g) in AO_PAIRS if g == gen_name]
    println("AO market active for generator ", gen_name)
    D_AO      = mod.ext[:variables][:D_AO]    = @variable(mod, [ao_pair = local_AO_PAIRS], lower_bound = 0, base_name="ao_demand") # in GWh; generator D_AO ≥ 0 = quantity sold
    profit_AO = mod.ext[:expressions][:profitAOutility] = @expression(mod, [jy = JY], 0)
    penalty_AO = mod.ext[:expressions][:penalty_AO] = @expression(mod, 0)
    # AO quantity (energy) per scenario cannot exceed cap * (hours in one scenario) = cap * nReprDays * nTimestepsPerDay
    n_hours_per_scenario = length(JH) * length(JD)
    mod.ext[:constraints][:AO_max] = @constraint(mod, [pair in local_AO_PAIRS], D_AO[pair] <= cap * n_hours_per_scenario)

    # Start objective terms
    profit_EOM = mod.ext[:expressions][:profit_EOM] = @expression(mod, [jy = JY], 0 )
    penalty_EOM = mod.ext[:expressions][:penalty_EOM] = @expression(mod, 0)


    if is_risk
        γ           = mod.ext[:parameters][:γ] # weight of expected revenues and CVAR
        β           = mod.ext[:parameters][:β] # risk aversion parametrization

        # Risk-related variables and expressions
        α = mod.ext[:variables][:α] = @variable(mod, base_name = "VAR")
        u = mod.ext[:variables][:u] = @variable(mod, [jy = JY], lower_bound = 0, base_name = "tail profit difference") 

        CVAR = mod.ext[:expressions][:CVAR] = @expression(mod, 0)

        if γ < 1
            mod.ext[:constraints][:VAR_threshold] = @constraint(mod, [jy = JY],
                α - (profit_EOM[jy]+profit_AO[jy]) <= u[jy] )
        end  
    end
    # Objective without risk aversion
    mod.ext[:objective] = @objective(mod, Max,
        0
    )

        # Capacity constraints
    mod.ext[:constraints][:cap_limit] = @constraint(mod, [jh in JH, jd in JD, jy in JY],
        g[jh, jd, jy] <= AF[jh, jd, jy] * cap
        #g[jh, jd, jy] <= AF[jh, jd, jy] * C
    )

    mod.ext[:constraints][:cap_investment] = @constraint(mod,
        cap <= C
    )

    return mod
end


function build_generator_agent_AOPool!(mod::Model, gen_name::String, data::Dict, global_AF_dict::Dict, is_risk::Bool, CfD_market_active::Bool, CfDPool_market_active::Bool, AOPool_market_active::Bool, AO_market_active::Bool)
    JH = mod.ext[:sets][:JH]
    JD = mod.ext[:sets][:JD]
    JY = mod.ext[:sets][:JY]

    AC = mod.ext[:timeseries][:AC]
    AF = mod.ext[:timeseries][:AF]

    A      = mod.ext[:parameters][:A]
    B      = mod.ext[:parameters][:B]
    C      = mod.ext[:parameters][:C]
    IC     = mod.ext[:parameters][:IC]
    λ_EOM       = mod.ext[:parameters][:λ_EOM]
    g_bar       = mod.ext[:parameters][:g_bar]
    ρ_EOM       = mod.ext[:parameters][:ρ_EOM]
    g_bar_AOPool = mod.ext[:parameters][:g_bar_AOPool]
    ρ_AOPool     = mod.ext[:parameters][:ρ_AOPool]

    P           = mod.ext[:parameters][:P]
    W           = mod.ext[:parameters][:W]

    n_hours_per_scenario = length(JH) * length(JD)

    g   = mod.ext[:variables][:g]   = @variable(mod, [jh=JH, jd=JD, jy=JY], lower_bound=0, base_name="generation")
    cap = mod.ext[:variables][:cap] = @variable(mod, lower_bound=0, base_name="capacity")
    D_AOPool = mod.ext[:variables][:D_AOPool] = @variable(mod, lower_bound=0, base_name="ao_pool_supply")

    profit_EOM = mod.ext[:expressions][:profit_EOM] = @expression(mod, [jy = JY], 0)
    penalty_EOM = mod.ext[:expressions][:penalty_EOM] = @expression(mod, 0)
    profit_AOPool = mod.ext[:expressions][:profit_AOPool_gen] = @expression(mod, [jy = JY], 0)
    penalty_AOPool = mod.ext[:expressions][:penalty_AOPool_gen] = @expression(mod, 0)

    if is_risk
        γ           = mod.ext[:parameters][:γ]
        β           = mod.ext[:parameters][:β]
        α = mod.ext[:variables][:α] = @variable(mod, base_name = "VAR")
        u = mod.ext[:variables][:u] = @variable(mod, [jy = JY], lower_bound = 0, base_name = "tail profit difference")
        CVAR = mod.ext[:expressions][:CVAR] = @expression(mod, 0)
        if γ < 1
            mod.ext[:constraints][:VAR_threshold] = @constraint(mod, [jy = JY], α - (profit_EOM[jy] + profit_AOPool[jy]) <= u[jy] )
        end
    end
    mod.ext[:objective] = @objective(mod, Max, 0)

    mod.ext[:constraints][:cap_limit] = @constraint(mod, [jh in JH, jd in JD, jy in JY],
        g[jh, jd, jy] <= AF[jh, jd, jy] * cap
    )
    mod.ext[:constraints][:cap_investment] = @constraint(mod, cap <= C)
    mod.ext[:constraints][:ao_pool_limit] = @constraint(mod, D_AOPool <= cap * n_hours_per_scenario)

    return mod
end


function build_generator_agent_CfD_AO!(mod::Model, gen_name::String, data::Dict, global_AF_dict::Dict, is_risk::Bool, CfD_market_active::Bool, CfDPool_market_active::Bool, AOPool_market_active::Bool, AO_market_active::Bool)
    if get(data["Generators"][gen_name], "CfD", "NO") == "YES"
        return build_generator_agent_CfD!(mod, gen_name, data, global_AF_dict, is_risk, CfD_market_active, CfDPool_market_active, AOPool_market_active, AO_market_active)
    elseif get(data["Generators"][gen_name], "AO", "NO") == "YES"
        return build_generator_agent_AO!(mod, gen_name, is_risk)
    end
    return mod
end

function build_generator_agent_CfDPool_AO!(mod::Model, gen_name::String, data::Dict, global_AF_dict::Dict, is_risk::Bool, CfD_market_active::Bool, CfDPool_market_active::Bool, AOPool_market_active::Bool, AO_market_active::Bool)
    if get(data["Generators"][gen_name], "CfD", "NO") == "YES"
        return build_generator_agent_CfDPool!(mod, gen_name, data, global_AF_dict, is_risk, CfD_market_active, CfDPool_market_active, AOPool_market_active, AO_market_active)
    elseif get(data["Generators"][gen_name], "AO", "NO") == "YES"
        return build_generator_agent_AO!(mod, gen_name, is_risk)
    end
    return mod
end

function build_generator_agent_CfD_AOPool!(mod::Model, gen_name::String, data::Dict, global_AF_dict::Dict, is_risk::Bool, CfD_market_active::Bool, CfDPool_market_active::Bool, AOPool_market_active::Bool, AO_market_active::Bool)
    if get(data["Generators"][gen_name], "CfD", "NO") == "YES"
        return build_generator_agent_CfD!(mod, gen_name, data, global_AF_dict, is_risk, CfD_market_active, CfDPool_market_active, AOPool_market_active, AO_market_active)
    elseif get(data["Generators"][gen_name], "AO", "NO") == "YES"
        return build_generator_agent_AOPool!(mod, gen_name, data, global_AF_dict, is_risk, CfD_market_active, CfDPool_market_active, AOPool_market_active, AO_market_active)
    end
    return mod
end

function build_generator_agent_CfDPool_AOPool!(mod::Model, gen_name::String, data::Dict, global_AF_dict::Dict, is_risk::Bool, CfD_market_active::Bool, CfDPool_market_active::Bool, AOPool_market_active::Bool, AO_market_active::Bool)
    if get(data["Generators"][gen_name], "CfD", "NO") == "YES"
        return build_generator_agent_CfDPool!(mod, gen_name, data, global_AF_dict, is_risk, CfD_market_active, CfDPool_market_active, AOPool_market_active, AO_market_active)
    elseif get(data["Generators"][gen_name], "AO", "NO") == "YES"
        return build_generator_agent_AOPool!(mod, gen_name, data, global_AF_dict, is_risk, CfD_market_active, CfDPool_market_active, AOPool_market_active, AO_market_active)
    end
    return mod
end